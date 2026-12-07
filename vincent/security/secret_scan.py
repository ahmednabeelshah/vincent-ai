"""Credential protection: repository secret scanning and log redaction.

Detection = provider-specific regexes (high precision) + a generic rule: an assignment to a secret-like name
(`*_KEY`, `*TOKEN*`, `password`, `secret` ...) whose value is >= 16 chars with Shannon entropy H >= 3.5 bits/char,
H = -sum_c p_c log2 p_c over the value's characters (random base64 ~ 6, hex ~ 4, English words ~ 2.5-3.5).
Obvious placeholders (your-, example, xxx, <...>, changeme, test values, env lookups) are ignored.
`RedactingFilter` is a logging.Filter that rewrites records in place so secrets never reach handlers.
"""
from __future__ import annotations

import logging
import math
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

PATTERNS = {
    "aws_access_key": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b",
    "openai_key": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b",
    "anthropic_key": r"\bsk-ant-[A-Za-z0-9_-]{32,}\b",
    "openrouter_key": r"\bsk-or-v1-[a-f0-9]{48,}\b",
    "google_api_key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "slack_token": r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b",
    "huggingface_token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "databricks_token": r"\bdapi[a-f0-9]{32}(?:-\d)?\b",
    "stripe_key": r"\b[sr]k_live_[A-Za-z0-9]{20,}\b",
    "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY(?: BLOCK)?-----",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    "url_credentials": r"\b[a-z][a-z0-9+.-]*://[^/\s:@]{3,}:[^/\s:@]{6,}@[^/\s]+",
}
_COMPILED = {k: re.compile(v) for k, v in PATTERNS.items()}
_GENERIC = re.compile(r"""(?ix)\b([A-Z0-9_]*(?:api[_-]?key|secret|token|passwd|password|credential|auth[_-]?key)[A-Z0-9_]*)\b
                          \s*[:=]\s*(?:[rbuf]?["'])?([^\s"'`,;)]{16,})""")
_PLACEHOLDER = re.compile(r"(?i)your[-_]|example|xxx|<[^>]+>|changeme|dummy|placeholder|redacted|\*{3}|^\$\{|environ|getenv|"
                          r"^test|^fake|^sample|^none$|^null$|\.\.\.")
_CODE_REF = re.compile(r"[A-Za-z_][A-Za-z_]*(?:[.(\[]|$)")    # identifiers / attribute or call expressions, no digits
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".pytest_cache", ".venv", "venv", "runs", ".ruff_cache", ".claude"}
SKIP_EXT = {".pt", ".bin", ".safetensors", ".png", ".jpg", ".gif", ".ico", ".pdf", ".zip", ".gz", ".pyc", ".gguf", ".npy"}


def entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


@dataclass(frozen=True)
class SecretFinding:
    path: str
    line: int
    rule: str
    preview: str          # redacted preview: first 4 chars + length, never the secret itself


def _preview(s: str) -> str:
    return f"{s[:4]}...({len(s)} chars)"


def scan_text(text: str, path: str = "<text>", min_entropy: float = 3.5) -> List[SecretFinding]:
    out: List[SecretFinding] = []
    for i, line in enumerate(text.splitlines(), 1):
        for rule, rx in _COMPILED.items():
            for m in rx.finditer(line):
                out.append(SecretFinding(path, i, rule, _preview(m.group(0))))
        for m in _GENERIC.finditer(line):
            v = m.group(2)
            if _PLACEHOLDER.search(v) or entropy(v) < min_entropy or _CODE_REF.match(v) or any(f.line == i for f in out):
                continue
            out.append(SecretFinding(path, i, "generic_high_entropy", _preview(v)))
    return out


def iter_files(root: Path) -> Iterable[Path]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            p = Path(dirpath) / f
            if p.suffix.lower() not in SKIP_EXT:
                yield p


def scan_repo(root: Path, max_bytes: int = 2_000_000) -> List[SecretFinding]:
    root = Path(root)
    out: List[SecretFinding] = []
    for p in iter_files(root):
        try:
            if p.stat().st_size > max_bytes:
                continue
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        out += scan_text(text, str(p.relative_to(root)))
    return out


def scan_git_history(root: Path, rev: str = "HEAD") -> List[SecretFinding]:
    """Scan every added line in the history of `rev` (catches secrets committed then deleted)."""
    try:
        log = subprocess.run(["git", "-C", str(root), "log", "-p", "--no-color", "--unified=0", rev],
                             capture_output=True, text=True, errors="replace", timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    added = "\n".join(l[1:] for l in log.splitlines() if l.startswith("+") and not l.startswith("+++"))
    return scan_text(added, f"git-history:{rev}")


# ------------------------------------------------------------------------------------------------ redaction
SECRET_ENV_HINT = re.compile(r"(?i)key|token|secret|password|passwd|credential")


def redact(text: str, extra_values: Iterable[str] = ()) -> str:
    """Replace every detected secret (and any literal value in `extra_values`, e.g. secret env vars) by [REDACTED:<rule>]."""
    for v in sorted({v for v in extra_values if v and len(v) >= 6}, key=len, reverse=True):
        text = text.replace(v, "[REDACTED:env]")
    for rule, rx in _COMPILED.items():
        text = rx.sub(f"[REDACTED:{rule}]", text)

    def gen(m):
        v = m.group(2)
        if _PLACEHOLDER.search(v) or entropy(v) < 3.0:
            return m.group(0)
        return m.group(0).replace(v, "[REDACTED:generic]")
    text = _GENERIC.sub(gen, text)
    return re.sub(r"(?i)(authorization:\s*bearer\s+)\S+", r"\1[REDACTED:bearer]", text)


def secret_env_values(env: Optional[dict] = None) -> List[str]:
    env = os.environ if env is None else env
    return [v for k, v in env.items() if SECRET_ENV_HINT.search(k) and v and len(v) >= 6]


class RedactingFilter(logging.Filter):
    """Attach to handlers/loggers: `logging.getLogger().addFilter(RedactingFilter())`."""

    def __init__(self, extra_values: Optional[Iterable[str]] = None):
        super().__init__()
        self.values = list(extra_values) if extra_values is not None else secret_env_values()

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        red = redact(msg, self.values)
        if red != msg:
            record.msg, record.args = red, ()
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text, self.values)
        return True
