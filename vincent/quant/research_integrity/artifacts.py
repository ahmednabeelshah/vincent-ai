"""Signed research-artifact verification, byte-compatible with rupaiyya-mcp (pinned commit ``fe73963``).

What is reproduced, and from where (read-only clone ``/home/user/rupaiyya-mcp``):

* ``canonical`` / ``digest`` / ``b64`` / ``cells_from_notebook``: ``scripts/sign_published.py`` lines 5-35, verbatim
  semantics: ``json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")``;
  ``notebook_sha = sha256(canonical(cells))`` over ``[{"cell_type", "source"}]`` with list sources joined, CRLF -> LF,
  trailing newlines stripped; outputs / execution counts, non code-markdown cells, NUL bytes, 0 or > 256 cells and
  notebooks without a non-empty code cell are refused.
* ``canonical_js``: ``lib/execution.js`` line 11 (``canonical``), used by the server for every equality check
  (``same``), for ``run_tag`` and the publish policy digest (``lib/publishing.js`` lines 59-65, 125-129). It differs
  from the Python ``canonical`` on (a) object keys outside the BMP (JS sorts UTF-16 code units, Python code points),
  (b) floats (``1.0`` -> ``1`` in JS, ``1.0`` in Python; exponent formats), (c) lone surrogates. For the payloads the
  protocol signs (strings, safe integers, nested objects) both are identical; :func:`canonical_divergence` reports
  any value where they are not, so a digest computed on one side is never silently compared with the other.
* ``verify_approval``: ``lib/execution.js`` lines 44-57 (``authorizeApproval``). Token ``b64url(payload).b64url(sig)``,
  at most 8192 chars, two ``[A-Za-z0-9_-]+`` parts; ``sig`` is pure Ed25519 over the *transmitted* payload bytes
  (``openssl pkeyutl -sign -rawin`` with an Ed25519 key == RFC 8032 Ed25519 over the raw bytes; ``node:crypto``
  ``verify(null, ...)`` likewise); payload fields ``{subject, account, operation, args, policy, nonce, exp}`` and no
  others; nonce ``[a-zA-Z0-9_-]{16,64}``; ``now < exp <= now + 300`` (seconds). Equality is canonical, so a payload
  whose keys were serialised in another order still verifies (the signature covers the bytes as sent).
* Owner key: ``scripts/sign_published.py`` line 50, DER SPKI ``MCowBQYDK2VwAyEA5aFZl9wrBhrT+sEXrIFJMFxOfqdAIoBOmwPHkLk6ij8=``.

Vincent never holds the owner's private key: :func:`sign_approval` exists for compatibility tests with throwaway keys.
Evidence is *trusted* only when :class:`Verification` ``.ok`` is true; every refusal carries explicit reasons.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

MCP_REPO = "/home/user/rupaiyya-mcp"
MCP_COMMIT = "fe73963"
OWNER_PUBLIC_KEY_DER_B64 = "MCowBQYDK2VwAyEA5aFZl9wrBhrT+sEXrIFJMFxOfqdAIoBOmwPHkLk6ij8="
ED25519_SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")
TOKEN_MAX_CHARS = 8192
EXP_WINDOW_S = 300
MAX_CELLS = 256
MAX_TIMEOUT_S = 14400
OPERATIONS = ("publish_run", "publish_resume", "publish_cancel", "submit", "resume", "cancel")
ACCOUNTS = ("primary", "secondary")
APPROVAL_FIELDS = ("subject", "account", "operation", "args", "policy", "nonce", "exp")
SAFE_INT = 2 ** 53 - 1

_PART = re.compile(r"[A-Za-z0-9_-]+")
_NONCE = re.compile(r"[a-zA-Z0-9_-]{16,64}")
_SHA = re.compile(r"[a-f0-9]{64}")
_RID = re.compile(r"[a-f0-9]{32}")


class NotebookRejected(ValueError):
    """Notebook cannot be signed/verified (same refusals as ``cells_from_notebook``)."""


@dataclass
class Verification:
    ok: bool
    reasons: List[str] = field(default_factory=list)
    payload: Optional[Any] = None
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def trusted(self) -> bool:
        return self.ok and not self.reasons

    def to_dict(self) -> Dict[str, Any]:
        return {"ok": self.ok, "trusted": self.trusted, "reasons": list(self.reasons), "details": self.details}


# --------------------------------------------------------------------------------------------- canonical JSON
def canonical(v: Any) -> bytes:
    """``sign_published.canonical``: sorted keys, compact separators, raw UTF-8 (no ASCII escaping)."""
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(v: Any) -> str:
    return hashlib.sha256(canonical(v)).hexdigest()


def b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def b64url_decode(s: str) -> bytes:
    """Strict base64url (no padding). Rejects characters outside the alphabet, impossible lengths and non-canonical
    trailing bits (a re-encoding must give the same text), so one signature has exactly one accepted spelling."""
    if not isinstance(s, str) or not _PART.fullmatch(s) or len(s) % 4 == 1:
        raise ValueError("not base64url")
    raw = base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))
    if b64url(raw) != s:
        raise ValueError("non-canonical base64url")
    return raw


def _js_number(x: Union[int, float]) -> str:
    """ECMAScript Number::toString for a finite double (what JSON.stringify emits)."""
    if isinstance(x, bool):
        raise TypeError("bool")
    if isinstance(x, int):
        x = float(x) if abs(x) > SAFE_INT else x
        if isinstance(x, int):
            return str(x)
    if not math.isfinite(x):
        return "null"
    if x == 0:
        return "0"
    sign = "-" if x < 0 else ""
    t = Decimal(repr(abs(x))).as_tuple()            # repr = shortest round-trip digits, as in ECMAScript
    digits = "".join(map(str, t.digits)).rstrip("0") or "0"
    k = len(digits)
    n = t.exponent + len(t.digits)                  # value = 0.digits * 10^n
    if k <= n <= 21:
        return sign + digits + "0" * (n - k)
    if 0 < n <= 21:
        return sign + digits[:n] + "." + digits[n:]
    if -6 < n <= 0:
        return sign + "0." + "0" * (-n) + digits
    e = n - 1
    es = ("+" if e > 0 else "-") + str(abs(e))
    return sign + (digits if k == 1 else digits[0] + "." + digits[1:]) + "e" + es


def _js_string(s: str) -> str:
    out = json.dumps(s, ensure_ascii=False)
    # JSON.stringify (ES2019) escapes lone surrogates; Python leaves them raw.
    return re.sub(r"[\ud800-\udfff]", lambda m: "\\u%04x" % ord(m.group()), out)


def canonical_js(v: Any) -> str:
    """``lib/execution.js`` ``canonical``: keys sorted by UTF-16 code units, values via ``JSON.stringify``."""
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical_js(x) for x in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v, key=lambda k: k.encode("utf-16-be", "surrogatepass"))
        return "{" + ",".join(_js_string(k) + ":" + canonical_js(v[k]) for k in keys) + "}"
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        return _js_number(v)
    if isinstance(v, str):
        return _js_string(v)
    raise TypeError(f"not JSON: {type(v).__name__}")


def canonical_divergence(v: Any) -> Optional[str]:
    """None if Python ``canonical`` and JS ``canonical`` give the same text, else a short description."""
    try:
        py = canonical(v).decode("utf-8")
    except UnicodeEncodeError:
        return "value contains a lone surrogate: not encodable by sign_published.canonical"
    js = canonical_js(v)
    if py == js:
        return None
    i = next((i for i, (a, b) in enumerate(zip(py, js)) if a != b), min(len(py), len(js)))
    return f"python/js canonical forms differ at char {i}: {py[max(0, i - 12):i + 12]!r} vs {js[max(0, i - 12):i + 12]!r}"


def js_digest(v: Any) -> str:
    """``hash(canonical(x))`` as computed by the MCP server (sha256 hex of the JS canonical text)."""
    return hashlib.sha256(canonical_js(v).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------- notebooks
def _load_json(nb: Any) -> Any:
    if isinstance(nb, (str, Path)) and not (isinstance(nb, str) and nb.lstrip().startswith("{")):
        return json.loads(Path(nb).read_text(encoding="utf-8"))
    if isinstance(nb, (bytes, str)):
        return json.loads(nb)
    return nb


def cells_from_notebook(nb: Any) -> List[Dict[str, str]]:
    """``sign_published.cells_from_notebook`` on a path, JSON text or parsed notebook."""
    n = _load_json(nb)
    if not isinstance(n, dict) or n.get("nbformat") != 4 or not isinstance(n.get("cells"), list):
        raise NotebookRejected("Expected nbformat 4 notebook")
    cells = []
    for c in n["cells"]:
        typ = c.get("cell_type")
        src = c.get("source")
        if isinstance(src, list) and all(isinstance(x, str) for x in src):
            src = "".join(src)
        if typ not in ("code", "markdown") or not isinstance(src, str) or "\x00" in src:
            raise NotebookRejected("Only code and markdown source cells are supported")
        if c.get("outputs") or c.get("execution_count") is not None:
            raise NotebookRejected("Clear notebook outputs and execution counts before signing")
        cells.append({"cell_type": typ, "source": src.replace("\r\n", "\n").rstrip("\n")})
    if not 1 <= len(cells) <= MAX_CELLS or not any(c["cell_type"] == "code" and c["source"].strip() for c in cells):
        raise NotebookRejected("Invalid notebook cell count or empty code")
    return cells


def notebook_sha(nb: Any) -> str:
    return digest(cells_from_notebook(nb))


# --------------------------------------------------------------------------------------------- keys / signing
def load_public_key(key: Any = OWNER_PUBLIC_KEY_DER_B64) -> Ed25519PublicKey:
    """Ed25519 public key from DER-SPKI base64, PEM text/bytes, raw DER bytes or a key object."""
    if isinstance(key, Ed25519PublicKey):
        return key
    if isinstance(key, str):
        key = key.encode("ascii") if "BEGIN" in key else base64.b64decode(key, validate=True)
    if isinstance(key, bytes):
        k = serialization.load_pem_public_key(key) if key.startswith(b"-----BEGIN") else serialization.load_der_public_key(key)
    else:
        raise TypeError("unsupported key type")
    if not isinstance(k, Ed25519PublicKey):
        raise ValueError("approval key is not Ed25519")
    return k


def spki_b64(key: Ed25519PublicKey) -> str:
    """``openssl pkey -pubout -outform DER | base64`` (the check in sign_published.py line 50-53)."""
    return base64.b64encode(key.public_bytes(serialization.Encoding.DER,
                                             serialization.PublicFormat.SubjectPublicKeyInfo)).decode()


def is_owner_key(key: Any) -> bool:
    return spki_b64(load_public_key(key)) == OWNER_PUBLIC_KEY_DER_B64


def approval_payload(subject: str, account: str, operation: str, args: Dict[str, Any], policy: str, nonce: str,
                     exp: int) -> Dict[str, Any]:
    return {"subject": subject, "account": account, "operation": operation, "args": args, "policy": policy,
            "nonce": nonce, "exp": exp}


def sign_approval(payload: Dict[str, Any], private_key: Ed25519PrivateKey, payload_bytes: Optional[bytes] = None) -> str:
    """Token exactly as ``sign_published.py`` lines 70-75 builds it: ``b64(canonical(payload)) + "." + b64(sig)``.
    ``payload_bytes`` overrides the signed bytes (e.g. a non-canonical key order, as Node's JSON.stringify emits)."""
    data = canonical(payload) if payload_bytes is None else payload_bytes
    return b64url(data) + "." + b64url(private_key.sign(data))


# --------------------------------------------------------------------------------------------- verification
def _safe_int(x: Any) -> bool:
    """Number.isSafeInteger(x) && x > 0 on a JSON-parsed value (JSON 5.0 is an integer in JS)."""
    if isinstance(x, bool):
        return False
    if isinstance(x, float):
        return math.isfinite(x) and x.is_integer() and 0 < x <= SAFE_INT
    return isinstance(x, int) and 0 < x <= SAFE_INT


def verify_approval(token: Any, *, subject: str, account: str, operation: str, args: Dict[str, Any], policy: str,
                    public_key: Any = OWNER_PUBLIC_KEY_DER_B64, now: Optional[float] = None,
                    require_owner_key: bool = True) -> Verification:
    """``authorizeApproval`` with explicit reasons. Field checks run only after the signature verifies (an unsigned
    payload is not evidence of anything)."""
    reasons: List[str] = []
    now_s = math.floor(time.time() if now is None else now)
    details: Dict[str, Any] = {"now": now_s}
    try:
        key = load_public_key(public_key)
    except Exception as e:  # noqa: BLE001
        return Verification(False, [f"bad_public_key: {e}"], details=details)
    details["key_spki_b64"] = spki_b64(key)
    if require_owner_key and details["key_spki_b64"] != OWNER_PUBLIC_KEY_DER_B64:
        reasons.append("wrong_key: verification key is not the pinned Rupaiyya owner key")
    if not isinstance(token, str) or not token:
        return Verification(False, reasons + ["unsigned: no approval token"], details=details)
    if len(token) > TOKEN_MAX_CHARS:
        return Verification(False, reasons + [f"malformed_token: longer than {TOKEN_MAX_CHARS} chars"], details=details)
    parts = token.split(".")
    if len(parts) != 2 or not all(_PART.fullmatch(p) for p in parts):
        return Verification(False, reasons + ["malformed_token: expected b64url(payload).b64url(signature)"], details=details)
    try:
        data, sig = b64url_decode(parts[0]), b64url_decode(parts[1])
    except ValueError as e:
        return Verification(False, reasons + [f"malformed_token: {e}"], details=details)
    if len(sig) != 64:
        return Verification(False, reasons + [f"bad_signature: Ed25519 signature must be 64 bytes, got {len(sig)}"],
                            details=details)
    try:
        key.verify(sig, data)
    except InvalidSignature:
        return Verification(False, reasons + ["bad_signature: Ed25519 verification failed (tampered payload, tampered "
                                              "signature or a different signing key)"], details=details)
    details["signature"] = "valid"
    try:
        a = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        return Verification(False, reasons + [f"bad_payload: {e}"], details=details)
    if not isinstance(a, dict):
        return Verification(False, reasons + ["bad_payload: not a JSON object"], a, details)
    nonce, exp = a.get("nonce"), a.get("exp")
    if not isinstance(nonce, str) or not _NONCE.fullmatch(nonce):
        reasons.append("bad_nonce: must match [a-zA-Z0-9_-]{16,64}")
    if not _safe_int(exp):
        reasons.append("bad_exp: not a positive safe integer")
    else:
        details["exp"] = int(exp)
        if exp <= now_s:
            reasons.append(f"expired: exp {int(exp)} <= now {now_s}")
        elif exp > now_s + EXP_WINDOW_S:
            reasons.append(f"exp_too_far: exp {int(exp)} > now + {EXP_WINDOW_S}")
    expected = approval_payload(subject, account, operation, args, policy, nonce, exp)
    for k in APPROVAL_FIELDS:
        if k not in a:
            reasons.append(f"missing_field: {k}")
        elif k not in ("nonce", "exp") and canonical_js(a[k]) != canonical_js(expected[k]):
            reasons.append(f"field_mismatch: {k}")
    for k in sorted(set(a) - set(APPROVAL_FIELDS)):
        reasons.append(f"unexpected_field: {k}")
    if not reasons and canonical_js(a) != canonical_js(expected):       # the server's single `same` check
        reasons.append("field_mismatch: canonical payload differs")
    details["payload_canonical_digest"] = js_digest(a)
    return Verification(not reasons, reasons, a, details)


def verify_artifact_digest(artifact: Any, claimed_sha256: str, *, mode: str = "auto",
                           claimed_size: Optional[int] = None) -> Verification:
    """Verify a research artifact against a claimed SHA-256.

    ``mode="bytes"``: sha256 of the exact file bytes (how the Rupaiyya handoff states artifact hashes);
    ``mode="canonical"``: sha256 of ``canonical(json)`` (sign_published ``digest``), invariant to key order and
    whitespace; ``auto`` accepts either and reports which matched. ``artifact`` may be bytes, a path or a parsed
    JSON value (canonical mode only)."""
    reasons: List[str] = []
    details: Dict[str, Any] = {"mode": mode}
    if not isinstance(claimed_sha256, str) or not _SHA.fullmatch(claimed_sha256):
        return Verification(False, ["bad_claim: claimed digest is not 64 lowercase hex chars"], details=details)
    raw: Optional[bytes] = None
    obj: Any = None
    if isinstance(artifact, (bytes, bytearray)):
        raw = bytes(artifact)
    elif isinstance(artifact, Path) or (isinstance(artifact, str) and Path(artifact).exists()):
        raw = Path(artifact).read_bytes()
    elif artifact is None:
        return Verification(False, ["unverifiable: artifact bytes not available"], details=details)
    else:
        obj = artifact
    if raw is not None:
        details["bytes_sha256"] = hashlib.sha256(raw).hexdigest()
        details["size"] = len(raw)
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            obj = None
    if obj is not None:
        try:
            details["canonical_sha256"] = digest(obj)
        except (TypeError, ValueError, UnicodeEncodeError) as e:
            details["canonical_error"] = str(e)
    matched = []
    if mode in ("auto", "bytes") and details.get("bytes_sha256") == claimed_sha256:
        matched.append("bytes")
    if mode in ("auto", "canonical") and details.get("canonical_sha256") == claimed_sha256:
        matched.append("canonical")
    details["matched"] = matched
    if mode == "bytes" and raw is None:
        reasons.append("unverifiable: byte digest requested but only a parsed value was given")
    elif not matched:
        reasons.append(f"digest_mismatch: no {mode} digest equals the claimed sha256")
    if claimed_size is not None and details.get("size") is not None and details["size"] != claimed_size:
        reasons.append(f"size_mismatch: {details['size']} bytes != claimed {claimed_size}")
    return Verification(not reasons, reasons, obj, details)


def verify_published_notebook(notebook: Any, token: Any, *, research_id: str, timeout_seconds: int, subject: str,
                              account: str, policy: str, operation: str = "publish_run",
                              public_key: Any = OWNER_PUBLIC_KEY_DER_B64, now: Optional[float] = None,
                              require_owner_key: bool = True) -> Verification:
    """A published research run is trusted only if the reviewed notebook hashes to the signed ``notebook_sha`` and the
    owner's approval binds exactly ``{notebook_sha, research_id, timeout_seconds}`` (publishing.js ``notebookPlan``)."""
    try:
        sha = notebook_sha(notebook)
    except NotebookRejected as e:
        return Verification(False, [f"notebook_rejected: {e}"])
    except (OSError, json.JSONDecodeError) as e:
        return Verification(False, [f"notebook_unreadable: {e}"])
    reasons = []
    if account not in ACCOUNTS:
        reasons.append("bad_plan: unknown account")
    if not isinstance(research_id, str) or not _RID.fullmatch(research_id):
        reasons.append("bad_plan: research_id must be 32 lowercase hex chars")
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= MAX_TIMEOUT_S:
        reasons.append(f"bad_plan: timeout_seconds must be an int in [1, {MAX_TIMEOUT_S}]")
    if not isinstance(policy, str) or not _SHA.fullmatch(policy):
        reasons.append("bad_plan: approval policy must be a sha256 hex digest")
    args = {"notebook_sha": sha, "research_id": research_id, "timeout_seconds": timeout_seconds}
    v = verify_approval(token, subject=subject, account=account, operation=operation, args=args, policy=policy,
                        public_key=public_key, now=now, require_owner_key=require_owner_key)
    v.details["notebook_sha"] = sha
    v.reasons = reasons + v.reasons
    v.ok = v.ok and not reasons
    return v


# --------------------------------------------------------------------------------------------- server-side digests
def publish_policy_digest(account: str, host: str, executor: str, runner: str, workspace_root: str) -> str:
    """``publishPolicy(...).digest`` (lib/publishing.js lines 59-65)."""
    return js_digest({"version": "publish-v1", "account": account, "host": host, "executor": executor, "runner": runner,
                      "root": workspace_root + "/published", "artifact_root": "exports/mcp_published_v1/",
                      "max_timeout": 14400, "environment": "6", "performance_target": "STANDARD"})


def run_tag(policy_digest: str, account: str, nonce: str, operation: str, args: Dict[str, Any]) -> str:
    """``run_tag`` (lib/publishing.js line 129): idempotency token binding policy, nonce, operation and args."""
    return js_digest([policy_digest, account, nonce, operation, args])


_AUTO = re.compile(r"\{account:'(?P<account>\w+)',research_id:'(?P<research_id>[a-f0-9]{32})',"
                   r"notebook_sha:'(?P<notebook_sha>[a-f0-9]{64})',timeout_seconds:(?P<timeout>\d+),kind:'(?P<kind>\w+)'\}")


def auto_plans(publishing_js: str) -> List[Dict[str, Any]]:
    """The owner-pinned AUTO_PLANS registry entries of lib/publishing.js, with their line numbers."""
    out = []
    for i, line in enumerate(publishing_js.splitlines(), 1):
        for m in _AUTO.finditer(line):
            out.append({"line": i, "account": m["account"], "research_id": m["research_id"],
                        "notebook_sha": m["notebook_sha"], "timeout_seconds": int(m["timeout"]), "kind": m["kind"]})
    return out


def verify_against_auto_plans(notebook: Any, publishing_js: str) -> Verification:
    """A repository notebook is a pinned artifact only if its cell digest equals an AUTO_PLANS ``notebook_sha``."""
    try:
        sha = notebook_sha(notebook)
    except NotebookRejected as e:
        return Verification(False, [f"notebook_rejected: {e}"])
    hits = [p for p in auto_plans(publishing_js) if p["notebook_sha"] == sha]
    return Verification(bool(hits), [] if hits else ["not_pinned: notebook digest matches no AUTO_PLANS entry"],
                        details={"notebook_sha": sha, "matches": hits})


# --------------------------------------------------------------------------------------------- reference helpers
def load_sign_published(path: Union[str, Path] = Path(MCP_REPO) / "scripts" / "sign_published.py"):
    """Import the real owner-side signer from a temporary *copy* (the clone is never written to, and importing
    does not run ``main``)."""
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d) / "rupaiyya_sign_published.py"
        shutil.copyfile(path, dst)
        spec = importlib.util.spec_from_file_location("rupaiyya_sign_published", dst)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def mcp_git_show(path: str, repo: str = MCP_REPO, commit: str = MCP_COMMIT) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", repo, "show", f"{commit}:{path}"], capture_output=True, text=True,
                              check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None


_NODE_VERIFY = r"""
import {authorizeApproval,canonical} from './execution.js';
import {notebookPlan} from './publishing.js';
const q=JSON.parse(process.argv[2]);
const out={};
try{out.cells_sha=q.cells?notebookPlan(q.cells,q.research_id,q.timeout_seconds).args.notebook_sha:null;}catch(e){out.cells_sha='DENIED';}
try{authorizeApproval(q.token,{subject:q.subject,execute:true},q.account,q.operation,q.args,
  {enabled:true,key:q.pem,digest:q.policy},q.now_ms);out.approved=true;}catch(e){out.approved=false;}
out.canonical=q.canon===undefined?null:canonical(q.canon);
console.log(JSON.stringify(out));
"""


def node_cross_check(query: Dict[str, Any], repo: str = MCP_REPO) -> Optional[Dict[str, Any]]:
    """Run the *actual* ``authorizeApproval`` / ``notebookPlan`` / ``canonical`` of rupaiyya-mcp under Node on a
    temporary copy of ``lib/`` (no network, no dependencies needed by these three files). None if Node is absent."""
    node = shutil.which("node")
    if not node:
        return None
    with tempfile.TemporaryDirectory() as d:
        for f in ("execution.js", "publishing.js", "databricks.js"):
            shutil.copyfile(Path(repo) / "lib" / f, Path(d) / f)
        (Path(d) / "package.json").write_text('{"type":"module"}')
        (Path(d) / "check.mjs").write_text(_NODE_VERIFY)
        r = subprocess.run([node, "check.mjs", json.dumps(query, ensure_ascii=False)], cwd=d, capture_output=True,
                           text=True, timeout=60)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-2000:])
        return json.loads(r.stdout)


def public_pem(key: Ed25519PublicKey) -> str:
    return key.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def openssl_sign(data: bytes, private_key: Ed25519PrivateKey) -> Optional[bytes]:
    """Sign exactly like sign_published.py (``openssl pkeyutl -sign -rawin``) using a throwaway key in a temp dir."""
    exe = shutil.which("openssl")
    if not exe:
        return None
    pem = private_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption())
    with tempfile.TemporaryDirectory() as d:
        k, f = Path(d) / "k.pem", Path(d) / "approval.json"
        k.write_bytes(pem)
        f.write_bytes(data)
        r = subprocess.run([exe, "pkeyutl", "-sign", "-rawin", "-inkey", str(k), "-in", str(f)], capture_output=True,
                           timeout=30)
        if r.returncode != 0:
            return None
        return r.stdout

