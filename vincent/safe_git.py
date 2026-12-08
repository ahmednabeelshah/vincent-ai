"""Run git on an untrusted checkout without executing anything the checkout configures.

A repository's own ``.git/config`` can name programs that git runs during ordinary
read commands (``core.fsmonitor`` on ``status``, ``filter.*.clean`` via
``.gitattributes`` on ``status``/``apply --index``, ``core.sshCommand``,
``include.path`` pulling in more of the same). Those programs run on the host,
outside the code sandbox. We therefore ignore system/global config, force the
dangerous knobs off, and refuse repositories whose local config contains any key
outside a small allow-list.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

_SAFE_KEYS = re.compile(
    r"(core\.(repositoryformatversion|filemode|bare|logallrefupdates|ignorecase|"
    r"precomposeunicode|symlinks|autocrlf|eol)"
    r"|remote\.[^\n]+\.(url|fetch|pushurl)"
    r"|branch\.[^\n]+\.(remote|merge|rebase)"
    r"|user\.(name|email)|init\.defaultbranch|extensions\.(objectformat|worktreeconfig))",
    re.IGNORECASE)
_OVERRIDES = ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null",
              "-c", "core.untrackedCache=false", "-c", "core.sshCommand=false",
              "-c", "protocol.allow=never", "-c", "diff.external=", "-c", "core.pager=cat"]


def git_env() -> dict[str, str]:
    env = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL") if key in os.environ}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1",
               GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", HOME=os.devnull,
               GIT_NO_REPLACE_OBJECTS="1")
    return env


class UnsafeRepository(subprocess.SubprocessError):
    pass


def check_config(root: Path) -> None:
    """Refuse a checkout whose local config could make git execute programs."""
    out = subprocess.run(["git", "-C", str(root), "config", "--local", "--list", "--name-only", "-z"],
                         capture_output=True, timeout=8, env=git_env())
    if out.returncode not in (0, 1):
        raise UnsafeRepository("Repository configuration is unreadable")
    for key in filter(None, out.stdout.decode("utf-8", "replace").split("\0")):
        if not _SAFE_KEYS.fullmatch(key):
            raise UnsafeRepository(f"Repository configuration key not allowed: {key[:64]}")


def git(root: Path, *args: str, data: bytes | None = None, timeout: float = 8,
        index_file: str | None = None) -> bytes:
    """``index_file``: use an alternate index (e.g. to hash the working tree without touching
    the real index); only ``GIT_INDEX_FILE`` may be added to the scrubbed environment."""
    check_config(root)
    env = git_env()
    if index_file is not None:
        env["GIT_INDEX_FILE"] = index_file
    return subprocess.run(["git", "-C", str(root), "--no-replace-objects", *_OVERRIDES, *args],
                          input=data, capture_output=True, check=True, timeout=timeout,
                          env=env).stdout
