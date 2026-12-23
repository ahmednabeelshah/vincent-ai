"""Durable single-writer state persistence (local directory + GitHub Contents API CAS)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from . import DEFAULT_REPO, RECEIPT_ISSUE, STATE_BRANCH, STATE_PREFIX


def _blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\x00" + raw, usedforsecurity=False).hexdigest()


class LocalStateStore:
    """Filesystem state store for offline validation, sandboxed tests, and recovery proofs."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def read_json(self, rel_path: str) -> Optional[Dict[str, Any]]:
        p = self.root / rel_path
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def write_bytes(self, rel_path: str, raw: bytes, message: str = "") -> str:
        p = self.root / rel_path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
        return _blob_sha1(raw)

    def write_json(self, rel_path: str, obj: Dict[str, Any], message: str = "") -> str:
        raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        return self.write_bytes(rel_path, raw, message=message)


class GitHubStateStore:
    """Authoritative GitHub branch store using optimistic-lock CAS + immutable-commit readback."""

    def __init__(self, token: str, *, repo: str = DEFAULT_REPO, branch: str = STATE_BRANCH) -> None:
        self.token = token
        self.repo = repo
        self.branch = branch
        self._shas: Dict[str, str] = {}

    def _req(self, method: str, path: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        url = f"https://api.github.com/repos/{self.repo}{path}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "User-Agent": "vincent-frontier-autonomy/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read(4_000_000))

    def read_json(self, rel_path: str) -> Optional[Dict[str, Any]]:
        full = f"{STATE_PREFIX}/{rel_path}"
        try:
            obj = self._req("GET", f"/contents/{full}?ref={self.branch}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
        raw = base64.b64decode("".join(obj["content"].split()), validate=True)
        self._shas[full] = obj["sha"]
        return json.loads(raw.decode("utf-8"))

    def write_bytes(self, rel_path: str, raw: bytes, message: str = "Update frontier autonomy state") -> str:
        full = f"{STATE_PREFIX}/{rel_path}"
        payload: Dict[str, Any] = {
            "branch": self.branch,
            "message": message,
            "content": base64.b64encode(raw).decode("ascii"),
        }
        if full in self._shas:
            payload["sha"] = self._shas[full]
        else:
            # Check remote SHA once to keep optimistic locking atomic even on first write in a fresh job.
            try:
                cur = self._req("GET", f"/contents/{full}?ref={self.branch}")
                payload["sha"] = cur["sha"]
                self._shas[full] = cur["sha"]
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
        res = self._req("PUT", f"/contents/{full}", payload)
        expected = _blob_sha1(raw)
        got_sha = res["content"]["sha"]
        if got_sha != expected:
            raise RuntimeError(f"CAS commit SHA mismatch for {full}: {got_sha} != {expected}")
        commit_sha = res.get("commit", {}).get("sha", "")
        if len(commit_sha) == 40:
            check = self._req("GET", f"/contents/{full}?ref={commit_sha}")
            if check.get("sha") != expected:
                raise RuntimeError(f"Immutable commit readback mismatch for {full}")
        self._shas[full] = expected
        return commit_sha or expected

    def write_json(self, rel_path: str, obj: Dict[str, Any], message: str = "Update frontier autonomy state") -> str:
        raw = (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        return self.write_bytes(rel_path, raw, message=message)

    def post_receipt_comment(self, body: str, *, issue: int = RECEIPT_ISSUE) -> Optional[str]:
        try:
            res = self._req("POST", f"/issues/{issue}/comments", {"body": body[:60000]})
            return res.get("html_url")
        except Exception:
            return None
