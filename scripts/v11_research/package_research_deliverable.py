#!/usr/bin/env python3
"""Verify the original AI Studio research archive without extracting it."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

MANIFEST = "SHA256_MANIFEST.json"
MAX_BYTES = 1024 * 1024


def verify_deliverable(path):
    with zipfile.ZipFile(path) as archive:
        payloads = [entry for entry in archive.infolist() if not entry.is_dir()]
        files = {entry.filename: entry for entry in payloads}
        if len(payloads) != len(files) or len(files) != 27 or MANIFEST not in files:
            raise ValueError("Unexpected archive inventory")
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in entry.filename
                    or entry.flag_bits & 1
                    or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError("Unsafe archive entry")
        if sum(entry.file_size for entry in payloads) > MAX_BYTES:
            raise ValueError("Archive exceeds size limit")
        manifest = json.loads(archive.read(MANIFEST))
        rows = manifest["files"]
        if (manifest["total_archive_entries"] != len(files)
                or manifest["total_manifested_files"] != len(rows) or len(rows) != len(files) - 1
                or {row["repo_path"] for row in rows} != files.keys() - {MANIFEST}):
            raise ValueError("Manifest inventory mismatch")
        total = 0
        for row in rows:
            data = archive.read(row["repo_path"])
            total += len(data)
            if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Archive payload mismatch for {row['repo_path']}")
        if total != manifest["total_uncompressed_bytes"]:
            raise ValueError("Manifest byte total mismatch")
        return {"files_verified": len(rows), "archive_entries": len(files), "payload_bytes": total}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(verify_deliverable(parser.parse_args().archive), sort_keys=True))
