"""Generate one Ed25519 key pair per purpose: ``python -m vincent.security.keygen {evidence|approval|lineage} DIR``.

Writes ``DIR/<purpose>.key`` (private, mode 0600, never overwritten) and ``DIR/<purpose>.pub`` and prints the public
key line and key id. Give the ``.pub`` contents to verifiers; keep each ``.key`` with its single owner role.
"""
from __future__ import annotations

import argparse

from .signing import PURPOSES, load_public_key


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("purpose", choices=PURPOSES)
    parser.add_argument("directory")
    args = parser.parse_args(argv)
    from .signing import generate_keypair
    _, public = generate_keypair(args.purpose, args.directory)
    key = load_public_key(public, args.purpose)
    print(f"{args.purpose}:{key.hex()} kid={key.kid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
