#!/usr/bin/env python3
"""Install or roll back a managed profile without replacing the owner's OpenCode."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import uuid

ROOT = Path(__file__).resolve().parent
VERSION = "2.6.7"
ASSETS = {
    "aarch64": ("arm64", "0dfa90d9c80b232d017b6d14432306e47ed491eb9e99efdf2a8c2b4e261ee184"),
    "x86_64": ("x64", "528ca8f31e1260ac12e3a1898227637fec5254fd0286f0b56dbe740b8ba87217"),
}


def install_binary(target):
    existing = shutil.which("opencode")
    if existing:
        version = subprocess.run([existing, "--version"], capture_output=True, text=True, timeout=15)
        if version.returncode == 0 and version.stdout.strip() == "opencode v" + VERSION:
            target.symlink_to(Path(existing).resolve())
            return
    architecture, expected = ASSETS[platform.machine()]
    if platform.system() != "Linux":
        raise ValueError("Use Debian proot or a compatible Linux machine")
    archive = target.with_suffix(".tar.gz")
    url = f"https://github.com/anomalyco/opencode/releases/download/v{VERSION}/opencode-linux-{architecture}.tar.gz"
    checksum = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=30) as response, archive.open("xb") as output:
        size = 0
        for block in iter(lambda: response.read(1024 * 1024), b""):
            size += len(block)
            if size > 180 * 1024 * 1024:
                raise ValueError("OpenCode release exceeds download limit")
            output.write(block)
            checksum.update(block)
    if checksum.hexdigest() != expected:
        raise ValueError("OpenCode release SHA-256 mismatch")
    with tarfile.open(archive) as bundle:
        member = bundle.getmember("opencode")
        if not member.isfile() or not 0 < member.size <= 320 * 1024 * 1024:
            raise ValueError("Unexpected OpenCode binary")
        with bundle.extractfile(member) as source, target.open("xb") as dest:
            shutil.copyfileobj(source, dest)
    target.chmod(0o700)
    archive.unlink()
    if subprocess.check_output([target, "--version"], text=True, timeout=15).strip() != "opencode v" + VERSION:
        raise ValueError("Unexpected OpenCode version")


def point(link, target):
    temp = link.with_name("." + link.name + "-" + uuid.uuid4().hex)
    temp.symlink_to(target)
    try:
        os.replace(temp, link)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = (args.prefix or Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
            / "vincent-opencode").resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    current, previous = root / "current", root / "previous"
    with (root / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.rollback:
            if not previous.is_symlink() or not previous.resolve().is_dir():
                parser.error("No previous managed version")
            restore = previous.readlink()
            point(previous, current.readlink())
            point(current, restore)
        else:
            release = Path(tempfile.mkdtemp(prefix="profile-", dir=root))
            linked = False
            try:
                for path in ROOT.iterdir():
                    if path.name in {"skills", "plugin"}:
                        shutil.copytree(path, release / path.name)
                    elif path.name in {"engine.py", "experiment.py", "models.py",
                                       "runner.py", "state.py", "notebook.py", "vincent_profile.py", "interactive.py", "benchmark.py", "install.py", "diagnostic.py", "vincent-git"}:
                        shutil.copy2(path, release / path.name)
                # Share the existing verified binary between managed revisions.
                old = current / "opencode"
                if old.is_file() and not old.is_symlink():
                    os.link(old, release / "opencode")
                else:
                    install_binary(release / "opencode")
                if current.is_symlink():
                    point(previous, current.readlink())
                point(current, release.name)
                linked = True
            finally:
                if not linked:
                    shutil.rmtree(release)
    print("Vincent engine at", current)
    print("Launch:", "python3", current / "interactive.py")
    print("Queue:", "python3", current / "engine.py")


if __name__ == "__main__":
    main()
