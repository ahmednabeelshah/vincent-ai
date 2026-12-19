"""Offline tests for scripts/fetch_native_source.py: git hash fidelity and refusal of unsafe or unverified input."""
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_native_source as F  # noqa: E402

# git hash-object of b"hello\n", and the tree {a: "hello\n", sub/b: ""} computed with git itself.
HELLO = "ce013625030ba8dba906f756967f9e9ca394464a"
EMPTY = "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def make_tar(members, symlink=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
        if symlink:
            ti = tarfile.TarInfo(symlink[0])
            ti.type = tarfile.SYMTYPE
            ti.linkname = symlink[1]
            tf.addfile(ti)
    buf.seek(0)
    return buf


def lock_for(files):
    return {"repository": "x/y", "commit": "0" * 40,
            "trees": {"pkg": F.tree_sha(files, "pkg")},
            "blobs": {"tool.py": F.blob_sha(files["tool.py"][1])}}


FILES = {"pkg/a": ("100644", b"hello\n"), "pkg/sub/b": ("100644", b""), "tool.py": ("100644", b"print(1)\n")}


class Hashes(unittest.TestCase):
    def test_blob_vectors(self):
        self.assertEqual(F.blob_sha(b"hello\n"), HELLO)
        self.assertEqual(F.blob_sha(b""), EMPTY)

    def test_tree_is_order_independent_and_content_sensitive(self):
        a = F.tree_sha(FILES, "pkg")
        b = F.tree_sha(dict(reversed(list(FILES.items()))), "pkg")
        self.assertEqual(a, b)
        changed = dict(FILES)
        changed["pkg/sub/b"] = ("100644", b"x")
        self.assertNotEqual(a, F.tree_sha(changed, "pkg"))
        self.assertNotEqual(a, F.tree_sha(dict(FILES, **{"pkg/a": ("100755", b"hello\n")}), "pkg"))

    def test_directory_sorts_as_name_slash(self):
        # git orders tree entries bytewise with directories compared as "name/": "a.b" < "a/" < "a0".
        files = {"p/a.b": ("100644", b"1"), "p/a/c": ("100644", b"2"), "p/a0": ("100644", b"3")}
        import subprocess, tempfile as tf
        with tf.TemporaryDirectory() as d:
            for k, (_, v) in files.items():
                t = Path(d) / k
                t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(v)
            try:
                env = {"GIT_DIR": str(Path(d) / ".g"), "GIT_WORK_TREE": d, "PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": d}
                subprocess.run(["git", "init", "-q"], env=env, check=True)
                subprocess.run(["git", "add", "-A", "p"], env=env, check=True, cwd=d)
                want = subprocess.run(["git", "write-tree", "--prefix=p/"], env=env, check=True, cwd=d, capture_output=True, text=True).stdout.strip()
            except (OSError, subprocess.CalledProcessError):
                self.skipTest("git unavailable")
        self.assertEqual(F.tree_sha(files, "p"), want)


class Archive(unittest.TestCase):
    def setUp(self):
        self.lock = lock_for(FILES)
        self.members = {"root/" + k: v[1] for k, v in FILES.items()}
        self.members["root/other/ignored.txt"] = b"not wanted"

    def test_reads_only_wanted_and_verifies(self):
        files = F.read_archive(make_tar(self.members), self.lock)
        self.assertEqual(set(files), set(FILES))
        F.verify(files, self.lock)

    def test_modified_file_is_rejected_before_any_write(self):
        self.members["root/pkg/a"] = b"tampered\n"
        files = F.read_archive(make_tar(self.members), self.lock)
        with self.assertRaises(ValueError):
            F.verify(files, self.lock)

    def test_missing_required_file_is_rejected(self):
        del self.members["root/tool.py"]
        files = F.read_archive(make_tar(self.members), self.lock)
        with self.assertRaises(ValueError):
            F.verify(files, self.lock)

    def test_extra_file_inside_pinned_tree_changes_tree_hash(self):
        self.members["root/pkg/extra.py"] = b"x"
        files = F.read_archive(make_tar(self.members), self.lock)
        with self.assertRaises(ValueError):
            F.verify(files, self.lock)

    def test_symlink_and_traversal_are_refused(self):
        with self.assertRaises(ValueError):
            F.read_archive(make_tar(self.members, symlink=("root/pkg/link", "/etc/passwd")), self.lock)
        with self.assertRaises(ValueError):
            F.read_archive(make_tar({"root/pkg/../../evil": b"x"}), {"trees": {"pkg": "0" * 40}, "blobs": {}})

    def test_write_is_idempotent_and_never_overwrites_different_bytes(self):
        files = F.read_archive(make_tar(self.members), self.lock)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(F.write_files(files, self.lock, Path(d)), 3)
            self.assertEqual(F.write_files(files, self.lock, Path(d)), 0)
            (Path(d) / "tool.py").write_bytes(b"different")
            with self.assertRaises(FileExistsError):
                F.write_files(files, self.lock, Path(d))

    def test_main_check_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            tar = Path(d) / "s.tar.gz"
            tar.write_bytes(make_tar(self.members).read())
            lock = Path(d) / "lock.json"
            lock.write_text(json.dumps(self.lock))
            dest = Path(d) / "dest"
            dest.mkdir()
            self.assertEqual(F.main(["--tarball", str(tar), "--lock", str(lock), "--dest", str(dest), "--check-only"]), 0)
            self.assertEqual(list(dest.iterdir()), [])


class RealLock(unittest.TestCase):
    def test_lock_is_wellformed_and_pins_the_expected_tree(self):
        lock = F.load_lock()
        self.assertEqual(lock["commit"], "ee2067b9687fd3fc034e4854cb8910a8ad02e650")
        self.assertEqual(lock["trees"]["vincent/neural_fusion"], "68767ad028d488ef67b302560ea4a0c393db7d17")


if __name__ == "__main__":
    unittest.main()
