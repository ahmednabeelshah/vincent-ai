from importlib.machinery import SourceFileLoader
from pathlib import Path
import unittest
from unittest.mock import patch

helper = SourceFileLoader("vincent_git", str(Path(__file__).with_name("vincent-git"))).load_module()


class GitCommands(unittest.TestCase):
    def test_protected_paths(self):
        for path in (".github/workflows/ci.yml", "infra/deploy.py", "src/.env", "credentials.json", "../src.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                helper.check_paths([path])

    def test_push_pins_remote_branch_and_preflights_history(self):
        base, head = "a" * 40, "b" * 40
        ref = "refs/heads/research/mobile"
        remote = b"https://github.com/ahmednabeelshah/vincent-ai.git\n"
        push = ("push", "--no-follow-tags", "--recurse-submodules=no", "origin", f"{head}:{ref}")
        replies = [str(Path.cwd()).encode(), b"research/mobile", remote, remote,
                   f"{base} {ref}\n".encode(), head.encode(), b"", head.encode(), b"", b"src.py\0", b""]
        with patch.object(helper, "git", side_effect=replies) as git:
            helper.main(["push"])
            self.assertEqual(git.call_args.args, push)
        for bad in (b".github/workflows/ci.yml\0", b"infra/deploy.py\0"):
            with patch.object(helper, "git", side_effect=replies[:-2] + [bad]) as git:
                with self.assertRaises(ValueError):
                    helper.main(["push"])
                self.assertNotIn(push, [call.args for call in git.call_args_list])
        with patch.object(helper, "git", side_effect=[str(Path.cwd()).encode(), b"main"]) as git:
            with self.assertRaises(ValueError):
                helper.main(["push"])
            self.assertEqual(git.call_count, 2)
