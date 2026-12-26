import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[1] / "notebooks/research/cpu_four_source_extract_authorized_pr146.py"
spec = importlib.util.spec_from_file_location("extract_pr146", PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Row(dict):
    def asDict(self):
        return dict(self)


class Session:
    def __init__(self, principal=m.WRITER_PRINCIPAL, parent=True, writer=True):
        self.principal = principal
        self.parent = parent
        self.writer = writer
        self.queries = []

    def sql(self, query):
        self.queries.append(query)
        self.query = query
        return self

    def collect(self):
        if self.query.startswith("SELECT"):
            return [Row(principal=self.principal)]
        is_parent = self.query.endswith("parent_readonly")
        rights = (["READ VOLUME"] if self.parent else []) if is_parent else (["READ VOLUME", "WRITE VOLUME"] if self.writer else ["READ VOLUME"])
        return [Row(Principal=self.principal, ActionType=r) for r in rights]


class AuthorizationTests(unittest.TestCase):
    def test_exact_writer_and_grants(self):
        self.assertIsNone(m.check_writer_authorization(Session()))

    def test_wrong_writer_no_grant_queries(self):
        s = Session(principal="other")
        self.assertEqual(m.check_writer_authorization(s), "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER")
        self.assertEqual(len(s.queries), 1)

    def test_missing_read_or_write(self):
        for s in (Session(parent=False), Session(writer=False)):
            self.assertEqual(m.check_writer_authorization(s), "DIRECT_VOLUME_GRANTS_NOT_VERIFIED")

    def test_blocked_identity_no_migration(self):
        with patch.object(m, "spark", Session(principal="other"), create=True), patch.object(m, "run_migration") as migrate, patch.object(m, "_emit") as emit:
            m._main()
            migrate.assert_not_called()
            self.assertEqual(emit.call_args.args[0]["stopped_reason"], "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER")

    def test_fixed_extract_mode(self):
        with patch.object(m, "spark", Session(), create=True), patch.object(m.Path, "resolve", lambda p: p), patch.object(m.Path, "is_symlink", return_value=False), patch.object(m.Path, "exists", return_value=False), patch.object(m, "run_migration", return_value={"status":"STAGE_COMPLETE_READY_TO_PUBLISH"}) as migrate, patch.object(m, "_emit") as emit:
            m._main()
            self.assertEqual(migrate.call_args.kwargs["mode"], "extract_only")
            self.assertEqual(migrate.call_args.kwargs["parent_dir"], m.PARENT_PATH)
            self.assertTrue(migrate.call_args.kwargs["strict_counts"])
            self.assertEqual(emit.call_args.args[0]["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
