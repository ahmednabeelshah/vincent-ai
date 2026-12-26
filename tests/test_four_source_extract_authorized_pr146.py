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
    def __init__(self, principal=m.WRITER_PRINCIPAL, parent=True, writer=True, grant_principal=None, inherited=False, wrong_volume=False, deny=False):
        self.principal = principal
        self.parent = parent
        self.writer = writer
        self.queries = []
        self.grant_principal = grant_principal or self.principal
        self.inherited = inherited
        self.wrong_volume = wrong_volume
        self.deny = deny

    def sql(self, query):
        self.queries.append(query)
        self.query = query
        return self

    def collect(self):
        if self.query.startswith("SELECT"):
            return [Row(principal=self.principal)]
        is_parent = self.query.endswith("parent_readonly")
        rights = (["READ VOLUME"] if self.parent else []) if is_parent else (["READ VOLUME", "WRITE VOLUME"] if self.writer else ["READ VOLUME"])
        volume = self.query.rsplit(" ", 1)[-1]
        if self.deny:
            rights.append("DENY READ VOLUME")
        return [Row(Principal=self.grant_principal, ActionType=r,
                    ObjectType="SCHEMA" if self.inherited else "VOLUME",
                    ObjectKey="workspace.default.unrelated" if self.wrong_volume else volume)
                for r in rights]


class AuthorizationTests(unittest.TestCase):
    def test_exact_writer_and_grants(self):
        session = Session()
        self.assertIsNone(m.check_writer_authorization(session))
        self.assertIn("SHOW GRANTS `" + m.WRITER_PRINCIPAL + "` ON VOLUME workspace.default.vincent_parent_readonly", session.queries)
        self.assertEqual(m.WRITER_PRINCIPAL, "18be4dba-8724-4a92-aae1-461d83bb3e1b")

    def test_wrong_writer_no_grant_queries(self):
        s = Session(principal="other")
        self.assertEqual(m.check_writer_authorization(s), "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER")
        self.assertEqual(len(s.queries), 1)

    def test_missing_read_or_write(self):
        self.assertEqual(m.check_writer_authorization(Session(parent=False)), "PARENT_READ_VOLUME_GRANT_NOT_VERIFIED")
        self.assertEqual(m.check_writer_authorization(Session(writer=False)), "SYNC_READ_WRITE_VOLUME_GRANTS_NOT_VERIFIED")

    def test_display_name_is_not_identity(self):
        self.assertEqual(m.check_writer_authorization(Session(principal="vincent-checkpoint-sync")),
                         "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER")

    def test_other_uuid_is_denied(self):
        self.assertEqual(m.check_writer_authorization(Session(principal="18be4dba-8724-4a92-aae1-461d83bb3e1c")),
                         "RUN_AS_NOT_VERIFIED_DEDICATED_WRITER")

    def test_unrelated_grants_are_not_authority(self):
        for session in (Session(grant_principal="other"), Session(inherited=True), Session(wrong_volume=True), Session(deny=True)):
            self.assertEqual(m.check_writer_authorization(session), "PARENT_READ_VOLUME_GRANT_NOT_VERIFIED")

    def test_grant_query_failure_does_not_migrate(self):
        session = Session()
        with patch.object(session, "sql", side_effect=PermissionError("no authority")), patch.object(m, "spark", session, create=True), patch.object(m, "run_migration") as migrate, patch.object(m, "_emit") as emit:
            m._main()
            migrate.assert_not_called()
            self.assertIn("AUTHORIZATION_QUERY_UNAVAILABLE", emit.call_args.args[0]["stopped_reason"])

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
            self.assertTrue(emit.call_args.args[0]["authorization_verified"])
            self.assertEqual(emit.call_args.args[0]["runtime_principal_uuid"], m.WRITER_PRINCIPAL)


if __name__ == "__main__":
    unittest.main()
