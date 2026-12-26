import importlib.util
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from test_four_source_extract_authorized_pr146 import Session
path=Path(__file__).resolve().parents[1]/"notebooks/research/cpu_four_source_publish_authorized_pr146.py"
spec=importlib.util.spec_from_file_location("publish_pr146",path)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
class PublishTests(TestCase):
    def test_wrong_writer_never_writes(self):
        with patch.object(m,"spark",Session(principal="other"),create=True),patch.object(m,"run_migration") as run,patch.object(m,"_emit") as emit:
            m._main()
            run.assert_not_called()
            self.assertEqual(emit.call_args.args[0]["verdict"],"HOLD")
    def test_publish_only_or_recover(self):
        for exists,mode in ((False,"publish_only"),(True,"verify_only")):
            with patch.object(m,"spark",Session(),create=True),patch.object(m.Path,"resolve",lambda p:p),patch.object(m.Path,"is_symlink",return_value=False),patch.object(m.Path,"exists",return_value=exists),patch.object(m,"verify_parent"),patch.object(m,"run_migration",return_value={"status":"CANDIDATE_INTEGRITY_VERIFIED","promoted":False}) as run,patch.object(m,"_emit") as emit:
                m._main()
                self.assertEqual(run.call_args.kwargs["mode"],mode)
                self.assertEqual(run.call_args.kwargs["stage_dir"],m.STAGE_PATH)
                self.assertTrue(run.call_args.kwargs["strict_counts"])
                receipt=emit.call_args.args[0]
                self.assertEqual(receipt["verdict"],"PASS")
                self.assertFalse(receipt["promotion_allowed"])
    def test_missing_grants_never_writes(self):
        with patch.object(m,"spark",Session(writer=False),create=True),patch.object(m,"run_migration") as run,patch.object(m,"_emit") as emit:
            m._main()
            run.assert_not_called()
            self.assertEqual(emit.call_args.args[0]["verdict"],"HOLD")
