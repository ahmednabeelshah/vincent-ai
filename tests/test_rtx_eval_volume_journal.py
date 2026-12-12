from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from vincent.quant.evaluation import rtx_eval_resume as resume


class VolumeJournalTests(unittest.TestCase):
    def test_restart_preserves_legacy_and_reads_only_pending_items(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "base_replies.jsonl"
            original = b'{"item":"a","text":"saved"}\n'
            path.write_bytes(original)
            new = [{"item": "b", "text": "new"}]
            resume.write_chunk(path, new)
            resume.write_chunk(path, new)
            self.assertEqual(path.read_bytes(), original)
            merged, actual = resume.journal_records(path)
            self.assertEqual(actual, {"a": "saved", "b": "new"})
            self.assertTrue(merged.startswith(original))

    def test_rejects_checksum_corruption_and_duplicate_item(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "candidate_losses.jsonl"
            resume.write_chunk(path, [{"item": "a", "loss": 1.0}])
            path.write_text('{"item":"a","loss":2}\n')
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                resume.journal_records(path)
            next(path.with_suffix(".chunks").glob("*.jsonl")).write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                resume.journal_records(path)
