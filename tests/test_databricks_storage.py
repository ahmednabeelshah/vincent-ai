import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vincent.optimization_engine import databricks_storage as ds


class DatabricksStorageTests(unittest.TestCase):
    def test_protected_volume_paths_refused(self):
        client = ds.DatabricksVolumeStorageClient("https://example.invalid", "dummy", "bearer_token")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "x.bin"
            f.write_bytes(b"abc")
            for bad in (
                "/Volumes/workspace/default/vincent_checkpoint_sync/candidate-four-source-pr146-cbecca1/x.bin",
                "/Volumes/workspace/default/vincent_checkpoint_sync/_staging/x.bin",
                "/Volumes/workspace/default/vincent_checkpoint_sync/verification/x.bin",
                "/tmp/not-a-volume/x.bin",
            ):
                with self.assertRaises((PermissionError, ValueError)):
                    client.upload_file(f, bad)

    def test_auth_precedence_prefers_checkpoint_oauth_then_pat(self):
        with patch.dict(
            "os.environ",
            {
                "DATABRICKS_HOST": "https://example.invalid/",
                "DATABRICKS_CHECKPOINT_CLIENT_ID": "cid-ckpt",
                "DATABRICKS_CHECKPOINT_CLIENT_SECRET": "sec-ckpt",
                "DATABRICKS_TOKEN": "pat-fallback",
            },
            clear=True,
        ):
            with patch.object(ds, "_oauth_m2m_token", return_value="tok-oauth") as m:
                host, tok, mode = ds.resolve_storage_auth()
                self.assertEqual(host, "https://example.invalid")
                self.assertEqual(tok, "tok-oauth")
                self.assertEqual(mode, "oauth_m2m_checkpoint")
                m.assert_called_once()

            with patch.object(ds, "_oauth_m2m_token", side_effect=RuntimeError("denied")):
                host, tok, mode = ds.resolve_storage_auth()
                self.assertEqual(tok, "pat-fallback")
                self.assertEqual(mode, "bearer_token")

    def test_pinned_constants_match_four_source_candidate(self):
        self.assertEqual(ds.EXPECTED_TOTAL_COEFFICIENTS, 617_426_443)
        self.assertEqual(ds.EXPECTED_TRAINABLE_COEFFICIENTS + ds.EXPECTED_FROZEN_COEFFICIENTS, 617_426_443)
        self.assertEqual(ds.EXPECTED_PHYSICAL_ELEMENTS, 617_604_400)
        self.assertEqual(ds.EXPECTED_TENSOR_COUNT, 645)
        self.assertEqual(ds.EXPECTED_PEER_COUNT, 27)
        self.assertEqual(len(ds.PINNED_CANDIDATE_MANIFEST_SHA256), 64)


if __name__ == "__main__":
    unittest.main()
