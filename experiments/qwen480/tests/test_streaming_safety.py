"""Offline transport, RAM budget and checkpoint consistency contracts."""
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from q480 import MODEL_REPO, PINNED_REVISION
from q480.engine import Checkpoint
from q480.rangeio import RangeClient, TensorStore


class Body(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers = status, headers

    def geturl(self):
        return "https://fixture.invalid/range"


def client():
    return RangeClient("https://fixture.invalid", "tiny/test", "test", max_retries=1)


class TransportTests(unittest.TestCase):
    def read(self, body, size=8):
        c = client()
        with patch.object(c, "resolve", return_value={"direct": "https://fixture.invalid/data", "size": size}), patch(
            "q480.rangeio.urllib.request.urlopen", return_value=body
        ):
            return c.get_range("f", 2, 3)

    def test_valid_ranges_and_small_file(self):
        self.assertEqual(self.read(Body(b"234", 206, {"Content-Range": "bytes 2-4/8", "Content-Length": "3"})), b"234")
        self.assertEqual(self.read(Body(b"01234567", 200, {})), b"234")

    def test_reject_wrong_total_short_body_and_encoding(self):
        cases = [
            Body(b"234", 206, {"Content-Range": "bytes 2-4/9"}),
            Body(b"234", 206, {"Content-Range": "bytes 2-4/*"}),
            Body(b"23", 206, {"Content-Range": "bytes 2-4/8"}),
            Body(b"2345", 206, {"Content-Range": "bytes 2-4/8"}),
            Body(b"234", 206, {"Content-Range": "bytes 2-4/8", "Content-Length": "4"}),
            Body(b"234", 206, {"Content-Range": "bytes 2-4/8", "Content-Encoding": "gzip"}),
            Body(b"0123456", 200, {}),
        ]
        for body in cases:
            with self.subTest(headers=body.headers):
                with self.assertRaises(IOError):
                    self.read(body)

    def test_unknown_or_big_file_never_reads_whole_body(self):
        for size in (None, 1 << 30):
            b = Body(b"01234567", 200, {})
            with patch.object(b, "read", wraps=b.read) as read:
                with self.assertRaises(IOError):
                    self.read(b, size)
                read.assert_not_called()

    def test_official_model_pin(self):
        with self.assertRaises(ValueError):
            RangeClient("https://huggingface.co", MODEL_REPO, "main")
        c = RangeClient("https://huggingface.co", MODEL_REPO, PINNED_REVISION)
        for headers in ({"Content-Length": "8"}, {"Content-Length": "8", "x-repo-commit": "b" * 40}):
            with patch.object(c._plain, "open", return_value=Body(b"", 200, headers)):
                with self.assertRaisesRegex(IOError, "revision"):
                    c.resolve("f", force=True)

    def test_head_failure_retried(self):
        c = client()
        c.max_retries = 2
        body = Body(b"234", 206, {"Content-Range": "bytes 2-4/8"})
        with patch.object(c, "resolve", side_effect=[OSError("fixture HEAD failure"), {"direct": "https://fixture.invalid/data", "size": 8}]) as resolve, patch(
            "q480.rangeio.urllib.request.urlopen", return_value=body
        ), patch("q480.rangeio.time.sleep"):
            self.assertEqual(c.get_range("f", 2, 3), b"234")
            self.assertEqual(resolve.call_count, 2)
            self.assertEqual(c.acct.snapshot()["retries"], 1)


class FixtureSource:
    def __init__(self):
        self.calls = []
    def get_range(self, fname, offset, length):
        self.calls.append((fname, offset, length))
        return bytearray(range(offset, offset + length))


class StoreTests(unittest.TestCase):
    def test_batch_not_refetched_when_cache_cannot_hold_it(self):
        names = ["a", "b", "c"]
        for budget in (0, 4):
            src = FixtureSource()
            st = TensorStore(src, {n: "shard" for n in names}, cache_bytes=budget, workers=1)
            st.headers["shard"] = {"base": 0, "tensors": {
                n: {"data_offsets": [4*i, 4*(i+1)], "shape": [2], "dtype": "BF16"}
                for i,n in enumerate(names)}}
            try:
                results = st.get_many(names + ["a"])
                self.assertEqual(len(results), 4)
                self.assertEqual(src.calls, [("shard", 0, 12)])
                self.assertTrue(torch.equal(results[0], results[3]))
                self.assertLessEqual(st.cache_used, budget)
            finally:
                st.pool.shutdown(wait=True)

    def test_untrusted_saved_header_revalidated(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "shard.json"), "w") as f:
                json.dump({"base": -1}, f)
            st = TensorStore(FixtureSource(), {}, header_dir=d)
            correct = {"base": 8, "tensors": {}}
            try:
                with patch("q480.rangeio.parse_header", return_value=correct) as parse:
                    self.assertEqual(st.header("shard"), correct)
                    self.assertEqual(st.header("shard"), correct)
                    parse.assert_called_once()
                with open(os.path.join(d, "shard.json")) as f:
                    self.assertEqual(json.load(f), correct)
            finally:
                st.pool.shutdown(wait=True)


class ResumeTests(unittest.TestCase):
    def test_identity_mismatch_and_legacy_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Checkpoint(d)
            ck.bind_identity({"prompt": [1]})
            ck.bind_identity({"prompt": [1]})
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                ck.bind_identity({"prompt": [2]})
        with tempfile.TemporaryDirectory() as d:
            ck = Checkpoint(d)
            with open(os.path.join(d, "state.json"), "w") as f:
                f.write("{}")
            with self.assertRaisesRegex(ValueError, "legacy checkpoint"):
                ck.bind_identity({"prompt": [1]})
            self.assertTrue(os.path.exists(os.path.join(d, "state.json")))

    def test_partial_write_is_not_silently_resumed(self):
        def kv(length):
            x = torch.zeros((1, 2, length, 4), dtype=torch.bfloat16)
            return {"k": x, "v": x.clone()}
        Checkpoint.validate_kv([kv(5), kv(3)], 3, 2, 1)
        with self.assertRaisesRegex(ValueError, "layer 1"):
            Checkpoint.validate_kv([kv(5), kv(5)], 3, 2, 1)
        with self.assertRaisesRegex(ValueError, "layer 0"):
            Checkpoint.validate_kv([kv(3), kv(3)], 3, 2, 1)


if __name__ == "__main__":
    unittest.main()
