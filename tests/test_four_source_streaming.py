"""Synthetic real-stream-path tests; no live downloads."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from http.client import IncompleteRead

from vincent.four_source_migration import hf_extractor as package

ROOT = Path(__file__).resolve().parents[1]
def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "notebooks/research" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

MODULES = (load("cpu_four_source_extract_authorized_pr146"), load("cpu_four_source_migration_complete"), package)
REPO = "moonshotai/Kimi-K3.1-Pro"
SHARD = "model-00001-of-00001.safetensors"

class Response:
    def __init__(self, size, *, status=200, headers=None, payload=b"", fail_after=None):
        self.size, self.status, self.pos = size, status, 0
        self.headers = {"Content-Length": str(size)} if headers is None else headers
        self.payload, self.fail_after, self.reads = payload, fail_after, []
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self, n):
        self.reads.append(n)
        if self.fail_after is not None and self.pos >= self.fail_after:
            raise IncompleteRead(b"xy", n)
        n = min(n, self.size-self.pos)
        part = self.payload[self.pos:self.pos+n]
        self.pos += n
        return part + b" " * (n-len(part))

def make(m, **kwargs):
    return (m.PinnedHFExtractor if m is package else m.StrictHFExtractor)(**kwargs)

def budget(m, x):
    return x.budget if m is package else x

def fetch_range(m, x, *args):
    return (x._fetch_range if m is package else x.fetch_range)(*args)

class StreamingTests(unittest.TestCase):
    def test_exact_oversize_kimi_index_streams_under_bound(self):
        payload = json.dumps({"weight_map": {"weight": SHARD}}).encode()
        for m in MODULES:
            with self.subTest(module=m.__name__):
                size = m._PINNED_INDEX_BYTES[REPO]
                self.assertEqual(size, 59_776_878)
                r = Response(size, payload=payload)
                x = make(m, budget_bytes=size+4096)
                with patch.object(m, "urlopen", return_value=r):
                    self.assertEqual(x.fetch_index(REPO, m.APPROVED_SOURCES[REPO]), {"weight":SHARD})
                self.assertEqual(budget(m,x).used_bytes, size)
                self.assertEqual(budget(m,x).per_repo_bytes[REPO],size)
                self.assertEqual(budget(m,x).requests,1)
                self.assertLessEqual(max(r.reads), 1024*1024)

    def test_index_budget_admits_no_overlimit_request(self):
        for m in MODULES:
            x = make(m, budget_bytes=33554432)
            with patch.object(m, "urlopen") as open_:
                with self.assertRaises(m.DownloadBudgetExceeded):
                    x.fetch_index(REPO, m.APPROVED_SOURCES[REPO])
                open_.assert_not_called()
            self.assertEqual(budget(m,x).used_bytes,0)

    def test_range_wrong_status_content_range_and_encoding_never_read(self):
        for m in MODULES:
            for status, headers in ((200,{"Content-Length":"8"}),(206,{"Content-Range":"bytes 0-7/7"}),(206,{"Content-Range":"bytes 0-7/100","Content-Encoding":"gzip"})):
                r = Response(8,status=status,headers=headers)
                x = make(m,budget_bytes=20)
                with patch.object(m,"urlopen",return_value=r), self.assertRaises(ValueError):
                    fetch_range(m,x,REPO,m.APPROVED_SOURCES[REPO],SHARD,0,8)
                self.assertEqual(r.reads, [])
                self.assertEqual(budget(m,x).used_bytes,0)

    def test_incomplete_read_retry_charges_partial_and_rechecks_budget(self):
        for m in MODULES:
            x = make(m,budget_bytes=9)
            r = Response(8,status=206,headers={"Content-Length":"8","Content-Range":"bytes 0-7/100"},fail_after=0)
            with patch.object(m,"urlopen",return_value=r) as open_,patch.object(m.time,"sleep"):
                with self.assertRaises(m.DownloadBudgetExceeded):
                    fetch_range(m,x,REPO,m.APPROVED_SOURCES[REPO],SHARD,0,8)
                self.assertEqual(open_.call_count,1)
            self.assertEqual(budget(m,x).used_bytes,2)

    def test_successful_retry_charges_partial_plus_success(self):
        for m in MODULES:
            x = make(m,budget_bytes=10)
            def r(fail): return Response(8,status=206,headers={"Content-Length":"8","Content-Range":"bytes 0-7/100"},payload=b"abcdefgh",fail_after=fail)
            with patch.object(m,"urlopen",side_effect=[r(0),r(None)]),patch.object(m.time,"sleep"):
                self.assertEqual(fetch_range(m,x,REPO,m.APPROVED_SOURCES[REPO],SHARD,0,8),b"abcdefgh")
            self.assertEqual(budget(m,x).used_bytes,10)
            self.assertEqual(budget(m,x).requests,2)

    def test_index_cache_receipt_rejects_modified_bytes(self):
        raw = json.dumps({"weight_map":{"x":SHARD}}).encode()
        for m in MODULES:
            with tempfile.TemporaryDirectory() as td:
                def mk(): return make(m,budget_bytes=10000,cache_dir=Path(td),fetcher=lambda u,h,t:(200,{},raw))
                rev=m.APPROVED_SOURCES[REPO]
                self.assertEqual(mk().fetch_index(REPO,rev),{"x":SHARD})
                x=mk()
                self.assertEqual(x.fetch_index(REPO,rev),{"x":SHARD})
                self.assertEqual(budget(m,x).used_bytes,0)
                path=next(Path(td).glob("*_raw_v2.json"))
                path.write_bytes(raw+b" ")
                with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                    mk().fetch_index(REPO,rev)

    def test_range_budget_accumulates_across_requests(self):
        for m in MODULES:
            x=make(m,budget_bytes=12)
            r=Response(8,status=206,headers={"Content-Length":"8","Content-Range":"bytes 0-7/100"},payload=b"abcdefgh")
            with patch.object(m,"urlopen",return_value=r) as open_:
                self.assertEqual(fetch_range(m,x,REPO,m.APPROVED_SOURCES[REPO],SHARD,0,8),b"abcdefgh")
                with self.assertRaises(m.DownloadBudgetExceeded):
                    fetch_range(m,x,REPO,m.APPROVED_SOURCES[REPO],SHARD,8,8)
                self.assertEqual(open_.call_count,1)
            self.assertEqual(budget(m,x).used_bytes,8)

if __name__ == "__main__": unittest.main()
