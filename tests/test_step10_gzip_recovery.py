import gzip
import json
import pytest
from vincent.quant.evaluation import contamination as QC
from vincent.evalsuite.contamination import CANARY_GUID, scan_canary

def test_gzip_rows_and_canary(tmp_path):
    p=tmp_path/"train.jsonl.gz"
    rows=[{"prompt":"Unicode ₹ café"}, {"prompt":CANARY_GUID}]
    with gzip.open(p,"wt",encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
    assert list(QC._iter_rows([p]))==[(0,r) for r in rows]
    assert scan_canary([p])==[str(p)]
    plain=tmp_path/"train.jsonl"
    plain.write_bytes(gzip.decompress(p.read_bytes()))
    assert list(QC._iter_rows([plain]))==list(QC._iter_rows([p]))
    assert QC._file_sha(p)!=QC._file_sha(plain)

def test_invalid_utf8_fails_closed(tmp_path):
    p=tmp_path/"train.jsonl.gz"
    p.write_bytes(gzip.compress(b"\xff\n"))
    with pytest.raises(UnicodeDecodeError):
        list(QC._iter_rows([p]))
    with pytest.raises(UnicodeDecodeError):
        scan_canary([p])
