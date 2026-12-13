import hashlib, io
import pytest
from vincent.neural_fusion.student_execution import plan,acquire_file,verified

def record(data):
    return {"file":"model-00000-of-00014.safetensors","bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}

def test_pinned_manifest():
    p=plan()
    assert p["total_weight_bytes"]==65248893184
    assert len(p["weights"])==15
    assert not p["acquisition_performed"]

def test_acquire_and_reuse_without_overwrite(tmp_path):
    r=record(b"verified sample")
    assert acquire_file(tmp_path,r,opener=lambda *a,**k:io.BytesIO(b"verified sample"))=="ACQUIRED_VERIFIED"
    assert verified(tmp_path/r["file"],r)
    def forbidden(*a,**k):raise AssertionError("Duplicate download")
    assert acquire_file(tmp_path,r,opener=forbidden)=="REUSED_VERIFIED"
    (tmp_path/r["file"]).write_bytes(b"existing asset")
    with pytest.raises(RuntimeError):acquire_file(tmp_path,r,opener=forbidden)
    assert (tmp_path/r["file"]).read_bytes()==b"existing asset"

def test_digest_mismatch_leaves_no_final_shard(tmp_path):
    r=record(b"right")
    with pytest.raises(ValueError):acquire_file(tmp_path,r,opener=lambda *a,**k:io.BytesIO(b"wrong"))
    assert not list(tmp_path.iterdir())

def test_path_rejection(tmp_path):
    with pytest.raises(ValueError):acquire_file(tmp_path,dict(record(b"x"),file="../other"))
