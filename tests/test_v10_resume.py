import pytest
import torch
from vincent.neural_fusion.v10_resume import Budget, Store, StagePaused, resumable_generation


def test_snapshot_integrity_and_partial(tmp_path):
    s = Store(tmp_path, {"parent":"a","steps":1024})
    s.save_step(64, {"next_step":64,"weights":torch.arange(4)})
    (tmp_path/"step-0128.incomplete").mkdir()
    assert s.latest_step()["next_step"] == 64
    assert torch.equal(s.latest_step()["weights"], torch.arange(4))
    with pytest.raises(FileExistsError):
        s.save_step(64, {"next_step":64})
    with pytest.raises(ValueError):
        Store(tmp_path, {"parent":"b"}).latest_step()
    p = next(tmp_path.glob("step-0064.*/payload"))
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        s.latest_step()


def test_budget_cache_and_batch_resume(tmp_path):
    ticks = [0]
    b = Budget(100, clock=lambda:ticks[0])
    s = Store(tmp_path, {"run":"test"})
    class Tok:
        def render_chat(self, messages, add_generation_prompt=True):
            return messages[0]["content"]
        def encode(self, text):
            return list(text)
    calls = []
    def generate(model, tok, prompts, batch_size):
        calls.append(prompts)
        ticks[0] += 11
        return [{"generated_text":p} for p in prompts]
    prompts = ["cccc","b","aaa","dd"]
    with pytest.raises(StagePaused):
        resumable_generation(s,b,"panel",None,Tok(),prompts,generate,batch_size=2)
    assert len(calls) == 1
    ticks[0] = 0
    b = Budget(100, clock=lambda:ticks[0])
    result = resumable_generation(s,b,"panel",None,Tok(),prompts,generate,batch_size=2)
    assert len(calls) == 2
    assert [r["generated_text"] for r in result] == prompts
    with pytest.raises(FileExistsError):
        s.put_json("panel-0000", [])


def test_readonly_inventory_partial_and_complete(tmp_path):
    import json
    from vincent.neural_fusion.v10_resume import inspect_original_checkpoint, file_sha
    root=tmp_path/"original"
    assert inspect_original_checkpoint(root)["checkpoint_status"]=="ABSENT"
    root.mkdir()
    (root/"model-00001.safetensors").write_bytes(b"fixture")
    assert inspect_original_checkpoint(root)["checkpoint_status"]=="PARTIAL_NO_COMPLETION_MARKER"
    for n in ("config.json","model.safetensors.index.json","tokenizer.json"):
        (root/n).write_text("{}")
    files={p.name:file_sha(p) for p in root.iterdir()}
    manifest={"shard_sha256":{"model-00001.safetensors":files["model-00001.safetensors"]},
              "config_sha256":files["config.json"],"index_sha256":files["model.safetensors.index.json"],
              "tokenizer_file_sha256":files["tokenizer.json"]}
    (root/"provenance_manifest.json").write_text(json.dumps(manifest))
    h=file_sha(root/"provenance_manifest.json")
    files["provenance_manifest.json"]=h
    (root/"VINCent_COMPLETE.json").write_text(json.dumps({"status":"PRIVATE_CHECKPOINT_READBACK_VERIFIED",
        "manifest_sha256":h,"public_distribution":False,"files":files,"bytes":sum((root/n).stat().st_size for n in files)}))
    (root/"v10-report.json").write_text(json.dumps({"checkpoint_manifest_sha256":h,"status":"A10G_V10_FUNCTIONAL_FUSION_COMPLETED"}))
    before={p.name:file_sha(p) for p in root.iterdir()}
    result=inspect_original_checkpoint(root)
    assert result["checkpoint_status"]=="STRUCTURAL_READBACK_VERIFIED"
    assert result["report_matches_manifest"] and not result["provider_run_bound"]
    assert before=={p.name:file_sha(p) for p in root.iterdir()}
    (root/"config.json").write_text("corrupt")
    assert inspect_original_checkpoint(root)["checkpoint_status"]=="INVALID_OR_INCOMPLETE"


def test_live_cpu_inventory_has_no_write_and_never_claims_capacity(tmp_path):
    from vincent.neural_fusion.v10_inventory import inventory,original
    before=list(tmp_path.iterdir())
    result=inventory(tmp_path)
    assert result["original"]["checkpoint_status"]=="ABSENT"
    assert result["continuation"]["status"]=="ABSENT"
    assert result["remote_storage_capacity_verified"] is False
    assert result["mount_observation"]["authoritative_remote_quota"] is False
    assert list(tmp_path.iterdir())==before
    cp=tmp_path/"native_sampled_functional_fusion_v10"
    cp.mkdir()
    (cp/"shard.safetensors").write_bytes(b"partial")
    assert inventory(tmp_path)["original"]["checkpoint_status"]=="PARTIAL_NO_COMPLETION_MARKER"
    (cp/"link").symlink_to(tmp_path)
    assert original(cp)["checkpoint_status"]=="INVALID_OR_INCOMPLETE"


def test_progress_counts_completed_records_not_partial_or_telemetry(tmp_path):
    store=Store(tmp_path,{"fixture":"progress"})
    assert store.progress()=={"records":0,"steps":0}
    store.put_json("curriculum-0000",{"n":1})
    store.put_json("telemetry-curriculum-0000",{"seconds":1})
    (tmp_path/"curriculum-0001.partial").mkdir()
    store.save_step(64,{"next_step":64,"weights":torch.arange(4)})
    assert store.progress()=={"records":2,"steps":64}
    marker=next(tmp_path.glob("step-0064.*/complete.json"))
    marker.write_text("{}")
    with pytest.raises(ValueError):store.progress()


def test_remote_budget_rejects_before_creating_attempt(tmp_path):
    store = Store(tmp_path, {"fixture":"bound"})
    store.byte_limit = 10
    with pytest.raises(ValueError, match="aggregate byte budget"):
        store.put_json("too-large", {"x":"some data"})
    assert list(tmp_path.iterdir()) == []


def test_oversize_serialization_never_reaches_volume(tmp_path):
    store = Store(tmp_path, {"fixture":"oversize"})
    with pytest.raises(ValueError, match="payload exceeds bound"):
        store._write("oversize", lambda p: p.write_bytes(b"12345"), 4)
    assert list(tmp_path.iterdir()) == []


def test_partial_attempt_bytes_count_against_aggregate(tmp_path):
    store = Store(tmp_path, {"fixture":"partial"})
    partial = tmp_path / "partial.old"
    partial.mkdir()
    (partial / "payload").write_bytes(b"x" * 200)
    assert store.stored_bytes() == 200
    store.byte_limit = 200
    with pytest.raises(ValueError, match="aggregate byte budget"):
        store.put_json("next", {"x":1})
    assert list(tmp_path.iterdir()) == [partial]
    assert (partial / "payload").read_bytes() == b"x" * 200


def test_evaluation_store_refuses_snapshots(tmp_path):
    store = Store(tmp_path, {"fixture":"evaluation"}, allow_snapshots=False)
    with pytest.raises(ValueError, match="Snapshots not allowed"):
        store.save_step(128, {"next_step":128,"weights":torch.arange(3)})
    assert list(tmp_path.iterdir()) == []


def test_reduced_payload_allowance_and_checkpoint_schedule():
    from vincent.neural_fusion.v10_resume import (
        MAX_STATE_BYTES, MAX_SNAPSHOTS, MAX_TRAIN_STORE_BYTES,
        MAX_EVAL_STORE_BYTES, MAX_CANDIDATE_PAYLOAD_BYTES, CHECKPOINT_EVERY,
    )
    assert CHECKPOINT_EVERY == 128
    assert MAX_SNAPSHOTS >= 1024 // CHECKPOINT_EVERY + 3
    assert MAX_TRAIN_STORE_BYTES + MAX_EVAL_STORE_BYTES + MAX_CANDIDATE_PAYLOAD_BYTES < 20 * MAX_STATE_BYTES


def test_first_slice_storage_has_strict_single_snapshot_cap(tmp_path):
    from vincent.neural_fusion.v10_resume import FIRST_SLICE_MAX_BYTES
    store=Store(tmp_path,{"fixture":"single"},first_slice=True)
    assert store.byte_limit==FIRST_SLICE_MAX_BYTES
    store.save_step(1,{"next_step":1,"weights":torch.arange(3)})
    with pytest.raises(ValueError,match="attempt limit"):
        store.save_step(2,{"next_step":2,"weights":torch.arange(3)})
    assert store.latest_step()["next_step"]==1
    assert len(list(tmp_path.glob("step-*")))==1
