from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import copy
import datetime as dt

import pytest
import torch

from vincent.distill_xarch import toy
from vincent.distill_xarch.experiment import cached_pipeline
from vincent.distill_xarch.provenance import (GenerationSpec, ProvenanceError, TeacherRegistry, fingerprint_files,
                                              fingerprint_state_dict, load_records, save_records)
from vincent.distill_xarch.teacher import HFTeacher


@pytest.fixture(scope="module")
def pipe():
    return cached_pipeline(0)


@pytest.fixture(scope="module")
def small():
    """A fresh registry with one untrained tiny teacher (cheap; safe to mutate in tests)."""
    tok = toy.build_tokenizer(400, individual_digits=False)
    reg = TeacherRegistry()
    t = HFTeacher("t-small", toy.make_teacher_model(tok, hidden=32, seed=5), tok, reg)
    items = toy.make_items(0)["validation"][:4]
    return reg, t, tok, items


def _reasons(reg, recs, rescore=False):
    return reg.filter_valid(recs, rescore=rescore)[1]


def test_records_carry_full_provenance_and_match_loaded_weights(pipe):
    world, prep, _ = pipe
    recs = prep["records"]
    assert len(recs) == len(world.teachers) * 3 * sum(len(v) for v in world.items.values())
    for r in recs[:: max(1, len(recs) // 50)]:
        p = r.provenance
        t = world.registry.get(p.teacher_id)
        assert p.fingerprint == t.fingerprint == fingerprint_state_dict(t.model)
        assert p.fingerprint.startswith("sha256:") and p.fingerprint_kind == "state_dict"
        assert p.generation["temperature"] == 0.7 and p.generation["num_samples"] == 3
        assert dt.datetime.fromisoformat(p.timestamp).tzinfo is not None
        assert len(r.gen_logprobs) == len(r.gen_token_ids) and all(x <= 0 for x in r.gen_logprobs)
        assert len(r.scores.topk_ids[0]) == 8 if r.scores.token_ids else True
    assert prep["rescore_check"]["passed"] == prep["rescore_check"]["n"] > 0
    fps = {world.registry.get(t).fingerprint for t in world.teachers}
    assert len(fps) == len(world.teachers)                         # distinct teachers, distinct fingerprints


def test_generation_is_real_and_rescorable(small):
    reg, t, tok, items = small
    recs = t.generate(items, GenerationSpec(max_new_tokens=6, num_samples=2, seed=3))
    assert len(recs) == 8
    ok, bad = reg.filter_valid(recs, rescore=True)
    assert len(ok) == 8 and not bad
    # identical seed -> identical outputs (reproducible), and logprobs match a fresh teacher-forced pass
    again = t.generate(items, GenerationSpec(max_new_tokens=6, num_samples=2, seed=3))
    assert [r.gen_token_ids for r in recs] == [r.gen_token_ids for r in again]
    assert t.rescore_diff(recs[0]) < 1e-4


def test_missing_or_incomplete_provenance_rejected(pipe):
    world, prep, _ = pipe
    r = copy.deepcopy(prep["records"][0])
    r.provenance = None
    with pytest.raises(ProvenanceError) as e:
        world.registry.validate(r)
    assert e.value.reason == "missing_provenance"
    r2 = copy.deepcopy(prep["records"][0])
    r2.provenance.generation = {}
    r2.seal()
    assert _reasons(world.registry, [r2]) == {"incomplete_provenance": 1}
    d = prep["records"][0].to_dict()
    d.pop("provenance")
    from vincent.distill_xarch.provenance import TeacherRecord
    assert _reasons(world.registry, [TeacherRecord.from_dict(d)]) == {"missing_provenance": 1}


def test_fingerprint_mismatch_rejected(pipe, small):
    world, prep, _ = pipe
    r = copy.deepcopy(prep["records"][0])
    # claim another teacher's weights: the loaded teacher's fingerprint differs
    other = [t for t in world.teachers if t != r.provenance.teacher_id][0]
    r.provenance.fingerprint = world.registry.get(other).fingerprint
    r.seal()
    assert _reasons(world.registry, [r]) == {"fingerprint_mismatch": 1}
    # a record from a teacher id the registry never loaded
    reg, t, tok, items = small
    foreign = t.generate(items[:1], GenerationSpec(max_new_tokens=4, do_sample=False))
    assert _reasons(world.registry, foreign) == {"unknown_teacher": 1}


def test_weights_changed_after_registration_refused(small):
    reg, t, tok, items = small
    recs = t.generate(items[:1], GenerationSpec(max_new_tokens=4, do_sample=False))
    saved = {k: v.clone() for k, v in t.model.state_dict().items()}
    with torch.no_grad():
        next(t.model.parameters()).add_(0.1)
    try:
        with pytest.raises(ProvenanceError) as e:
            reg.check_live("t-small")
        assert e.value.reason == "teacher_weights_changed"
        with pytest.raises(ProvenanceError):
            t.generate(items[:1], GenerationSpec(max_new_tokens=4, do_sample=False))
        # records claiming the registered fingerprint no longer re-score against the modified weights
        assert _reasons(reg, recs, rescore=True) == {"rescore_mismatch": 1}
    finally:
        t.model.load_state_dict(saved)
    reg.check_live("t-small")


def test_tampered_or_fabricated_records_rejected(pipe):
    world, prep, _ = pipe
    reg = world.registry
    base = next(r for r in prep["records"] if r.provenance.teacher_id == "teacher-alpha" and r.response)
    edited = copy.deepcopy(base)
    edited.response = edited.response + " "
    assert _reasons(reg, [edited]) == {"digest_mismatch": 1}                    # edited without re-sealing
    edited.seal()
    assert _reasons(reg, [edited]) == {"inconsistent_record": 1}                # text no longer matches its tokens
    fab = copy.deepcopy(base)
    fab.gen_logprobs = [0.0] * len(fab.gen_logprobs)                            # "fully confident" fabrication
    fab.seal()
    assert not _reasons(reg, [fab])                                             # structurally valid ...
    assert _reasons(reg, [fab], rescore=True) == {"rescore_mismatch": 1}        # ... but the teacher disagrees
    future = copy.deepcopy(base)
    future.provenance.timestamp = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=1)).isoformat()
    future.seal()
    assert _reasons(reg, [future]) == {"bad_timestamp": 1}


def test_signed_registry_rejects_resealed_records(small):
    _, _, tok, items = small
    reg = TeacherRegistry(signing_key=b"k" * 32)
    t = HFTeacher("signed", toy.make_teacher_model(tok, hidden=32, seed=6), tok, reg)
    recs = t.generate(items[:2], GenerationSpec(max_new_tokens=4, do_sample=False))
    assert recs[0].digest.startswith("hmac-sha256:") and not _reasons(reg, recs)
    forged = copy.deepcopy(recs[0])
    forged.provenance.generation["temperature"] = 0.0
    forged.seal()                                                               # attacker re-seals without the key
    assert _reasons(reg, [forged]) == {"digest_mismatch": 1}


def test_jsonl_roundtrip_and_file_fingerprint(small, tmp_path):
    reg, t, tok, items = small
    recs = t.generate(items[:2], GenerationSpec(max_new_tokens=4, do_sample=False))
    save_records(recs, tmp_path / "r.jsonl")
    back = load_records(tmp_path / "r.jsonl")
    assert [r.to_dict() for r in back] == [r.to_dict() for r in recs]
    assert not _reasons(reg, back, rescore=True)
    ck = tmp_path / "ckpt"
    t.model.save_pretrained(ck)
    fp = fingerprint_files(ck)
    assert fp == fingerprint_files(ck) and fp.startswith("sha256:")
    reg2 = TeacherRegistry()
    import transformers
    m = transformers.Qwen3ForCausalLM.from_pretrained(ck)
    t2 = HFTeacher("from-files", m, tok, reg2, checkpoint_path=ck)
    r2 = t2.generate(items[:1], GenerationSpec(max_new_tokens=4, do_sample=False))
    assert r2[0].provenance.fingerprint_kind == "files" and r2[0].provenance.fingerprint == fp
    assert not _reasons(reg2, r2)
    (ck / "config.json").write_text((ck / "config.json").read_text() + " ")
    assert fingerprint_files(ck) != fp                                          # any byte change moves the fingerprint
