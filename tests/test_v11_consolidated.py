import json

import pytest
import torch
import torch.nn.functional as F

import native_runtime
from tests.test_v11_execution import _expanded_model
from vincent.neural_fusion import v11_databricks
from vincent.neural_fusion.v10_resume import file_sha
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint
from vincent.neural_fusion.v11_corpus import prepare_supervised_corpus
from vincent.neural_fusion.v11_distillation import _safe_masked_ce
from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint


def _record(ident, split, prompt, expression, answer):
    return {"id": ident, "group": ident, "split": split, "prompt": prompt, "response": f"ANSWER: {answer}",
            "spec": {"verifier": "exact_math", "expression": expression, "tolerance": 0}}


def _corpus(tokenizer):
    return {
        "schema": "vincent-v11-supervised-corpus-v1", "dataset": "nvidia/OpenMathReasoning",
        "revision": "a" * 40, "tokenizer_sha256": tokenizer.sha256(),
        "records": [
            _record("fit", "train", "Add 19 to 23.", "19+23", 42),
            _record("retain", "replay", "Compute 6 times 7.", "6*7", 42),
            _record("validate", "validation", "Find half of 140.", "140/2", 70),
            _record("test", "heldout", "Square the number 12.", "12**2", 144),
        ],
    }


def _rights(corpus, pin):
    # Mock rights for repository-generated arithmetic. This is never a live admission.
    return {"schema": "vincent-v11-dataset-rights-v1", "dataset": corpus["dataset"],
            "revision": corpus["revision"], "scope": "training-and-evaluation", "license": "MIT",
            "training_approved": True, "corpus_sha256": pin}


@pytest.mark.parametrize("reason", ["wrong-answer", "cross-split", "near-duplicate", "rights", "tokenizer", "group"])
def test_corpus_has_fail_closed_admission_and_isolation(reason):
    _, tokenizer, _ = _expanded_model()
    doc = _corpus(tokenizer)
    pin = "b" * 64
    rights = _rights(doc, pin)
    if reason == "wrong-answer":
        doc["records"][0]["response"] = "ANSWER: 43"
    elif reason == "cross-split":
        doc["records"][-1]["prompt"] = "  ADD 19 to 23. "
    elif reason == "near-duplicate":
        doc["records"][0]["prompt"] = "Calculate the total when adding exactly nineteen items to twenty-three items."
        doc["records"][-1]["prompt"] = doc["records"][0]["prompt"] + "!"
    elif reason == "rights":
        rights["corpus_sha256"] = "1" * 64
    elif reason == "tokenizer":
        doc["tokenizer_sha256"] = "1" * 64
    else:
        doc["records"][0]["group"] = "test"
    with pytest.raises(ValueError):
        prepare_supervised_corpus(doc, rights, tokenizer, corpus_sha256=pin, rights_sha256="c" * 64,
                                  max_seq_len=128, seed=13)


def test_sft_fit_resume_evaluate_export_and_serve(tmp_path, monkeypatch):
    monkeypatch.setattr(v11_databricks, "_VOLUMES_ROOT", tmp_path)
    model, tokenizer, _ = _expanded_model()
    staging, parent = tmp_path / "staging", tmp_path / "v10"
    save_vincent_checkpoint(model, tokenizer, staging)
    original = preserve_private_checkpoint(staging, parent)["manifest_sha256"]
    inputs = tmp_path / "inputs"
    inputs.mkdir()

    def write(name, value):
        path = inputs / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return file_sha(path)

    doc = _corpus(tokenizer)
    corpus_pin = write("corpus.json", doc)
    rights_pin = write("rights.json", _rights(doc, corpus_pin))
    suite_pin = write("suite.json", [{
        "id": "independent", "domain": "math_and_logic", "prompt": "What is 9 minus 1?",
        "spec": {"verifier": "exact_math", "expression": "9-1"},
    }])
    root = tmp_path / "v11-fixture"
    plan = {"schema": "vincent-v11-reviewed-job-v2", "experiment_id": "fixture",
            "parent": {"path": str(parent), "manifest_sha256": original}, "journal_root": str(root), "device": "cpu",
            "teachers": [], "corpus": {"file": "corpus.json", "sha256": corpus_pin, "rights_file": "rights.json",
                                      "rights_sha256": rights_pin},
            "distillation": {"seed": 13, "steps": 1, "max_seq_len": 96}, "invocation_seconds": 30,
            "memory_cap_gib": 1, "checkpoint_max_bytes": 16 * 1024**2, "checkpoint_every": 1, "reserve_seconds": 1,
            "training_journal": {"max_bytes": 32 * 1024**2, "max_attempts": 4},
            "evaluation_journal": {"max_bytes": 64 * 1024, "max_attempts": 8},
            "evaluation": {"file": "suite.json", "sha256": suite_pin, "max_new_tokens": 2}}
    path = inputs / "plan.json"
    pin = write(path.name, plan)
    preflight = v11_databricks.run_job(path, pin, "preflight")
    assert preflight["method"] == "sft" and preflight["fusion"]["verified_rows"] == 4
    assert not root.exists()
    with pytest.raises(ValueError, match="training records"):
        v11_databricks.run_job(path, pin, "export")
    assert v11_databricks.run_job(path, pin, "train")["checkpoint_step"] == 1
    assert v11_databricks.run_job(path, pin, "train")["status"] == "TRAINING_REUSED"
    with pytest.raises(ValueError, match="complete evaluation"):
        v11_databricks.run_job(path, pin, "export")
    report = v11_databricks.run_job(path, pin, "evaluate")
    assert report["status"] == "EVALUATION_COMPLETE"
    assert set(report["cross_entropy"]) == {"validation", "heldout"}
    assert all(row["ce"] > 0 for row in report["cross_entropy"].values())
    export = v11_databricks.run_job(path, pin, "export")
    assert export == v11_databricks.run_job(path, pin, "export")
    assert export["status"] == "CANDIDATE_EXPORTED" and not export["promotion_allowed"]
    assert file_sha(parent / "provenance_manifest.json") == original
    pair = (str(root / "candidate-export"), export["manifest_sha256"])
    engine, info = native_runtime._load(pair, version="v11")
    assert info["device"] == "cpu" and engine.tokenizer.sha256() == tokenizer.sha256()
    with pytest.raises(ValueError, match="conflicts"):
        native_runtime._load(pair, version="v10")


def test_supervised_gather_ce_gradient_parity():
    x = torch.randn(2, 12, 40, generator=torch.Generator().manual_seed(73), requires_grad=True)
    labels = torch.full((2, 12), -100)
    labels[:, -3:] = torch.tensor([2, 3, 7])
    before = F.cross_entropy(x[:, :-1].reshape(-1, 40), labels[:, 1:].reshape(-1), ignore_index=-100)
    after = _safe_masked_ce(x, labels)
    torch.testing.assert_close(after, before)
    torch.testing.assert_close(torch.autograd.grad(after, x)[0], torch.autograd.grad(before, x)[0])


def test_method_review_requires_real_evidence_and_random_teacher_control():
    from vincent.neural_fusion.v11_release_policy import review_learning_methods

    study = {"schema": "vincent-v11-matched-learning-study-v1", "scope": "synthetic-cpu"}
    assert not review_learning_methods(study)["candidate_review_eligible"]
    arm = {"reference": "parent", "accuracy_gain": .15, "paired_adjusted_95_lower": .03,
           "retention_passed": True, "resource_budget_passed": True}
    kd = {**arm, "reference": "sft", "paired_adjusted_95_lower": .06, "teacher_rights_verified": True,
          "tokenizer_alignment_passed": True, "beats_shuffled_teacher": False}
    study.update(scope="real-model", parent_sha256="a" * 64, tokenizer_sha256="a" * 64,
                 corpus_sha256="a" * 64, heldout_sha256="a" * 64, protocol_sha256="a" * 64,
                 seeds=[1, 2, 3, 4, 5], panel_size=200, prespecified_minimum_panel_size=100,
                 prespecified_minimum_effect=.03, controls_matched=True, contamination_clean=True,
                 isolated_evaluation=True, independent_review=True, arms={"sft": arm, "logit_distillation": kd})
    assert review_learning_methods(study)["preferred_method"] == "sft"
    kd["beats_shuffled_teacher"] = True
    assert review_learning_methods(study)["preferred_method"] == "logit_distillation"
    assert not review_learning_methods(study)["promotion_allowed"]
