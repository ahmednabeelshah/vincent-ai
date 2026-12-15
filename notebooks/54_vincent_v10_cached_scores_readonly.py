# Databricks notebook source
"""Read-only recovery of already-generated V10 evaluation scores.

Run only in the existing authorized Vincent workspace, on verified free CPU.
No GPU, model loading, generation, training, checkpoint or journal writes.
The exact pinned V10 scorer and original prompt ordering are reused.
This is partial evaluation evidence, not a completed quality verdict.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "vincent/neural_fusion/v10_resume.py").is_file()), None)
if ROOT is None:
    raise RuntimeError("Open the pinned Git repository before running")
sys.path.insert(0, str(ROOT))

from vincent.neural_fusion.v10_resume import Store, digest, file_sha
from vincent.neural_fusion.paired_checkpoint_eval import (
    V7_MANIFEST, verified_checkpoint, build_panels,
)
from vincent.neural_fusion.v8_progressive import score_against_v7
from vincent.neural_fusion.v10_fresh_eval import score
from vincent.neural_fusion.v10_acceptance import correctness, paired, majority_report
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    load_verified_trading_corpus, load_pinned_validation,
)

SOURCE = "86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562"
CANDIDATE = "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"
VOLUME = Path("/Volumes/workspace/default/vincent_checkpoints")
RECOVERY = VOLUME / "native_sampled_functional_fusion_v10_bounded_v2"
DEST = RECOVERY / "candidates/b1429e3187ba463e8fe1f7275258ea93"
PRIOR = {
    "v7": V7_MANIFEST,
    "v8": "d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1",
    "v9": "4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd",
    "v9b": "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661",
}
SOURCE_PATHS = ["notebooks/51_vincent_v10_resumable.py"] + [
    "vincent/neural_fusion/" + p for p in (
        "v10_resume.py", "v10_joint.py", "v10_fusion.py", "v10_curriculum.py",
        "v10_fresh_eval.py", "v10_acceptance.py", "paired_checkpoint_eval.py",
        "v9_retention.py", "v8_progressive.py", "all_peer_expansion.py",
        "expanded_fusion.py", "vincent_native/functional_verification.py",
        "vincent_native/pilot_acceptance.py", "vincent_native/training_and_datasets.py",
    )
]


class ReadOnlyStore(Store):
    """Use pinned checksum/identity verification; never create a directory."""
    def __init__(self, root, identity):
        self.root = Path(root)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("Missing or invalid recovery directory")
        self.identity = digest(identity)

    def _write(self, *args, **kwargs):
        raise RuntimeError("Read-only recovery")

    def required(self, name):
        result = self.get_json(name)
        if result is None:
            raise ValueError("Missing completed record: " + name)
        return result


def cached_outputs(store, stage, tasks, tok):
    prompts = [t["prompt"] for t in tasks]
    lengths = [len(tok.encode(tok.render_chat(
        [{"role": "user", "content": p}], add_generation_prompt=True
    ))) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: (lengths[i], i))
    result = [None] * len(order)
    for start in range(0, len(order), 4):
        indexes = order[start:start + 4]
        batch = store.required(f"{stage}-{start:04d}")
        if not isinstance(batch, list) or len(batch) != len(indexes):
            raise ValueError("Cached batch shape mismatch")
        for idx, out in zip(indexes, batch):
            ids = out["generated_ids"]
            if (not isinstance(ids, list) or len(ids) > 64
                    or any(type(v) is not int or v < 0 for v in ids)
                    or tok.decode(ids, skip_special_tokens=True) != out["generated_text"]):
                raise ValueError("Cached generation integrity mismatch")
            result[idx] = out
    return result


def summary(result):
    return {k: v for k, v in result.items() if k != "details"}


def recover():
    if digest({p: file_sha(ROOT / p) for p in SOURCE_PATHS}) != SOURCE:
        raise ValueError("Immutable V10 source mismatch")
    training = ReadOnlyStore(RECOVERY / "training", {
        "source": SOURCE, "parent": PRIOR["v9b"], "prior": PRIOR, "steps": 1024
    })
    trained = training.required("trained")
    if (trained["checkpoint_manifest_sha256"] != CANDIDATE
            or trained["checkpoint"]["path"] != str(DEST)
            or trained["checkpoint"]["bytes"] != 839101659
            or trained["training"]["steps"] != 1024
            or trained["training"]["complete"] is not True
            or trained["reload_exact"] is not True
            or training.required("input-identity") != {"sha256": trained["data_identity"]}):
        raise ValueError("Training receipt mismatch")
    verified_checkpoint(DEST, CANDIDATE)
    tok = VincentNeutralTokenizer.load(DEST / "tokenizer.json")
    evaluation = ReadOnlyStore(RECOVERY / "evaluation", {
        "source": SOURCE, "data": trained["data_identity"],
        "candidate": CANDIDATE, "seed": trained["heldout_seed"],
    })
    progress = evaluation.progress()
    if progress["records"] < 267 or progress["steps"] != 0:
        raise ValueError("Evaluation progress mismatch")
    inputs = VOLUME / "native_unification_inputs_v2"
    train, _ = load_verified_trading_corpus(inputs / "corpus")
    val, _ = load_pinned_validation(inputs / "validation")
    tasks, _ = build_panels(train, val)
    prior_path = VOLUME / "native_sampled_v7_paired_quality_v1/paired-report.json"
    if file_sha(prior_path) != "83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa":
        raise ValueError("Prior score evidence mismatch")
    prior = json.loads(prior_path.read_text())
    outputs = cached_outputs(evaluation, "fixed", tasks, tok)
    panel = score_against_v7(tasks, outputs, prior)
    for name in sorted({t["panel"] for t in tasks}):
        indices = [i for i, t in enumerate(tasks) if t["panel"] == name]
        for i in {indices[0], indices[-1]}:
            if evaluation.required(f"fixed-parity-{i:04d}") != outputs[i]["generated_ids"]:
                raise ValueError("Fixed panel parity mismatch")
    fresh, provenance = evaluation.required("fresh-panel")
    fresh_hash = hashlib.sha256(json.dumps(fresh, sort_keys=True).encode()).hexdigest()
    if (len(fresh) != 168 or provenance["task_sha256"] != fresh_hash
            or provenance["seed"] != trained["heldout_seed"]
            or provenance["exact_prompt_overlap"] != 0 or provenance["ngram_overlap"] != 0):
        raise ValueError("Fresh panel identity mismatch")
    def fresh_result(stage):
        return score(fresh, [o["generated_text"] for o in cached_outputs(evaluation, stage, fresh, tok)])
    candidate = fresh_result("fresh-v10")
    baselines = {}
    for version in PRIOR:
        base = fresh_result("fresh-" + version)
        saved = evaluation.required("baseline-score-" + version)
        if correctness(base) != correctness(saved) or summary(base) != summary(saved):
            raise ValueError("Baseline score mismatch: " + version)
        baselines[version] = base
    return {
        "status": "V10_CACHED_SCORES_RECOVERED_PARTIAL_ONLY",
        "source_identity": SOURCE, "candidate_manifest": CANDIDATE,
        "progress": progress, "training_steps": 1024, "new_optimizer_steps": 0,
        "fixed_panel": summary(panel),
        "fresh_candidate": summary(candidate),
        "fresh_baselines": {v: summary(b) for v, b in baselines.items()},
        "fresh_comparisons": {v: paired(candidate, b) for v, b in baselines.items()},
        "fresh_majority": majority_report(fresh, candidate),
        "validation_before": trained["pre_ce"],
        "validation_after": evaluation.required("validation-after"),
        "full_evaluation_complete": False, "quality_acceptance": False,
        "promotion_allowed": False,
        "pending": ["complete original ablations and restoration checks",
                    "transfer", "peer audit", "router entropy", "original final report"],
    }


if __name__ == "__main__":
    print(json.dumps(recover(), sort_keys=True, allow_nan=False))
