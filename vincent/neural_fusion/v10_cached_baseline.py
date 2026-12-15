"""Read-only CPU scoring of the private, receipt-bound V10 slot-1 cache."""

import hashlib
import json
from pathlib import Path

from .paired_checkpoint_eval import V7_MANIFEST, build_panels
from .v10_acceptance import correctness, majority_report, paired
from .v10_fresh_eval import score as fresh_score
from .v10_resume import MAX_JSON_BYTES, Store
from .v11_job_inputs import read_pinned_json
from .v8_progressive import score_against_v7
from .vincent_native.tokenizer import VincentNeutralTokenizer

_SOURCE = "86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562"
_CANDIDATE = "482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"
_PRIOR = {
    "v7": V7_MANIFEST,
    "v8": "d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1",
    "v9": "4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd",
    "v9b": "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661",
}
_PRIOR_REPORT = "83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa"


def cached_outputs(store, name, tasks, tokenizer):
    lengths = [len(tokenizer.encode(tokenizer.render_chat(
        [{"role": "user", "content": task["prompt"]}], add_generation_prompt=True))) for task in tasks]
    order = sorted(range(len(tasks)), key=lambda i: (lengths[i], i))
    outputs = [None] * len(tasks)
    for start in range(0, len(order), 4):
        indices = order[start:start + 4]
        batch = store.get_json(f"{name}-{start:04d}")
        if not isinstance(batch, list) or len(batch) != len(indices):
            raise ValueError(f"Missing or incomplete V10 cache batch {name}-{start:04d}")
        for i, row in zip(indices, batch):
            tokens = row["generated_ids"]
            if (not 1 <= len(tokens) <= 64
                    or any(type(t) is not int or not 0 <= t < tokenizer.vocab_size for t in tokens)
                    or tokenizer.decode(tokens, skip_special_tokens=True) != row["generated_text"]):
                raise ValueError("Cached token/text mismatch")
            outputs[i] = row
    return outputs


def score_cached_baseline(volume):
    volume = Path(volume)
    root = volume / "native_sampled_functional_fusion_v10_bounded_v2"
    training = Store(root / "training", {"source": _SOURCE, "parent": _PRIOR["v9b"],
                                        "prior": _PRIOR, "steps": 1024}, read_only=True)
    trained = training.get_json("trained")
    if (not trained or trained["checkpoint_manifest_sha256"] != _CANDIDATE
            or trained["training"]["steps"] != 1024 or trained["reload_exact"] is not True):
        raise ValueError("V10 training completion identity mismatch")
    inputs = training.get_json("input-identity")
    if inputs != {"sha256": trained["data_identity"]}:
        raise ValueError("V10 input identity mismatch")
    candidate = Path(trained["checkpoint"]["path"])
    if candidate.parent != root / "candidates" or candidate.is_symlink():
        raise ValueError("V10 candidate namespace mismatch")
    manifest = read_pinned_json(candidate / "provenance_manifest.json", _CANDIDATE, max_bytes=MAX_JSON_BYTES)
    tok_path = candidate / "tokenizer.json"
    read_pinned_json(tok_path, manifest["tokenizer_file_sha256"], max_bytes=MAX_JSON_BYTES)
    tokenizer = VincentNeutralTokenizer.load(tok_path)
    evaluation = Store(root / "evaluation", {"source": _SOURCE, "data": trained["data_identity"],
                       "candidate": _CANDIDATE, "seed": trained["heldout_seed"]}, read_only=True)
    progress = evaluation.progress()
    if progress["steps"] != 0 or progress["records"] < 267:
        raise ValueError("V10 cache predates the verified slot-1 receipt")

    final = evaluation.get_json("final-summary")
    if final is not None:
        if (final.get("status") != "A10G_V10_RESUMABLE_EVALUATION_COMPLETED"
                or final.get("checkpoint_manifest_sha256") != _CANDIDATE
                or type(final.get("quality_acceptance")) is not bool
                or final.get("promotion_allowed") is not False):
            raise ValueError("Committed V10 summary identity mismatch")
        return final

    prior = read_pinned_json(volume / "native_sampled_v7_paired_quality_v1" / "paired-report.json",
                            _PRIOR_REPORT, max_bytes=MAX_JSON_BYTES)
    # The panel contents are deterministic. The prior report validates the exact
    # task hash and identities; only prompt overlap accounting uses corpus rows.
    tasks, _ = build_panels([], [])
    outputs = cached_outputs(evaluation, "fixed", tasks, tokenizer)
    for panel in {task["panel"] for task in tasks}:
        inds = [i for i, t in enumerate(tasks) if t["panel"] == panel]
        for i in (inds[0], inds[-1]):
            if evaluation.get_json(f"fixed-parity-{i:04d}") != outputs[i]["generated_ids"]:
                raise ValueError("Cached V10 fixed panel parity mismatch")
    fixed = score_against_v7(tasks, outputs, prior)
    fixed_summary = {
        "tested": 176, "v10_correct": fixed["overall"]["v8_correct"],
        "v7_correct": fixed["overall"]["v7_correct"], "scanner_correct": fixed["families"]["scanner"]["v8_correct"],
        "scanner_tested": 20, "scanner_majority_correct": 11,
        "wins_vs_v7": fixed["overall"]["wins_vs_v7"], "regressions_vs_v7": fixed["overall"]["regressions_vs_v7"],
    }
    fresh, provenance = evaluation.get_json("fresh-panel")
    task_sha256 = hashlib.sha256(json.dumps(fresh, sort_keys=True).encode()).hexdigest()
    if (len(fresh) != 168 or len({t["id"] for t in fresh}) != 168
            or provenance.get("task_sha256") != task_sha256
            or provenance.get("seed") != trained["heldout_seed"]):
        raise ValueError("Unexpected cached fresh panel coverage")
    candidate_score = fresh_score(fresh, [r["generated_text"] for r in cached_outputs(
        evaluation, "fresh-v10", fresh, tokenizer)])
    comparisons = {}
    for version in _PRIOR:
        baseline = evaluation.get_json("baseline-score-" + version)
        if baseline is None:
            raise ValueError("Missing committed V10 baseline comparison")
        comparisons[version] = {"correct": sum(correctness(baseline).values()), **paired(candidate_score, baseline)}
    return {
        "schema": "vincent-v10-read-only-cached-capability-v1",
        "source_identity": _SOURCE, "candidate_manifest_sha256": _CANDIDATE,
        "cache_run_id": 24405354338342, "records_observed": progress["records"],
        "fixed": fixed_summary,
        "fresh": {"tested": candidate_score["tested"], "v10_correct": candidate_score["correct"],
                  "tasks_sha256": task_sha256, "external_independent": False,
                  "family_majority_correct": majority_report(fresh, candidate_score)["majority_correct"],
                  "comparisons": comparisons},
        "full_evaluation_complete": False, "quality_acceptance": None,
        "remaining": ["causal interventions and restoration", "transfer", "peer audit", "terminal acceptance report"],
        "promotion_allowed": False,
    }
