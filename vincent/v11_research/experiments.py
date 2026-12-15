"""Vincent AI V11 — Compute-Matched CPU-First Screening Experiment Runner.

Executes genuine, reproducible, compute-matched multi-seed experiments comparing:
1. ``v10_parent_baseline`` (immutable parent neural weights — zero training)
2. ``sft_only_control`` (identical step/batch/LR budget, ``kd_weight=0``)
3. ``shuffled_teacher_control`` (identical budget, deranged multi-teacher targets)
4. ``v11_sequence_level_kd`` (sequence-level consensus supervision + replay retention)
5. ``v11_multi_teacher_kd`` (verified top-K sparse logits + inverse-entropy + JSD consensus + replay retention)

Every run is explicitly tagged ``SYNTHETIC_CPU_SCREENING_ONLY`` — never claiming
production V10 or full-scale V11 capability improvements. Demonstrates real
convergence, retention, adaptive LR, early stopping, resumable checkpointing,
run-cache deduplication, leakage rejection, and statistical testing.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .eval_suite import (
    compare_baseline_vs_candidate,
    holm_bonferroni_adjust,
    paired_bootstrap_diff_ci,
)
from .ledger_audit import build_complete_governance_ledger
from .teacher_cache import (
    CACHED_TEACHER_SCHEMA,
    CachedTeacherRow,
    CachedTeacherShard,
    FusedDistillationRecord,
    TeacherLineage,
    build_shuffled_teacher_control,
    compute_shard_sha256,
    fuse_cached_teachers,
    screen_split_leakage,
)
from .tokenizer_alignment import NeutralByteTokenizer
from .training_optimizer import (
    CompactNeuralStudent,
    ResumableCPUScreeningTrainer,
    RunCacheRegistry,
    TrainingOptimizationConfig,
)

__all__ = [
    "build_synthetic_screening_corpus",
    "build_synthetic_cached_teacher_shards",
    "run_compute_matched_cpu_screening",
    "classify_negative_transfer",
]


def build_synthetic_screening_corpus() -> Dict[str, List[Tuple[str, str, str, str, str]]]:
    """Deterministic multi-domain synthetic screening corpus with disjoint train/val/replay/heldout splits."""
    train_rows = [
        ("tr_m1", "mathematics", "train", "Compute 12 + 19.", "ANSWER: 31"),
        ("tr_m2", "mathematics", "train", "Compute 14 + 23.", "ANSWER: 37"),
        ("tr_m3", "mathematics", "train", "Compute 18 + 27.", "ANSWER: 45"),
        ("tr_m4", "mathematics", "train", "Compute 21 + 16.", "ANSWER: 37"),
        ("tr_t1", "trading", "train", "Long 2 units 100 to 120 fee 0.", "ANSWER: 40"),
        ("tr_t2", "trading", "train", "Long 3 units 100 to 115 fee 0.", "ANSWER: 45"),
        ("tr_t3", "trading", "train", "Long 4 units 100 to 110 fee 0.", "ANSWER: 40"),
        ("tr_t4", "trading", "train", "Long 5 units 100 to 108 fee 0.", "ANSWER: 40"),
        ("tr_r1", "reasoning", "train", "Margin safe implies no liquidation. Liquidated=false.", "ANSWER: NO"),
        ("tr_r2", "reasoning", "train", "License declared without approval. Admitted?", "ANSWER: NO"),
        ("tr_c1", "coding", "train", "Return zero if list length < 2.", "ANSWER: 0.0"),
        ("tr_i1", "instruction_following", "train", "Output abstention tag strictly.", "ANSWER: ABSTAIN"),
    ]
    val_rows = [
        ("va_m1", "mathematics", "train", "Compute 15 + 22.", "ANSWER: 37"),
        ("va_t1", "trading", "train", "Long 2 units 100 to 125 fee 0.", "ANSWER: 50"),
        ("va_r1", "reasoning", "train", "Gate unapproved implies blocked. Admitted?", "ANSWER: NO"),
        ("va_c1", "coding", "train", "Return zero when variance is zero.", "ANSWER: 0.0"),
    ]
    replay_rows = [
        ("rp_1", "trading", "replay", "Verify perpetual max risk cap.", "ANSWER: 2%"),
        ("rp_2", "memory", "replay", "Active BTC leverage version v2.", "ANSWER: 3x"),
        ("rp_3", "instruction_following", "replay", "Acknowledge audit rule.", "ANSWER: VERIFIED"),
        ("rp_4", "reasoning", "replay", "Never admit unapproved dataset.", "ANSWER: NO"),
    ]
    heldout_rows = [
        ("ho_m1", "mathematics", "heldout", "Evaluate sum: sixteen plus twenty-four.", "ANSWER: 40"),
        ("ho_m2", "mathematics", "heldout", "Evaluate sum: nineteen plus twenty-six.", "ANSWER: 45"),
        ("ho_t1", "trading", "heldout", "Position PnL: qty 3 entry 100 exit 112 zero-fee.", "ANSWER: 36"),
        ("ho_t2", "trading", "heldout", "Position PnL: qty 2 entry 100 exit 118 zero-fee.", "ANSWER: 36"),
        ("ho_r1", "reasoning", "heldout", "Governance check: may an unverified card enter training?", "ANSWER: NO"),
        ("ho_c1", "coding", "heldout", "Edge-case output for empty equity drawdown series.", "ANSWER: 0.0"),
        ("ho_l1", "long_context", "heldout", "Locate final telemetry audit checksum value.", "ANSWER: 40"),
        ("ho_me1", "memory", "heldout", "Current superseded-resolved BTC leverage cap.", "ANSWER: 3x"),
    ]
    return {"train": train_rows, "val": val_rows, "replay": replay_rows, "heldout": heldout_rows}


def _tokenize_teacher_style(text: str, style: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    pieces: List[str] = []
    spans: List[Tuple[int, int]] = []
    cursor = 0
    if style == "sentencepiece":
        for idx, part in enumerate(text.split(" ")):
            raw = (" " + part) if idx > 0 else part
            if not raw:
                continue
            b = raw.encode("utf-8")
            pieces.append(("\u2581" + part) if idx > 0 else part)
            spans.append((cursor, cursor + len(b)))
            cursor += len(b)
    else:
        i = 0
        while i < len(text):
            chunk = text[i : i + 2]
            b = chunk.encode("utf-8")
            pieces.append(chunk.replace(" ", "\u0120"))
            spans.append((cursor, cursor + len(b)))
            cursor += len(b)
            i += 2
    return pieces, spans


def build_synthetic_cached_teacher_shards(
    rows: Sequence[Tuple[str, str, str, str, str]],
    *,
    supervision_mode: str = "top_k_logits",
) -> Tuple[CachedTeacherShard, CachedTeacherShard]:
    """Construct two verified synthetic heterogeneous cached teacher shards (SentencePiece + Byte-BPE)."""
    if any(row[2] == "heldout" for row in rows):
        raise ValueError("Held-out rows cannot enter a synthetic teacher cache")
    specs = [
        ("synth_teacher_spm", "synthetic/peer-spm-fixture", "a" * 40, "sentencepiece", 0.90),
        ("synth_teacher_bpe", "synthetic/peer-bpe-fixture", "b" * 40, "byte_bpe", 0.88),
    ]
    shards: List[CachedTeacherShard] = []
    for tid, repo, rev, style, conf in specs:
        vocab: Dict[str, int] = {"<unk>": 0, "<eos>": 1}
        id_to_tok: Dict[int, str] = {0: "<unk>", 1: "<eos>"}
        for _, _, _, _, resp in rows:
            pieces, _ = _tokenize_teacher_style(resp, style)
            for p in pieces:
                if p not in vocab:
                    idx = len(vocab)
                    vocab[p] = idx
                    id_to_tok[idx] = p

        alt_id = max(2, len(vocab) - 1)
        cached_rows: List[CachedTeacherRow] = []
        for sid, dom, split, prompt, resp in rows:
            if supervision_mode == "top_k_logits":
                pieces, spans = _tokenize_teacher_style(resp, style)
                step_ids = []
                step_probs = []
                for p in pieces:
                    t_id = vocab[p]
                    o_id = alt_id if alt_id != t_id else (2 if len(vocab) > 2 else 0)
                    if o_id != t_id:
                        step_ids.append((t_id, o_id))
                        step_probs.append((conf, round(1.0 - conf, 6)))
                    else:
                        step_ids.append((t_id,))
                        step_probs.append((1.0,))
                cached_rows.append(
                    CachedTeacherRow(
                        sample_id=sid,
                        domain=dom,
                        split=split,
                        prompt=prompt,
                        teacher_response=resp,
                        parameter_signature=f"synth:{sid}",
                        expected_answer=resp,
                        teacher_byte_spans=tuple(spans),
                        step_token_ids=tuple(step_ids),
                        step_token_probs=tuple(step_probs),
                        verifier_passed=True,
                    )
                )
            else:
                cached_rows.append(
                    CachedTeacherRow(
                        sample_id=sid,
                        domain=dom,
                        split=split,
                        prompt=prompt,
                        teacher_response=resp,
                        parameter_signature=f"synth:{sid}",
                        expected_answer=resp,
                        verifier_passed=True,
                    )
                )

        lineage = TeacherLineage(
            teacher_id=tid,
            source_repo=repo,
            source_revision=rev,
            declared_license="mit",
            verified_license_receipt_sha256="c" * 64,
            admitted=True,
            lineage_origin="synthetic_cpu_screening_fixture_not_external_dataset",
            supervision_mode=supervision_mode,
            vocab_size=len(vocab),
            tokenizer_sha256="d" * 64,
            whitespace_style=style,
            base_weight=1.0,
            id_to_token=id_to_tok,
        )
        sha = compute_shard_sha256(lineage, cached_rows)
        shards.append(
            CachedTeacherShard(
                schema=CACHED_TEACHER_SCHEMA,
                lineage=lineage,
                rows=tuple(cached_rows),
                shard_sha256=sha,
            )
        )
    return shards[0], shards[1]


def _encode_eval_records(
    tok: NeutralByteTokenizer, rows: Sequence[Tuple[str, str, str, str, str]]
) -> List[FusedDistillationRecord]:
    out: List[FusedDistillationRecord] = []
    for sid, dom, split, prompt, resp in rows:
        enc = tok.encode_chat(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}],
            max_length=128,
        )
        if enc is None:
            continue
        out.append(
            FusedDistillationRecord(
                sample_id=sid,
                domain=dom,
                split=split,
                prompt=prompt,
                target_response=resp,
                expected_answer=resp,
                parameter_signature=f"synth:{sid}",
                supervision_mode="sequence_level",
                input_ids=list(enc["input_ids"]),
                labels=list(enc["labels"]),
                prompt_tokens=int(enc["prompt_tokens"]),
                supervised_tokens=int(enc["supervised_tokens"]),
                kd_positions={},
                mean_mapped_mass=0.0,
                mean_teacher_jsd=0.0,
                active_teachers=(),
                sequence_consensus_weight=1.0,
            )
        )
    return out


def classify_negative_transfer(delta_ci: Mapping[str, float], *, margin: float = 0.05) -> str:
    """CE is lower-is-better, so a positive candidate-minus-control delta is harm."""
    if delta_ci["ci_low"] > margin:
        return "NEGATIVE_TRANSFER"
    if delta_ci["ci_high"] < -margin:
        return "IMPROVEMENT"
    return "INCONCLUSIVE"


def _independent_panels(corpus):
    """Keep final probes disjoint from all text seen by the student or teachers."""
    heldout = list(corpus["heldout"])
    for idx, (left, right, qty, entry, exit_) in enumerate((
        (13, 28, 3, 105, 114), (17, 22, 2, 112, 128), (24, 29, 4, 90, 102),
        (19, 38, 5, 81, 87), (26, 36, 2, 122, 138), (43, 16, 3, 120, 133),
        (31, 24, 4, 91, 104), (18, 44, 6, 143, 147),
    )):
        heldout.extend((
            (f"fresh-m{idx}", "mathematics", "heldout",
             f"Add these integers: {left}, {right}.", f"ANSWER: {left + right}"),
            (f"fresh-t{idx}", "trading", "heldout",
             f"With size {qty}, entry {entry}, exit {exit_}, and no costs, report profit.",
             f"ANSWER: {qty * (exit_ - entry)}"),
        ))
    retention = [
        ("ret-risk", "trading", "heldout", "State the position risk limit for perpetuals.", "ANSWER: 2%"),
        ("ret-leverage", "memory", "heldout", "Recall the active BTC leverage multiplier.", "ANSWER: 3x"),
        ("ret-audit", "instruction_following", "heldout", "Give the acknowledgment required by the audit.", "ANSWER: VERIFIED"),
        ("ret-rights", "reasoning", "heldout", "Can a dataset lacking approval be admitted?", "ANSWER: NO"),
    ]
    return heldout, retention


def run_compute_matched_cpu_screening(
    *,
    seeds: Sequence[int] = (11, 29, 47, 61, 83),
    max_steps: int = 24,
    state_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare fixed-update synthetic arms using untouched capability and retention panels."""
    if (not 1 <= len(seeds) <= 10 or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds) or type(max_steps) is not int or not 2 <= max_steps <= 64):
        raise ValueError("Expected 1–10 distinct integer seeds and 2–64 updates")
    if state_dir is None:
        with tempfile.TemporaryDirectory(prefix="vincent-v11-screen-") as tmp:
            return run_compute_matched_cpu_screening(seeds=seeds, max_steps=max_steps, state_dir=Path(tmp))

    corpus = build_synthetic_screening_corpus()
    # Validation, teacher fitting and replay never receive either final panel.
    fit_rows = corpus["train"] + corpus["replay"]
    tokenizer = NeutralByteTokenizer.train([f"{p} {r}" for _, _, _, p, r in fit_rows], num_merges=48)
    heldout, retention = _independent_panels(corpus)
    audit_rows = [(sid, prompt, None) for sid, _, _, prompt, _ in fit_rows + corpus["val"]]
    leak_audit = screen_split_leakage(
        audit_rows, [(sid, prompt, None) for sid, _, _, prompt, _ in heldout + retention], ngram_n=5
    )
    record_panels = {name: _encode_eval_records(tokenizer, rows) for name, rows in (
        ("heldout", heldout), ("retention", retention), ("validation", corpus["val"]),
        ("replay", corpus["replay"]), ("train", corpus["train"]),
    )}
    source_counts = {"heldout": len(heldout), "retention": len(retention), "validation": len(corpus["val"]),
                     "replay": len(corpus["replay"]), "train": len(corpus["train"])}
    if {name: len(rows) for name, rows in record_panels.items()} != source_counts:
        raise ValueError("Tokenizer dropped a screening row")
    logits = build_synthetic_cached_teacher_shards(corpus["train"])
    sequences = build_synthetic_cached_teacher_shards(corpus["train"], supervision_mode="sequence_level")
    tr_logit, logit_audit = fuse_cached_teachers(tokenizer, logits, max_seq_len=128)
    tr_seq, _ = fuse_cached_teachers(tokenizer, sequences, max_seq_len=128)
    reference = [(r.sample_id, r.input_ids, r.labels) for r in record_panels["train"]]
    if any([(r.sample_id, r.input_ids, r.labels) for r in records] != reference
           for records in (tr_logit, tr_seq)):
        raise ValueError("Matched arms have differing examples, tokens or gold labels")
    active_kd = sum(len(r.kd_positions) for r in tr_logit)
    if not active_kd:
        raise ValueError("Fixture has zero aligned logit KD positions")

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

    dataset_sha = digest([fit_rows, corpus["val"], heldout, retention, tokenizer.sha256()])
    teacher_sha = digest([s.shard_sha256 for s in logits + sequences])
    cache = RunCacheRegistry(Path(state_dir) / "receipts")
    panel_names = ("heldout", "retention", "replay")
    per_seed = []
    cache_hits = 0
    exact_resume = None

    def measure(model):
        return {f"{name}_ce": model.evaluate_ce(record_panels[name])["mean_ce"] for name in panel_names}

    for seed in seeds:
        scratch = CompactNeuralStudent(vocab_size=tokenizer.vocab_size, d_model=14, hidden_dim=20, seed=seed)
        pre_cfg = TrainingOptimizationConfig(max_steps=8, batch_size=2, eval_every=8, base_lr=0.04,
                                             min_lr=0.01, warmup_steps=1, kd_weight=0.0,
                                             replay_kl_weight=0.0, seed=seed + 500)
        parent, receipt = ResumableCPUScreeningTrainer(scratch, pre_cfg).fit(record_panels["replay"], use_kd=False)
        if receipt["steps_applied_in_call"] != 8:
            raise RuntimeError("Synthetic parent did not finish its replay warm-up")
        parent_sha = parent.weights_sha256()
        cfg = TrainingOptimizationConfig(
            max_steps=max_steps, batch_size=3, eval_every=6, checkpoint_every=6,
            base_lr=0.035, min_lr=0.004, warmup_steps=3, kd_weight=0.65,
            replay_ce_weight=0.45, replay_kl_weight=0.50, seed=seed,
            fixed_budget=True, temper_teacher=True,
        )
        shuffled = build_shuffled_teacher_control(tr_logit, seed=seed + 77, match_support=True)
        arms = (
            ("sft_only_control", parent, tr_logit, False),
            ("scratch_sft_control", scratch, tr_logit, False),
            ("shuffled_teacher_control", parent, shuffled, True),
            ("v11_sequence_level_kd", parent, tr_seq, True),
            ("v11_multi_teacher_kd", parent, tr_logit, True),
        )
        row = {"seed": seed, "synthetic_parent": measure(parent)}
        for arm, initialization, examples, use_kd in arms:
            key = RunCacheRegistry.compute_key(
                parent_sha256=initialization.weights_sha256(), dataset_sha256=dataset_sha,
                teacher_sha256=teacher_sha, config={**cfg.__dict__, "recipe": 2}, arm_name=arm,
            )
            previous = cache.get(key)
            if previous is not None:
                row[arm] = previous["metrics"]
                if arm == "v11_multi_teacher_kd" and seed == seeds[0]:
                    exact_resume = previous["resume_parity"]
                cache_hits += 1
                continue
            checkpoint = Path(state_dir) / "checkpoints" / f"{key}.json"
            trainer = ResumableCPUScreeningTrainer(initialization, cfg)
            if checkpoint.exists():
                trainer.load_checkpoint(checkpoint)
            params = dict(val_records=record_panels["validation"], replay_records=record_panels["replay"],
                          use_kd=use_kd)
            model, run = trainer.fit(examples, **params, checkpoint_path=checkpoint)
            if run["status"] != "COMPLETED" or run["skipped_nonfinite_steps"]:
                raise RuntimeError(f"Unmatched compute in {arm} for seed {seed}: {run['status']}")
            result = {**measure(model), "updates": run["global_step"], "student_sha256": run["student_sha256"]}
            if arm == "v11_multi_teacher_kd" and seed == seeds[0]:
                parity_path = checkpoint.with_suffix(".parity.json")
                ResumableCPUScreeningTrainer(initialization, cfg).fit(
                    examples, **params, checkpoint_path=parity_path, stop_at_step=max_steps // 2
                )
                resumed = ResumableCPUScreeningTrainer(initialization, cfg)
                loaded_step = resumed.load_checkpoint(parity_path)
                _, resumed_run = resumed.fit(examples, **params)
                exact_resume = (loaded_step == max_steps // 2
                                and resumed_run["student_sha256"] == run["student_sha256"])
                if not exact_resume:
                    raise RuntimeError("Synthetic CPU checkpoint continuation diverged")
                parity_path.unlink()
            cache.put(key, {"metrics": result, "resume_parity": exact_resume})
            row[arm] = result
        if parent.weights_sha256() != parent_sha:
            raise RuntimeError("Synthetic parent weights changed")
        per_seed.append(row)

    def paired(metric, comparator):
        return paired_bootstrap_diff_ci(
            [r[comparator][metric] for r in per_seed],
            [r["v11_multi_teacher_kd"][metric] for r in per_seed],
        )

    comparisons = {
        "heldout_kd_vs_sft": paired("heldout_ce", "sft_only_control"),
        "heldout_kd_vs_shuffled": paired("heldout_ce", "shuffled_teacher_control"),
        "retention_kd_vs_parent": paired("retention_ce", "synthetic_parent"),
        "retention_kd_vs_sft": paired("retention_ce", "sft_only_control"),
    }
    margin = 0.05
    return {
        "schema": "vincent.v11.cpu_screening_experiment.v2",
        "evidence_classification": "SYNTHETIC_CPU_SCREENING_ONLY",
        "metric": "teacher-forced answer-token cross-entropy",
        "seeds": list(seeds),
        "max_steps_per_arm": max_steps,
        "dataset_sha256": dataset_sha,
        "tokenizer_sha256": tokenizer.sha256(),
        "teacher_sha256": teacher_sha,
        "record_counts": source_counts,
        "optimizer_budget": {
            "updates": max_steps, "train_sequences": max_steps * cfg.batch_size,
            "replay_sequences": max_steps * cfg.batch_size, "adaptive_selection": False,
            "matched_sampling": "same ordered sequences and token shapes per seed across every update arm",
            "additional_cost": "KD objective arithmetic and the separate synthetic parent warm-up",
        },
        "leakage_audit": leak_audit,
        "logit_fusion_audit": logit_audit,
        "summary_by_arm": {
            arm: {f"mean_{name}_ce": round(sum(r[arm][f"{name}_ce"] for r in per_seed) / len(seeds), 6)
                  for name in panel_names}
            for arm in ("synthetic_parent", *(name for name, *_ in arms))
        },
        "paired_candidate_minus_control_ce": comparisons,
        "negative_transfer_margin_ce": margin,
        "negative_transfer": classify_negative_transfer(comparisons["heldout_kd_vs_sft"], margin=margin),
        "retention_transfer": classify_negative_transfer(comparisons["retention_kd_vs_parent"], margin=margin),
        "per_seed": per_seed,
        "engineering_verifications": {
            "parent_weights_immutable_all_seeds": True,
            "exact_mid_run_resume_bit_identical": exact_resume,
            "completed_arm_cache_hits": cache_hits,
        },
        "governance_ledger_sha256": build_complete_governance_ledger()["ledger_sha256"],
    }
