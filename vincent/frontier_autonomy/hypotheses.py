"""Evidence-driven frontier hypothesis generator, weakness diagnostician, and follow-up synthesizer.

Permanently fixes the 3,438-trial stagnation root cause:
- Never loops endlessly on a saturated ceiling or vanishing alpha=0.05/(n*(n+1)).
- Covers all 14 frontier research tracks with structured compositional operators.
- Automatically synthesizes replications, ablations, guard-repair hypotheses, and novel
  cross-track A x B combinations from accumulated experimental evidence.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional, Tuple

from . import FRONTIER_TRACKS
from . import dedup
from . import literature

DEFAULT_SEEDS = [19, 41, 61, 83, 107]
CONFIRM_SEEDS = [131, 151, 173, 193, 211]


def new_memory() -> Dict[str, Any]:
    return {
        "schema": 1,
        "weaknesses": [],
        "hypotheses": {},          # id -> hypothesis dict
        "queue": [],               # ordered list of hypothesis ids pending execution
        "verdicts": {},            # id -> summarized result
        "error_corrections": [],
        "literature_cache": {},    # track -> list of paper dicts
        "escalations": [],         # history of tier escalations
        "cpu_hours_total": 0.0,
        "peak_rss_bytes": 0,
        "cycles_completed": 0,
        "last_cycle_at": 0.0,
        "last_cycle_run_id": None,
        "consecutive_meaningful_cycles": 0,
        "generated_counter": 0,
        "backlog": [],
        "explored_configs": [],
        "expansion_cursor": 0,
        "rejection_taxonomy": {"counts": {}, "total": 0, "items": []},
    }


def diagnose_weaknesses(memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Quantitatively rank current Vincent intelligence & efficiency weaknesses from evidence."""
    weaknesses: List[Dict[str, Any]] = [
        {
            "id": "W1-RETENTION-UNDER-SPARSE-ROUTING",
            "track": "adaptive_fusion",
            "severity": 0.95,
            "evidence": "Antigravity Study C: contextual_sparse_top1 hit 37.81% with 1 active block but retention fell to 88.33% (rejected).",
            "target_fix": "learned null/parent-bypass (K+1) route",
        },
        {
            "id": "W2-ZERO-EXACT-GENERATION-617M",
            "track": "reasoning_generalization",
            "severity": 0.92,
            "evidence": "Databricks lane D run 554421616622376 (399/399 paths) and v3.1 run 353650053456587 both scored 0 exact generation.",
            "target_fix": "donor-free functional KD + nullspace readout + plain sum (no dual-cone norm inflation)",
        },
        {
            "id": "W3-PARITY-CARRY-OOD-FAILURE",
            "track": "math_reasoning",
            "severity": 0.90,
            "evidence": "and_mod captured 33.9% grad norm while xor_mod parity stalled 15-30% and add_mod carry stalled 18-29%.",
            "target_fix": "symmetry SSL, Fourier phase attention bias, orthogonalized Muon momentum",
        },
        {
            "id": "W4-CPU-TRAINING-THROUGHPUT-RAM",
            "track": "efficiency_cpu",
            "severity": 0.88,
            "evidence": "Full 617M fp32 training took 21.5s/step and 4.69 GiB on Databricks CPU; fp32 AdamW needs ~561 MiB for 73.6M params.",
            "target_fix": "mmap + blockwise bridge folding + Int8AdamW / FactoredAdamW + MeZO zeroth-order",
        },
        {
            "id": "W5-LEGACY-SATURATION-CEILING",
            "track": "scientific_discovery",
            "severity": 0.85,
            "evidence": "Legacy 41K MLP hit 99.69% ceiling across 3,438 trials with alpha=4.23e-9 and 0 accepted in trials 3351-3400.",
            "target_fix": "progressive Tier 1->2->3->4 curriculum escalation with per-experiment Holm/CI power",
        },
    ]
    # Add dynamic weaknesses derived from live frontier verdicts.
    for hid, v in memory.get("verdicts", {}).items():
        if v.get("status") == "REJECTED":
            failed = [k for k, ok in (v.get("checks") or {}).items() if not ok]
            if failed:
                weaknesses.append({
                    "id": f"W-LIVE-{hid}",
                    "track": v.get("track", "scientific_discovery"),
                    "severity": 0.80,
                    "evidence": f"{hid} rejected on guards: {','.join(failed)} (delta={v.get('mean_delta_pp', 0.0):+.2f}pp)",
                    "target_fix": f"targeted guard repair for {failed[0]}",
                })
    weaknesses.sort(key=lambda w: w["severity"], reverse=True)
    memory["weaknesses"] = weaknesses[:12]
    return memory["weaknesses"]


def _make_hyp(
    hid: str,
    *,
    track: str,
    mechanism: str,
    tier: str,
    statement: str,
    params: Dict[str, Any],
    optimizer: str = "adamw",
    seeds: Optional[List[int]] = None,
    steps: int = 160,
    kind: str = "novel",
    parent_hypothesis_id: Optional[str] = None,
    ablation_target: Optional[str] = None,
    priority: float = 0.5,
    weakness_id: Optional[str] = None,
    expected_gain_pp: float = 3.0,
) -> Dict[str, Any]:
    return {
        "id": hid,
        "track": track,
        "mechanism": mechanism,
        "tier": tier,
        "topology": "vincent_617m_mmap" if tier == "tier4_617m_cpu" else "compact_native_lm",
        "optimizer": optimizer,
        "params": params,
        "seeds": list(seeds or DEFAULT_SEEDS),
        "steps": int(steps),
        "split_policy": "ood_range_v1" if tier == "tier2_multistep_ood" else "group_disjoint_v1",
        "statement": statement,
        "kind": kind,
        "parent_hypothesis_id": parent_hypothesis_id,
        "ablation_target": ablation_target,
        "priority": float(priority),
        "weakness_id": weakness_id,
        "expected_gain_pp": float(expected_gain_pp),
        "literature_priors": [p["id"] for p in literature.get_priors(track)[:2]],
        "status": "QUEUED",
        "origin": "deterministic_hypothesis_engine",
        "external_ai_used": False,
        "created_at": time.time(),
    }


def seed_frontier_hypotheses() -> List[Dict[str, Any]]:
    """Initial frontier research agenda covering all 14 tracks (priority-ordered)."""
    return [
        _make_hyp(
            "H-001-NULL-BYPASS-SPARSE",
            track="adaptive_fusion",
            mechanism="null_bypass_sparse_top1_routing",
            tier="tier1_modular",
            statement="Adding a learned (K+1) null/parent-bypass route to sparse top-1 adaptive peer weighting preserves >=95% retention while cutting active specialist blocks to <=1 at eval.",
            params={"tau": 0.5, "base_prior": 0.1, "lr": 0.008, "params_budget": 216},
            priority=0.99,
            weakness_id="W1-RETENTION-UNDER-SPARSE-ROUTING",
            expected_gain_pp=8.0,
            steps=180,
        ),
        _make_hyp(
            "H-002-KD-NULLSPACE-PLAIN",
            track="scientific_discovery",
            mechanism="functional_logit_kd_nullspace_plain_sum",
            tier="tier1_modular",
            statement="Donor-free functional answer-token logit KD combined with retention-nullspace readout and plain sum (removing harmful dual-cone norm matching) outperforms matched native-only training with zero donor cost at inference.",
            params={"kd_alpha": 0.5, "rank": 5, "lr": 0.008, "params_budget": 528},
            priority=0.97,
            weakness_id="W2-ZERO-EXACT-GENERATION-617M",
            expected_gain_pp=4.5,
            steps=180,
        ),
        _make_hyp(
            "H-003-FULL-617M-CPU-OPT",
            track="efficiency_cpu",
            mechanism="mmap_bridge_fold_int8_factored_adamw_617m",
            tier="tier4_617m_cpu",
            statement="Memory-mapped persistent 543.84M INT8 weights plus blockwise bridge folding plus Int8AdamW/FactoredAdamW achieve >=2x bank matmul speedup and >=3x optimizer RAM reduction on actual GitHub CPU runners.",
            params={"tokens": 768, "batch_size": 4, "seq_len": 192},
            seeds=[0],
            steps=3,
            priority=0.96,
            weakness_id="W4-CPU-TRAINING-THROUGHPUT-RAM",
            expected_gain_pp=0.0,
        ),
        _make_hyp(
            "H-004-MUON-ORTHO-MOMENTUM",
            track="novel_arch_learning",
            mechanism="muon_newton_schulz_lowrank_update",
            tier="tier1_modular",
            statement="Orthogonalizing 2D low-rank momentum updates via Newton-Schulz iterations accelerates parity/carry reasoning over parameter-matched AdamW at equal steps.",
            params={"rank": 6, "lr": 0.03, "ns_steps": 3, "params_budget": 528},
            optimizer="muon_lite",
            priority=0.93,
            weakness_id="W3-PARITY-CARRY-OOD-FAILURE",
            expected_gain_pp=3.5,
            steps=180,
        ),
        _make_hyp(
            "H-005-SYMMETRY-SSL-CONSISTENCY",
            track="meta_self_supervised",
            mechanism="algebraic_symmetry_ssl_consistency",
            tier="tier1_modular",
            statement="Self-supervised KL consistency across commutative operand swaps f(a,b)=f(b,a) on symmetric domains improves sample efficiency and parity generalization without extra labels.",
            params={"sym_weight": 0.5, "lr": 0.008, "params_budget": 528},
            priority=0.91,
            weakness_id="W3-PARITY-CARRY-OOD-FAILURE",
            expected_gain_pp=3.5,
            steps=180,
        ),
        _make_hyp(
            "H-006-INT8-OPTIMIZER-PARITY",
            track="efficiency_cpu",
            mechanism="int8_blockwise_vs_factored_adamw_quality",
            tier="tier1_modular",
            statement="Blockwise Int8AdamW matches FP32 AdamW reasoning accuracy within 1.5 pp while cutting optimizer state bytes by >=3.5x.",
            params={"lr": 0.008, "block_size": 32, "params_budget": 528},
            optimizer="int8_adamw",
            priority=0.89,
            weakness_id="W4-CPU-TRAINING-THROUGHPUT-RAM",
            expected_gain_pp=0.0,
            steps=160,
        ),
        _make_hyp(
            "H-007-FOURIER-PHASE-OOD",
            track="math_reasoning",
            mechanism="fourier_phase_attention_bias_ood",
            tier="tier2_multistep_ood",
            statement="Periodic relative-phase attention bias improves multi-step modular arithmetic and OOD range extrapolation (train 0..10, test 12..15) over matched RoPE baseline.",
            params={"lr": 0.008, "params_budget": 528},
            priority=0.86,
            weakness_id="W3-PARITY-CARRY-OOD-FAILURE",
            expected_gain_pp=3.0,
            steps=180,
        ),
        _make_hyp(
            "H-008-MEZO-ZEROTH-ORDER",
            track="nonstandard_training",
            mechanism="mezo_spsa_memory_free_finetune",
            tier="tier1_modular",
            statement="Zeroth-order MeZO forward-only perturbation updates achieve positive learning over frozen parent with zero backward-graph memory.",
            params={"eps": 0.005, "lr": 0.002, "params_budget": 528},
            optimizer="mezo",
            priority=0.84,
            weakness_id="W4-CPU-TRAINING-THROUGHPUT-RAM",
            expected_gain_pp=3.0,
            steps=220,
        ),
        _make_hyp(
            "H-009-ALGO-DISCOVERY-LOSS-AST",
            track="algorithm_discovery",
            mechanism="sandboxed_ast_loss_program_search",
            tier="tier1_modular",
            statement="Evolutionary search over safe AST-verified adaptive loss weighting formulas discovers an objective outperforming uniform CE on held-out dev and test.",
            params={"candidates": 6, "lr": 0.008, "params_budget": 528},
            priority=0.82,
            weakness_id="W5-LEGACY-SATURATION-CEILING",
            expected_gain_pp=3.0,
            steps=140,
        ),
        _make_hyp(
            "H-010-KV-SLOT-MEMORY",
            track="hierarchical_memory",
            mechanism="associative_kv_slot_memory_retention",
            tier="tier1_modular",
            statement="Zero-initialized differentiable key-value slot memory attached before final_norm boosts reasoning accuracy while preserving retention.",
            params={"num_slots": 8, "lr": 0.008, "params_budget": 528},
            priority=0.80,
            weakness_id="W1-RETENTION-UNDER-SPARSE-ROUTING",
            expected_gain_pp=3.0,
            steps=160,
        ),
        _make_hyp(
            "H-011-ADAPTIVE-HALT-PONDER",
            track="adaptive_computation",
            mechanism="halting_gated_recursive_depth",
            tier="tier2_multistep_ood",
            statement="PonderNet-lite halting-gated recurrence improves multi-step reasoning over fixed-depth parameter-matched control.",
            params={"lr": 0.008, "params_budget": 528},
            priority=0.78,
            weakness_id="W3-PARITY-CARRY-OOD-FAILURE",
            expected_gain_pp=3.0,
            steps=160,
        ),
        _make_hyp(
            "H-012-DYNAMIC-RANK-GROWTH",
            track="dynamic_growth",
            mechanism="net2net_progressive_rank_growth",
            tier="tier1_modular",
            statement="Function-preserving progressive rank growth (r=2->r=6 mid-training) reduces conflict and matches or beats static r=6 training.",
            params={"rank_start": 2, "rank_end": 6, "grow_frac": 0.5, "lr": 0.008, "params_budget": 528},
            priority=0.76,
            weakness_id="W5-LEGACY-SATURATION-CEILING",
            expected_gain_pp=3.0,
            steps=180,
        ),
        _make_hyp(
            "H-013-CODE-EXEC-SELF-REPAIR",
            track="self_code_correction",
            mechanism="execution_feedback_retry_tier3",
            tier="tier3_code_repair",
            statement="Execution-verified failed-check feedback conditioning outperforms single-pass decoding on Tier 3 micro-programs.",
            params={"lr": 0.008, "params_budget": 528},
            priority=0.74,
            weakness_id="W2-ZERO-EXACT-GENERATION-617M",
            expected_gain_pp=3.0,
            steps=160,
        ),
        _make_hyp(
            "H-014-REPLAY-NULLSPACE-CONTINUAL",
            track="continual_retention",
            mechanism="replay_anchor_orthogonal_readout",
            tier="tier2_multistep_ood",
            statement="Combining small retention replay anchors with orthogonal readout projection retains >=95% accuracy under multi-step shift.",
            params={"replay_weight": 1.0, "lr": 0.008, "params_budget": 528},
            priority=0.72,
            weakness_id="W1-RETENTION-UNDER-SPARSE-ROUTING",
            expected_gain_pp=3.0,
            steps=180,
        ),
        _make_hyp(
            "H-015-LOCAL-FWD-FWD",
            track="nonstandard_training",
            mechanism="local_layerwise_goodness_update",
            tier="tier1_modular",
            statement="Local layerwise contrastive goodness credit assignment demonstrates positive learning without global layer-0 backprop.",
            params={"lr": 0.01, "params_budget": 528},
            optimizer="local_ff",
            priority=0.70,
            weakness_id="W4-CPU-TRAINING-THROUGHPUT-RAM",
            expected_gain_pp=2.0,
            steps=160,
        ),
    ]


def enqueue_if_unique(
    memory: Dict[str, Any],
    registry: Dict[str, Any],
    hyp: Dict[str, Any],
) -> Tuple[bool, Dict[str, Any]]:
    """Run permanent dedup check before admitting any hypothesis to the active queue."""
    if hyp["id"] in memory["hypotheses"]:
        registry["counters"]["duplicates_prevented"] += 1
        return False, {"allowed": False, "reason": "HYPOTHESIS_ID_EXISTS", "matched_id": hyp["id"]}
    check = dedup.check_duplicate(registry, hyp)
    if not check["allowed"]:
        return False, check
    hyp["fingerprint"] = check["fingerprint"]
    memory["hypotheses"][hyp["id"]] = hyp
    memory["queue"].append(hyp["id"])
    memory["queue"].sort(key=lambda hid: memory["hypotheses"][hid].get("priority", 0.0), reverse=True)
    memory["generated_counter"] = memory.get("generated_counter", 0) + 1
    return True, check


def generate_followups(
    memory: Dict[str, Any],
    registry: Dict[str, Any],
    hyp: Dict[str, Any],
    result: Dict[str, Any],
) -> List[str]:
    """Evidence-driven follow-up synthesis: replication, ablation, guard repair, and A x B frontier combos."""
    added: List[str] = []
    status = result.get("status")
    hid = hyp["id"]
    base_params = dict(hyp.get("params") or {})

    if status == "ACCEPTED":
        if hyp.get("kind") != "novel":
            return added
        # 1. One fresh-seed replication on harder tier (escalate tier1 -> tier2).
        next_tier = "tier2_multistep_ood" if hyp["tier"] == "tier1_modular" else hyp["tier"]
        rep_id = f"{hid}-REP-OOD"
        rep = _make_hyp(
            rep_id,
            track=hyp["track"],
            mechanism=hyp["mechanism"] + "_rep",
            tier=next_tier,
            statement=f"Independent fresh-seed OOD confirmation of {hid} on {next_tier}.",
            params={**base_params, "replication_of": hid},
            optimizer=hyp["optimizer"],
            seeds=CONFIRM_SEEDS,
            steps=hyp["steps"],
            kind="replication",
            parent_hypothesis_id=hid,
            priority=0.87,
            weakness_id=hyp.get("weakness_id"),
        )
        ok, _ = enqueue_if_unique(memory, registry, rep)
        if ok:
            added.append(rep_id)
            memory.setdefault("escalations", []).append({"from": hyp["tier"], "to": next_tier, "trigger": hid, "at": time.time()})

        # 2. Cross-track novel composition with another novel accepted/promising mechanism.
        accepted_peers = [
            other_id for other_id, v in memory.get("verdicts", {}).items()
            if other_id != hid and v.get("status") in ("ACCEPTED", "INCONCLUSIVE")
            and memory["hypotheses"].get(other_id, {}).get("kind") == "novel"
            and memory["hypotheses"].get(other_id, {}).get("track") != hyp["track"]
            and memory["hypotheses"].get(other_id, {}).get("tier") != "tier4_617m_cpu"
        ]
        if accepted_peers:
            peer_id = accepted_peers[0]
            peer = memory["hypotheses"][peer_id]
            combo_id = f"COMBO-{hid[:12]}-X-{peer_id[:12]}"
            combo = _make_hyp(
                combo_id,
                track="scientific_discovery",
                mechanism=f"combo_{hyp['mechanism']}_plus_{peer['mechanism']}",
                tier="tier1_modular",
                statement=f"Novel evidence-driven composition combining {hid} ({hyp['track']}) with {peer_id} ({peer['track']}).",
                params={**base_params, "combo_peer": peer_id, "combo_optimizer": peer.get("optimizer", "adamw")},
                optimizer=peer.get("optimizer", hyp["optimizer"]),
                seeds=DEFAULT_SEEDS,
                steps=hyp["steps"],
                kind="followup",
                parent_hypothesis_id=hid,
                priority=0.85,
            )
            ok, _ = enqueue_if_unique(memory, registry, combo)
            if ok:
                added.append(combo_id)

    elif status == "INCONCLUSIVE":
        # Hardware topology benchmarks are deterministic measurements, not noisy multi-seed comparisons.
        if hyp.get("tier") == "tier4_617m_cpu" or hyp.get("kind") != "novel":
            return added
        # One higher-power confirmation on fresh seeds.
        conf_id = f"{hid}-CONF"
        conf = _make_hyp(
            conf_id,
            track=hyp["track"],
            mechanism=hyp["mechanism"] + "_highpower",
            tier=hyp["tier"],
            statement=f"Higher-power fresh-seed confirmation of inconclusive {hid} (mean delta={result.get('mean_delta_pp', 0.0):+.2f}pp).",
            params={**base_params, "lr": float(base_params.get("lr", 0.008)), "confirmation_round": 2},
            optimizer=hyp["optimizer"],
            seeds=CONFIRM_SEEDS,
            steps=min(280, int(hyp["steps"] * 1.4)),
            kind="confirmation",
            parent_hypothesis_id=hid,
            priority=0.81,
        )
        ok, _ = enqueue_if_unique(memory, registry, conf)
        if ok:
            added.append(conf_id)

    elif status == "REJECTED":
        if hyp.get("kind") != "novel":
            return added
        # Targeted repair when reasoning improved but a secondary guard (retention/exact) failed.
        checks = result.get("checks") or {}
        if result.get("mean_delta_pp", 0.0) >= 2.0 and not checks.get("retention_ge_95pct_ctrl", True):
            fix_id = f"{hid}-RETFIX"
            fix = _make_hyp(
                fix_id,
                track=hyp["track"],
                mechanism=hyp["mechanism"] + "_retention_anchored",
                tier=hyp["tier"],
                statement=f"Targeted retention-anchor repair of {hid} after gain={result.get('mean_delta_pp', 0.0):+.2f}pp failed retention guard.",
                params={**base_params, "ret_weight": 2.0, "base_prior": 0.1},
                optimizer=hyp["optimizer"],
                seeds=DEFAULT_SEEDS,
                steps=hyp["steps"],
                kind="repair",
                parent_hypothesis_id=hid,
                priority=0.83,
            )
            ok, _ = enqueue_if_unique(memory, registry, fix)
            if ok:
                added.append(fix_id)

    return added


def classify_rejection(result: Dict[str, Any]) -> str:
    """Classify why a frontier experiment failed acceptance into an actionable category."""
    status = str(result.get("status") or "")
    if status in ("FAILED", "FAILED_AFTER_REPAIR"):
        return "EXECUTION_FAILURE"
    if status != "REJECTED":
        return "NONE"
    checks = result.get("checks") or {}
    delta = float(result.get("mean_delta_pp", 0.0) or 0.0)
    ret_ratio = float(result.get("retention_ratio", 1.0) or 1.0)
    if checks.get("retention_ge_95pct_ctrl") is False or ret_ratio < 0.95:
        return "RETENTION_REGRESSION"
    if delta > 0.0 and checks.get("t_ci_lower_gt_0") is True and checks.get("gain_ge_2_5pp") is False:
        return "INSUFFICIENT_EFFECT_SIZE"
    if checks.get("exact_reg_le_1_5pp") is False:
        return "EXACT_REGRESSION"
    if delta < 0.0:
        return "NEGATIVE_DELTA"
    if checks.get("t_ci_lower_gt_0") is False:
        return "HIGH_VARIANCE_CI"
    return "INSUFFICIENT_EFFECT_SIZE"


def update_rejection_taxonomy(memory: Dict[str, Any]) -> Dict[str, Any]:
    """Maintain a persistent classified taxonomy of rejected experiments."""
    counts: Dict[str, int] = {}
    items: List[Dict[str, Any]] = []
    for hid, verdict in sorted(memory.get("verdicts", {}).items()):
        if verdict.get("status") not in ("REJECTED", "FAILED", "FAILED_AFTER_REPAIR"):
            continue
        reason = classify_rejection(verdict)
        counts[reason] = counts.get(reason, 0) + 1
        items.append({
            "id": hid,
            "track": verdict.get("track"),
            "mechanism": verdict.get("mechanism"),
            "reason": reason,
            "mean_delta_pp": round(float(verdict.get("mean_delta_pp", 0.0) or 0.0), 3),
            "retention_ratio": round(float(verdict.get("retention_ratio", 1.0) or 1.0), 4),
        })
    taxonomy = {"counts": counts, "total": len(items), "items": items[-40:]}
    memory["rejection_taxonomy"] = taxonomy
    return taxonomy


def _config_key(track: str, mechanism: str, tier: str, optimizer: str, params: Dict[str, Any]) -> str:
    """Seed-independent canonical key for a concrete experiment configuration."""
    blob = json.dumps(
        {
            "track": track,
            "mechanism": mechanism,
            "tier": tier,
            "optimizer": optimizer,
            "params": params,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _expansion_candidates(memory: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build a prioritized backlog of genuinely novel mechanism sweeps, repairs, and A x B compositions."""
    candidates: List[Dict[str, Any]] = []
    verdicts = memory.get("verdicts", {})
    hyps = memory.get("hypotheses", {})

    def add_cand(
        *,
        track: str,
        mechanism: str,
        tier: str,
        optimizer: str,
        params: Dict[str, Any],
        steps: int,
        priority: float,
        statement: str,
        kind: str = "novel",
        parent_hypothesis_id: Optional[str] = None,
        weakness_id: Optional[str] = None,
    ) -> None:
        candidates.append({
            "track": track,
            "mechanism": mechanism,
            "tier": tier,
            "optimizer": optimizer,
            "params": dict(params),
            "steps": int(steps),
            "priority": float(priority),
            "statement": statement,
            "kind": kind,
            "parent_hypothesis_id": parent_hypothesis_id,
            "weakness_id": weakness_id,
        })

    # 1. Evidence-driven repairs of promising rejected experiments (positive delta or retention regression).
    for hid, v in sorted(verdicts.items()):
        if v.get("status") != "REJECTED":
            continue
        base_h = hyps.get(hid)
        if not base_h or base_h.get("tier") == "tier4_617m_cpu":
            continue
        reason = classify_rejection(v)
        bp = dict(base_h.get("params") or {})
        delta = float(v.get("mean_delta_pp", 0.0) or 0.0)
        if reason == "INSUFFICIENT_EFFECT_SIZE" and delta > 0.0:
            add_cand(
                track=base_h["track"],
                mechanism=f"{base_h['mechanism']}_scaled_gain",
                tier=base_h["tier"],
                optimizer=base_h.get("optimizer", "adamw"),
                params={**bp, "lr": round(min(0.02, float(bp.get("lr", 0.008)) * 1.4), 5), "grad_clip": 0.75},
                steps=min(300, int(base_h.get("steps", 180)) + 80),
                priority=0.90,
                statement=(
                    f"Repair {hid} ({reason}, delta={delta:+.2f}pp with positive CI) "
                    f"by tightening grad_clip=0.75, scaling LR, and extending training budget to overcome 2.5pp gate."
                ),
                kind="repair",
                parent_hypothesis_id=hid,
                weakness_id=base_h.get("weakness_id"),
            )
        elif reason == "RETENTION_REGRESSION":
            add_cand(
                track=base_h["track"],
                mechanism=f"{base_h['mechanism']}_ret_anchor_repair",
                tier=base_h["tier"],
                optimizer=base_h.get("optimizer", "adamw"),
                params={**bp, "ret_weight": round(max(2.5, float(bp.get("ret_weight", 1.0)) * 2.0), 2), "grad_clip": 0.5},
                steps=int(base_h.get("steps", 180)),
                priority=0.88,
                statement=(
                    f"Repair {hid} ({reason}, retention={float(v.get('retention_ratio', 1.0)):.3f}) "
                    f"using stronger retention anchoring and clipped updates to satisfy retention>=0.95."
                ),
                kind="repair",
                parent_hypothesis_id=hid,
                weakness_id="W1-RETENTION-UNDER-SPARSE-ROUTING",
            )

    # 2. Structured frontier parameter & mechanism grid across priority tracks:
    #    native intelligence, CPU training acceleration, inference efficiency,
    #    adaptive fusion, retention, and memory optimization.
    grid_specs: List[Tuple[str, str, str, str, Dict[str, Any], int, float, str]] = [
        # Adaptive fusion & routing
        ("adaptive_fusion", "null_bypass_sparse_top1_low_temp", "tier2_multistep_ood", "adamw",
         {"tau": 0.25, "base_prior": 0.2, "ret_weight": 2.5, "lr": 0.005, "grad_clip": 0.5}, 200, 0.86,
         "Low-temperature tau=0.25 null-bypass routing with elevated retention anchor 2.5 reduces specialist interference on OOD shifts."),
        ("adaptive_fusion", "null_bypass_sparse_top1_high_prior", "tier1_modular", "adamw",
         {"tau": 0.8, "base_prior": 0.35, "ret_weight": 2.0, "lr": 0.006, "grad_clip": 0.75}, 180, 0.83,
         "High base-prior 0.35 soft null-bypass routing balances specialist activation and parent preservation on modular tasks."),
        # CPU training acceleration & memory optimization
        ("efficiency_cpu", "int8_adamw_block16_tight_clip", "tier2_multistep_ood", "int8_adamw",
         {"lr": 0.007, "block_size": 16, "grad_clip": 0.5, "ret_weight": 1.2}, 200, 0.85,
         "Fine-grained 16-element quantization blocks in Int8AdamW with tight grad clipping reduce quantization variance while keeping ~4x RAM savings."),
        ("efficiency_cpu", "int8_adamw_block64_fast_cpu", "tier2_multistep_ood", "int8_adamw",
         {"lr": 0.009, "block_size": 64, "grad_clip": 1.0, "ret_weight": 1.0}, 180, 0.81,
         "Coarser 64-element Int8AdamW blocks minimize metadata overhead and test OOD parity against FP32 AdamW."),
        ("efficiency_cpu", "factored_adamw_high_lr_parity", "tier1_modular", "factored_adamw",
         {"lr": 0.012, "grad_clip": 0.8, "ret_weight": 1.2}, 200, 0.84,
         "FactoredAdamW with higher LR 0.012 compensates for row-column second-moment smoothing at <0.10x optimizer RAM."),
        # Novel optimizer & reasoning generalization
        ("novel_arch_learning", "muon_ns5_orthogonal_step", "tier2_multistep_ood", "muon_lite",
         {"rank": 6, "lr": 0.025, "ns_steps": 5, "grad_clip": 0.8}, 220, 0.87,
         "Increasing Newton-Schulz orthogonalization to 5 iterations sharpens singular-value conditioning for OOD carry/parity generalization."),
        ("novel_arch_learning", "muon_compact_rank4_clipped", "tier1_modular", "muon_lite",
         {"rank": 4, "lr": 0.035, "ns_steps": 3, "grad_clip": 0.6}, 200, 0.82,
         "Lower-rank orthogonalized Muon updates (rank=4, lr=0.035) test whether spectral balance beats parameter-matched AdamW."),
        # Cross-track A x B combinations with verified winning optimizers
        ("scientific_discovery", "combo_muon_nullspace_orthogonal", "tier2_multistep_ood", "muon_lite",
         {"rank": 6, "lr": 0.02, "ns_steps": 3, "replay_weight": 1.5, "grad_clip": 0.75}, 220, 0.89,
         "Combining Muon Newton-Schulz momentum with retention-nullspace orthogonal readout improves OOD reasoning without forgetting."),
        ("scientific_discovery", "combo_int8_symmetry_ssl", "tier2_multistep_ood", "int8_adamw",
         {"lr": 0.008, "block_size": 32, "sym_weight": 0.35, "ret_weight": 1.5}, 200, 0.84,
         "Pairing blockwise Int8AdamW memory compression with commutative symmetry SSL tests joint efficiency and generalization."),
        ("scientific_discovery", "combo_factored_rank_growth", "tier2_multistep_ood", "factored_adamw",
         {"rank_start": 2, "rank_end": 6, "lr": 0.01, "ret_weight": 1.3}, 220, 0.83,
         "Progressive Net2Net rank growth trained with FactoredAdamW reduces peak optimizer state while expanding capacity mid-run."),
        ("scientific_discovery", "combo_muon_kd_nullspace_plain", "tier1_modular", "muon_lite",
         {"kd_alpha": 0.4, "rank": 5, "lr": 0.022, "ret_weight": 1.4}, 200, 0.86,
         "Donor-free functional logit KD combined with nullspace readout and Muon orthogonal updates accelerates modular transfer."),
        ("scientific_discovery", "combo_int8_replay_nullspace", "tier2_multistep_ood", "int8_adamw",
         {"lr": 0.007, "block_size": 32, "replay_weight": 2.0, "grad_clip": 0.6}, 200, 0.85,
         "Combining Int8AdamW optimizer compression with 2x replay-anchor orthogonal readout protects continual retention under shift."),
        # Memory & adaptive computation
        ("hierarchical_memory", "associative_kv_slot_16_anchored", "tier2_multistep_ood", "adamw",
         {"num_slots": 16, "lr": 0.005, "ret_weight": 2.0, "grad_clip": 0.5}, 200, 0.80,
         "Expanded 16-slot associative KV memory with 2x retention anchor stabilizes multi-step OOD retrieval."),
        ("adaptive_computation", "halting_gated_recursive_anchored", "tier2_multistep_ood", "adamw",
         {"lr": 0.005, "ret_weight": 3.0, "grad_clip": 0.5}, 200, 0.79,
         "Adaptive PonderNet-lite depth gating with strong 3x retention anchor prevents catastrophic forgetting observed in H-011."),
        # Self-supervised & dynamic growth
        ("meta_self_supervised", "algebraic_symmetry_ssl_gentle", "tier1_modular", "adamw",
         {"sym_weight": 0.2, "lr": 0.007, "ret_weight": 1.5, "grad_clip": 0.75}, 200, 0.78,
         "Gentle commutative symmetry consistency weight 0.2 avoids over-constraining asymmetric carry arithmetic."),
        ("dynamic_growth", "net2net_rank_growth_extended", "tier2_multistep_ood", "adamw",
         {"rank_start": 2, "rank_end": 8, "lr": 0.009, "ret_weight": 1.4, "grad_clip": 0.7}, 260, 0.86,
         "Extended progressive rank growth schedule (r=2 to r=8, 260 steps) builds on AUTO-DYNAMI-CA7019 (+1.61pp, ret=1.026)."),
        # Math reasoning & nonstandard optimization
        ("math_reasoning", "fourier_phase_attention_anchored", "tier2_multistep_ood", "adamw",
         {"lr": 0.005, "ret_weight": 1.8, "grad_clip": 0.5}, 220, 0.80,
         "Lower-LR Fourier relative-phase attention bias with clipped gradients stabilizes periodic extrapolation on 12..15."),
        ("algorithm_discovery", "sandboxed_ast_loss_retained", "tier1_modular", "adamw",
         {"candidates": 8, "lr": 0.006, "ret_weight": 1.6, "grad_clip": 0.75}, 180, 0.77,
         "AST-verified adaptive loss search with higher retention penalty selects smoother trade-offs between task gain and retention."),
        ("nonstandard_training", "mezo_micro_eps_stabilized", "tier1_modular", "mezo",
         {"eps": 0.001, "lr": 0.0008, "grad_clip": 0.5}, 280, 0.75,
         "Micro-perturbation eps=0.001 with damped LR=0.0008 tests whether H-008 MeZO collapse was step-size instability."),
        ("self_code_correction", "execution_feedback_retry_tier3_strict", "tier3_code_repair", "adamw",
         {"lr": 0.006, "ret_weight": 1.2, "grad_clip": 0.75}, 200, 0.83,
         "Tier 3 execution-feedback self-repair with regularized training improves second-pass synthesis under stricter gradient clipping."),
    ]
    for track, mech, tier, opt, params, steps, prio, stmt in grid_specs:
        add_cand(
            track=track,
            mechanism=mech,
            tier=tier,
            optimizer=opt,
            params=params,
            steps=steps,
            priority=prio,
            statement=stmt,
            kind="novel",
        )

    # 3. Dynamic combinatorial generator so the search space never exhausts across hundreds of cycles.
    rot_idx = int(memory.get("expansion_cursor", 0))
    lrs = [0.004, 0.006, 0.009, 0.014, 0.02]
    rws = [1.0, 1.5, 2.0, 2.5, 3.0]
    clips = [0.4, 0.6, 0.8, 1.0]
    combos = [
        ("scientific_discovery", "muon_lite", "nullspace_orthogonal", "tier2_multistep_ood"),
        ("scientific_discovery", "int8_adamw", "symmetry_ssl", "tier2_multistep_ood"),
        ("scientific_discovery", "factored_adamw", "replay_orthogonal", "tier2_multistep_ood"),
        ("efficiency_cpu", "int8_adamw", "blockwise_parity", "tier2_multistep_ood"),
        ("efficiency_cpu", "factored_adamw", "compact_parity", "tier1_modular"),
        ("dynamic_growth", "adamw", "rank_growth_sched", "tier2_multistep_ood"),
        ("adaptive_fusion", "adamw", "null_bypass_sparse_top1_sched", "tier2_multistep_ood"),
        ("continual_retention", "muon_lite", "replay_anchor_orthogonal_readout", "tier2_multistep_ood"),
    ]
    for offset in range(6):
        k = rot_idx + offset
        track, opt, mech_stem, tier = combos[k % len(combos)]
        lr_v = lrs[(k // len(combos) + offset) % len(lrs)]
        rw_v = rws[(k // 2 + offset) % len(rws)]
        clip_v = clips[(k + offset) % len(clips)]
        extra: Dict[str, Any] = {"lr": lr_v, "ret_weight": rw_v, "grad_clip": clip_v}
        if opt == "int8_adamw":
            extra["block_size"] = [16, 32, 64, 128][k % 4]
        elif opt == "muon_lite":
            extra["ns_steps"] = [3, 4, 5][k % 3]
        if "symmetry" in mech_stem:
            extra["sym_weight"] = [0.2, 0.35, 0.5, 0.75][k % 4]
        if "rank_growth" in mech_stem:
            extra["rank_start"] = [2, 3, 4][k % 3]
        if "null_bypass" in mech_stem:
            extra["tau"] = [0.25, 0.4, 0.6, 0.8][k % 4]
        steps_v = 160 + 20 * (k % 5)
        add_cand(
            track=track,
            mechanism=f"dyn_{mech_stem}_{opt}_k{k}",
            tier=tier,
            optimizer=opt,
            params=extra,
            steps=steps_v,
            priority=0.72 - 0.01 * offset,
            statement=(
                f"Dynamic sweep k={k}: {mech_stem} with {opt} on {tier} "
                f"(lr={lr_v}, ret_weight={rw_v}, grad_clip={clip_v}, steps={steps_v})."
            ),
            kind="novel",
        )

    candidates.sort(key=lambda c: c["priority"], reverse=True)
    return candidates


def replenish_frontier_queue(memory: Dict[str, Any], registry: Dict[str, Any], target_batch: int = 3) -> List[str]:
    """Maintain a prioritized hypothesis backlog and replenish with genuinely novel, unexplored experiments."""
    if memory["queue"]:
        return []
    explored: List[str] = list(memory.get("explored_configs") or [])
    explored_set = set(explored)
    cycle_n = int(memory.get("cycles_completed", 0))
    candidates = _expansion_candidates(memory)

    # Refresh persistent prioritized backlog view with unexplored specs.
    unexplored = [
        c for c in candidates
        if _config_key(c["track"], c["mechanism"], c["tier"], c["optimizer"], c["params"]) not in explored_set
    ]
    memory["backlog"] = [
        {
            "track": c["track"],
            "mechanism": c["mechanism"],
            "tier": c["tier"],
            "optimizer": c["optimizer"],
            "priority": c["priority"],
            "kind": c["kind"],
            "parent_hypothesis_id": c["parent_hypothesis_id"],
        }
        for c in unexplored[:12]
    ]

    added: List[str] = []
    for idx, c in enumerate(unexplored):
        ckey = _config_key(c["track"], c["mechanism"], c["tier"], c["optimizer"], c["params"])
        if ckey in explored_set:
            continue
        seed_base = 300 + (cycle_n % 97) * 19 + idx * 13
        seeds = [seed_base + j * 7 for j in range(5)]
        tag = hashlib.sha256(f"{ckey}:{seeds}".encode("utf-8")).hexdigest()[:6].upper()
        prefix = "REP" if c["kind"] == "repair" else "EXP"
        hid = f"{prefix}-{c['track'][:6].upper()}-{tag}"
        hyp = _make_hyp(
            hid,
            track=c["track"],
            mechanism=c["mechanism"],
            tier=c["tier"],
            statement=c["statement"],
            params=c["params"],
            optimizer=c["optimizer"],
            seeds=seeds,
            steps=c["steps"],
            kind=c["kind"],
            parent_hypothesis_id=c["parent_hypothesis_id"],
            priority=c["priority"],
            weakness_id=c["weakness_id"],
        )
        ok, _ = enqueue_if_unique(memory, registry, hyp)
        explored_set.add(ckey)
        explored.append(ckey)
        if ok:
            added.append(hid)
            if len(added) >= target_batch:
                break

    memory["explored_configs"] = explored[-500:]
    if c_cursor := (len(added) + 1):
        memory["expansion_cursor"] = int(memory.get("expansion_cursor", 0)) + c_cursor
    return added


def next_hypothesis(memory: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    while memory["queue"]:
        hid = memory["queue"][0]
        h = memory["hypotheses"].get(hid)
        if h and h.get("status") == "QUEUED":
            return h
        memory["queue"].pop(0)
    return None
