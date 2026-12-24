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
    """Initial frontier research agenda covering all 15 tracks (priority-ordered)."""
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
        _make_hyp(
            "H-016-CPU-INFERENCE-FPOC",
            track="cpu_inference",
            mechanism="cpu_inference_exact_bridge_cse",
            tier="tier4_cpu_inference",
            statement="Exact FP32 bridge reassociation with cross-bank common-subexpression reuse preserves synthetic logits and greedy tokens while improving CPU inference throughput at a bounded compile break-even.",
            params={"sequence_length": 24, "repeats": 3, "speedup_target": 1.25, "break_even_tokens": 256},
            optimizer="none",
            seeds=[160024],
            steps=1,
            priority=0.69,
            weakness_id="W4-CPU-TRAINING-THROUGHPUT-RAM",
            expected_gain_pp=0.0,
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

    if hyp.get("tier") in ("tier4_617m_cpu", "tier4_cpu_inference"):
        return added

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


def replenish_frontier_queue(memory: Dict[str, Any], registry: Dict[str, Any]) -> List[str]:
    """Never stop permanently when a campaign drains: synthesize novel unexplored frontier candidates."""
    if memory["queue"]:
        return []
    cycle_n = int(memory.get("cycles_completed", 0))
    # Rotate across unexplored tracks & harder tiers with fresh seeds & optimizer/param variations.
    options: List[Tuple[str, str, str, str, Dict[str, Any]]] = [
        ("cpu_inference", "cpu_inference_exact_bridge_cse", "tier4_cpu_inference", "none",
         {"sequence_length": 24, "repeats": 3, "speedup_target": 1.25, "break_even_tokens": 256}),
        ("adaptive_fusion", "null_bypass_sparse_top1_routing", "tier2_multistep_ood", "adamw", {"tau": 0.35, "base_prior": 0.15, "lr": 0.006, "params_budget": 216}),
        ("novel_arch_learning", "muon_newton_schulz_lowrank_update", "tier2_multistep_ood", "muon_lite", {"rank": 6, "lr": 0.02, "ns_steps": 4, "params_budget": 528}),
        ("meta_self_supervised", "algebraic_symmetry_ssl_consistency", "tier2_multistep_ood", "adamw", {"sym_weight": 1.0, "lr": 0.006, "params_budget": 528}),
        ("efficiency_cpu", "int8_blockwise_vs_factored_adamw_quality", "tier2_multistep_ood", "factored_adamw", {"lr": 0.008, "params_budget": 528}),
        ("algorithm_discovery", "sandboxed_ast_loss_program_search", "tier2_multistep_ood", "adamw", {"candidates": 8, "lr": 0.006, "params_budget": 528}),
        ("hierarchical_memory", "associative_kv_slot_memory_retention", "tier2_multistep_ood", "adamw", {"num_slots": 16, "lr": 0.006, "params_budget": 528}),
        ("dynamic_growth", "net2net_progressive_rank_growth", "tier2_multistep_ood", "adamw", {"rank_start": 3, "rank_end": 6, "grow_frac": 0.4, "lr": 0.006, "params_budget": 528}),
        ("self_code_correction", "execution_feedback_retry_tier3", "tier3_code_repair", "adamw", {"lr": 0.005, "retry_bonus": 1.0, "params_budget": 528}),
        ("scientific_discovery", "functional_logit_kd_nullspace_plain_sum", "tier2_multistep_ood", "adamw", {"kd_alpha": 0.65, "rank": 5, "lr": 0.006, "params_budget": 528}),
        ("nonstandard_training", "mezo_spsa_memory_free_finetune", "tier2_multistep_ood", "mezo", {"eps": 0.003, "lr": 0.003, "params_budget": 528}),
    ]
    added: List[str] = []
    for idx, (track, mech, tier, opt, params) in enumerate(options):
        seed_base = 300 + cycle_n * 17 + idx * 11
        seeds = [seed_base + k * 7 for k in range(5)]
        tag = hashlib.sha256(f"{track}:{mech}:{tier}:{opt}:{params}:{seeds}".encode()).hexdigest()[:6].upper()
        hid = f"AUTO-{track[:6].upper()}-{tag}"
        hyp = _make_hyp(
            hid,
            track=track,
            mechanism=mech,
            tier=tier,
            statement=f"Autonomous frontier expansion cycle {cycle_n}: {mech} on {tier} using {opt}.",
            params=params,
            optimizer=opt,
            seeds=seeds,
            steps=180,
            kind="followup",
            priority=0.75 - 0.01 * idx,
        )
        ok, _ = enqueue_if_unique(memory, registry, hyp)
        if ok:
            added.append(hid)
            if len(added) >= 3:
                break
    return added


def next_hypothesis(memory: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    while memory["queue"]:
        hid = memory["queue"][0]
        h = memory["hypotheses"].get(hid)
        if h and h.get("status") == "QUEUED":
            return h
        memory["queue"].pop(0)
    return None
