"""One bounded new public-synthetic five-seed replication and ablation.

No private weights, sealed private data, GPU, deployment, promotion or external API.
Panels/seeds differ from archived Phase 3 studies; only published synthetic
questions are evaluated. The same question is shared across model seeds and
statistical inference must therefore cluster by question.
"""
from __future__ import annotations

import json
import time

from vincent.factory import (
    ArchitectureCompiler, CurriculumEngine, TrainingConfig,
    UnifiedTrainingOrchestrator, model_state_digest, assert_public_cpu_isolation,
)
from vincent.scientist import (
    ExpandableArchitectureInventor, ImmutableAcceptancePolicy,
    ReplicationAndAblationLab, SealedVerificationAuthority,
)
from vincent.scientist.trading_output_audit import (
    audit_public_trading_contract, audit_generated_trading,
)
from vincent.factory.orchestrator import AsciiCodec

SEEDS = (261401, 261419, 261437, 261463, 261491)


def run() -> dict:
    started = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    authority = SealedVerificationAuthority(
        policy=ImmutableAcceptancePolicy(),
        curriculum=CurriculumEngine(master_seed=261401),
    )
    compiler = ArchitectureCompiler()
    template = compiler.registry.get_template("vincent-factory-synthetic-tiny")
    raw, _ = compiler.compile(template, seed=261401)
    training_engine = CurriculumEngine(master_seed=261401)
    pre = training_engine.build_split_panel(
        ["logic", "arithmetic"], split="train", per_domain=40, complexity=1
    )
    train = training_engine.build_split_panel(
        ["trading", "causal"], split="train", per_domain=36, complexity=1
    )
    replay = training_engine.build_split_panel(
        ["logic", "arithmetic"], split="train", per_domain=36, complexity=1
    )
    exp = authority.create_exploratory_panel(
        name="rep5_dec2026_dev", domains=["trading", "causal"],
        per_domain=8, seed=261505
    )
    # New held-out panel, 12 each domain + 6 OOD each = 36 distinct
    # questions, assessed on 5 independently trained model seeds: 180 pairs.
    conf = authority.mint_fresh_confirmation_panel(
        domains=["trading", "causal"], per_domain=12, base_seed=261607, independent_ood=True
    )
    calibration = authority.create_exploratory_panel(
        name="rep5_consol_exploratory", domains=["trading", "causal"],
        per_domain=8, seed=261709
    )
    ret = authority.create_retention_panel(
        domains=["logic", "arithmetic"], per_domain=8, seed=261811
    )
    authority.assert_train_tasks_uncontaminated(pre + train + replay)
    assert len(conf.tasks) == len(set(t.prompt for t in conf.tasks)) == len(conf.semantic_ids())
    assert len(conf.tasks) == len(set(t.seed for t in conf.tasks))
    assert not conf.semantic_ids().intersection(exp.semantic_ids() | calibration.semantic_ids())
    parent, pretrain = UnifiedTrainingOrchestrator().train_candidate(
        raw, pre, TrainingConfig(
            mode="full", lr=5e-3, steps=48, batch_size=12,
            replay_ratio=0.0, seed=261401,
        )
    )
    parent_digest = model_state_digest(parent)
    inventor = ExpandableArchitectureInventor(seed=261401)
    spec = inventor.invent_architecture(
        d_model=int(parent.d_model), name="five_seed_20261218",
        preferred_ops=("gated_recurrence", "stability_residual_gate", "discovered_activation"),
        discover_new_primitive=True, num_nodes=2, seed=261401,
    )
    extension = inventor.compile(spec)
    lab = ReplicationAndAblationLab(authority=authority)
    replication = lab.run_5seed_replication(
        parent_model=parent, train_tasks=train, replay_tasks=replay,
        exploratory_panel=exp, confirmation_panel=conf,
        retention_panel=ret, extension_module=extension,
        seeds=SEEDS, steps=32,
    )
    # Ablation results are *exploratory*. Never use this panel to promote
    # a candidate or to change the already frozen replication acceptance.
    ablation = lab.run_consolidation_ablation(
        parent_model=parent, train_tasks=train, replay_tasks=replay,
        confirmation_panel=calibration, retention_panel=ret,
        extension_module=extension, seeds=SEEDS[:2], steps=32,
    )
    output_audit = audit_public_trading_contract(train, max_seq_len=parent.max_seq_len)
    trading_n = sum(t.domain == "trading" for t in train)
    assert output_audit["oracle_exact"] == trading_n, "Independent arithmetic oracle disagreement"
    assert output_audit["answer_target_complete"] == trading_n, "Incomplete supervised trading answers"
    assert output_audit["answer_token_roundtrip_exact"] == trading_n, "Trading answer codec corrupt"
    generated = audit_generated_trading(
        [t for t in conf.tasks if t.domain == "trading"],
        AsciiCodec().make_predict_fn(parent),
    )
    assert parent_digest == model_state_digest(parent), "Original parent was mutated"
    assert replication["matched_tokens_exact"], "Replication compute budget mismatch"
    assert ablation["matched_tokens_exact"], "Ablation compute budget mismatch"
    assert len(conf.tasks) * len(SEEDS) >= 144, "Insufficient paired evaluations"
    assert len({t.problem_id for t in conf.tasks}) == len(conf.tasks), "Duplicate held-out questions"
    return {
        "schema": "vincent-scientist-rep5-public-v1",
        "isolation": isolation,
        "public_synthetic_only": True,
        "actual_617m_training_claimed": False,
        "auto_promoted": False,
        "acceptance_policy_digest": authority.policy.digest(),
        "seeds": list(SEEDS),
        "independent_heldout_questions": len(conf.tasks),
        "correlated_seed_question_evaluations": len(conf.tasks) * len(SEEDS),
        "pretrain_steps": pretrain.steps_completed,
        "parent_immutable": True,
        "replication": replication,
        "ablation_exploratory_not_acceptance": ablation,
        "trading_training_split_contract_audit": output_audit,
        "baseline_generated_trading_diagnostic": generated,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
