"""Admitted private CPU only. Existing train rows re-used for attribution only.
No training, acceptance panel, publication, live trading or promotion.
"""
import gc
from pathlib import Path
import shutil
import tempfile
import time


def run(root, guard, report):
    from experiments.v9b_round7_pilot.admit import private, VOLUME, require
    private()
    from experiments.v9b_round7_pilot.round8_adapter import source_exact
    from experiments.v9b_round7_rate_actual.selection import select_rows
    from experiments.v9b_round7_readonly.source import acquire
    from experiments.v9b_round7_disposable.design import qualification, new_tasks
    from experiments.v9b_engine.resources import available_memory
    from experiments.v9b_engine.workload import tensors, digest
    from bridge.private_v9b_bundle import inventory, PARENT
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint, PeerBlockBank
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation)
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels, fresh_tasks
    from vincent.neural_fusion.arithmetic_continuation import curriculum
    from vincent.neural_fusion.structured_arithmetic import make_curriculum
    from .decision import fork, diagnose

    gib = 1024**3
    require(source_exact(root) and shutil.disk_usage("/tmp").free >= 3*gib, "pins or capacity")
    before = inventory(VOLUME)
    require(len(before) == 16, "original inventory")
    try:
        report.update(stage="FIREWALL", scientific_admission=False,
                      scope="existing_train_diagnostic_only", training_performed=False)
        tok = VincentNeutralTokenizer.load(VOLUME/PARENT/"tokenizer.json")
        base = VOLUME/"native_unification_inputs_v2"
        train, _ = load_verified_trading_corpus(base/"corpus")
        val, _ = load_pinned_validation(base/"validation")
        hist, ident = build_panels(train, val)
        require(ident["task_sha256"] == "99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec",
                "historical identity")
        old, _, _ = curriculum()
        structured, _ = make_curriculum()
        known = {r["messages"][0]["content"] for r in train+val} | {r["prompt"] for r in hist}
        dev = new_tasks()
        pool = qualification(old, structured, known | {r["prompt"] for r in dev})
        require(len(pool) == 90, "deny identity")
        protected = hist + fresh_tasks(seed=261219, per_family=4) + dev + pool
        report["stage"] = "SOURCE"
        with tempfile.TemporaryDirectory() as d:
            raw, source = acquire(Path(d), guard)
            report["source_mode"] = source["mode"]
            report["stage"] = "COHORT"
            first, second = select_rows(tok, train, val, protected, raw, guard, report)
        require(len(first) == len(second) == 4, "cohort")
        pairs = []
        for (_, a, t), (_, b, u) in zip(first, second, strict=True):
            require(t["family"] == u["family"] and a.split == b.split == "train", "pair identity")
            pair = fork(tok, a, b)
            if pair is not None:
                pairs.append(pair)
        report["unusable_pairs"] = 4-len(pairs)
        require(len(pairs) >= 2, "distinct content forks")
        del train, val, protected, first, second, known, pool, dev, old, structured, hist
        gc.collect()
        guard()
        report["stage"] = "PARENT"
        require(available_memory() >= 6*gib, "capacity")
        model, tokenizer, _ = restore_expanded_checkpoint(VOLUME/PARENT)
        require(tok.sha256() == tokenizer.sha256() and len(model.peer_ids) == 27
                and sum(len(p.blocks) for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)) == 56
                and len(list(model.parameters())) == 395 and sum(p.numel() for p in model.parameters()) == 73586059
                and len(list(model.buffers())) == 256, "parent topology")
        report["bank_order_digest"] = digest(list(model.peer_ids))
        start = time.monotonic()
        model.requires_grad_(True)
        frozen = tensors(model.state_dict().items())
        report["stage"] = "DECISION"
        def bounded():
            guard()
            require(available_memory() >= gib, "live capacity")
        report["attribution"] = diagnose(model, pairs, bounded)
        report["measurement_s"] = time.monotonic()-start
        require(tensors(model.state_dict().items()) == frozen, "parent drift")
        report["stage"] = "COMPLETE"
        return "UNIFIED_DECISION_PROBE_COMPLETE"
    finally:
        report["parent_unchanged"] = inventory(VOLUME) == before
        require(report["parent_unchanged"], "inventory drift")
