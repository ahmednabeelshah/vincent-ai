"""Regression tests for native scientific evaluation and orchestration."""
from __future__ import annotations

import torch
import torch.nn as nn

from vincent.frontier_autonomy.scientific_evaluation import SeedComparison, evaluate_paired_seed_acceptance, evaluate_task_accuracy, evaluate_retention_cross_entropy, run_matched_seed_comparisons, evaluate_reasoning_tasks
from vincent.frontier_autonomy.native_research_lane import LaneAdapters, run_native_research_cycle, make_existing_inferaft_research_adapter, make_telegram_report_adapter, snapshot_existing_inferaft_quota


def test_accuracy_and_retention_ce_are_distinct_metrics():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 3.0]]))
    batches = [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]
    task = evaluate_task_accuracy(model, batches)
    retention = evaluate_retention_cross_entropy(model, batches)
    assert task.accuracy == 1.0
    assert retention.cross_entropy > 0.0
    assert task.examples == 2


def test_paired_seed_gate_rejects_insufficient_and_accepts_valid_effect():
    short = evaluate_paired_seed_acceptance([])
    assert short["decision"] == "REJECT_INVALID_EVIDENCE"
    rows = [SeedComparison(i, .60, .66, 1.0, 1.001, 100, 99, 1000, 1050) for i in range(5)]
    result = evaluate_paired_seed_acceptance(rows)
    assert result["decision"] == "ACCEPT"
    bad = [SeedComparison(i, .60, .61, 1.0, 1.2, 100, 40, 1000, 2000) for i in range(5)]
    assert evaluate_paired_seed_acceptance(bad)["decision"] == "REJECT"


def _adapters():
    report = []
    hypothesis = {"track": "fusion", "seed": 7}
    return LaneAdapters(
        shared_quota_snapshot=lambda: {"healthy": True, "shared_ledger": True, "remaining_rolling_5h": 1000},
        shared_cpu_lease_snapshot=lambda: {"healthy": True, "busy": False},
        deepseek_research=lambda _: {"provider": "inferaft", "quota_ledger": "shared", "hypothesis": hypothesis},
        prepare_experiment=lambda _: {"status": "READY"},
        execute_fixture_or_authorized_cpu=lambda _: {"status": "COMPLETED", "receipt": "fixture"},
        independent_evaluate=lambda _: {"independent": True, "decision": "ACCEPT"},
        persist_candidate=lambda _: {"status": "CANDIDATE", "promotion_allowed": False},
        telegram_report=lambda value: report.append(value),
        active_campaigns=lambda: {"global_visibility_attested": True, "claude_active": False, "antigravity_native_owned": False},
    ), report


def test_lane_cadence_dedup_and_end_to_end_fixture():
    adapters, reports = _adapters()
    assert run_native_research_cycle({"last_native_research_at": 950}, adapters, now=1000)["status"] == "COOLDOWN"
    result = run_native_research_cycle({}, adapters, now=1000, offline_fixture=True)
    assert result["status"] == "COMPLETED"
    assert result["candidate"]["promotion_allowed"] is False
    again = run_native_research_cycle(result["state"], adapters, now=2000, offline_fixture=True)
    assert again["status"] == "DUPLICATE_PREVENTED"
    assert reports



def test_lane_respects_legacy_cadence_and_shared_campaign_holds():
    adapters, _ = _adapters()
    cooldown = run_native_research_cycle({"last_native_research_at": 950}, adapters, now=1000)
    assert cooldown["status"] == "COOLDOWN"
    blocked = LaneAdapters(
        shared_quota_snapshot=adapters.shared_quota_snapshot,
        shared_cpu_lease_snapshot=adapters.shared_cpu_lease_snapshot,
        deepseek_research=adapters.deepseek_research,
        prepare_experiment=adapters.prepare_experiment,
        execute_fixture_or_authorized_cpu=adapters.execute_fixture_or_authorized_cpu,
        independent_evaluate=adapters.independent_evaluate,
        persist_candidate=adapters.persist_candidate,
        telegram_report=adapters.telegram_report,
        active_campaigns=lambda: {"global_visibility_attested": True, "claude_active": True},
    )
    assert run_native_research_cycle({}, blocked, now=1000)["status"] == "HOLD_ACTIVE_EXTERNAL_CAMPAIGN"


def test_unverified_global_campaign_visibility_holds_before_quota_or_provider():
    calls = []
    adapters = LaneAdapters(
        shared_quota_snapshot=lambda: calls.append("quota") or {"healthy": True, "shared_ledger": True},
        shared_cpu_lease_snapshot=lambda: calls.append("lease") or {"healthy": True, "busy": False},
        deepseek_research=lambda _ctx: calls.append("provider") or {},
        prepare_experiment=lambda _ctx: {},
        execute_fixture_or_authorized_cpu=lambda _ctx: {},
        independent_evaluate=lambda _ctx: {},
        persist_candidate=lambda _ctx: {},
        telegram_report=lambda _receipt: None,
        active_campaigns=lambda: {"claude_active": False, "antigravity_native_owned": False},
    )
    result = run_native_research_cycle({}, adapters, now=1000, offline_fixture=False)
    assert result["status"] == "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED"
    assert result["state"]["last_status"] == "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED"
    assert calls == []


def test_paired_seed_gate_rejects_duplicate_seed_and_invalid_metrics():
    duplicate = [SeedComparison(1, .5, .6, 1.0, 1.0, 10, 10, 100, 100)] * 5
    assert evaluate_paired_seed_acceptance(duplicate)["reason"] == "DUPLICATE_SEEDS"
    invalid = [SeedComparison(i, .5, .6, 1.0, 1.0, 0, 10, 100, 100) for i in range(5)]
    assert evaluate_paired_seed_acceptance(invalid)["reason"] == "MISSING_OR_NONPOSITIVE_RESOURCE_METRIC"



def test_python_numpy_and_torch_rng_state_round_trip():
    import random
    import numpy as np
    from vincent.checkpoint_sync import capture_rng_state, restore_rng_state
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    state = capture_rng_state()
    expected = (random.random(), float(np.random.random()), float(torch.rand(()).item()))
    random.seed(99)
    np.random.seed(99)
    torch.manual_seed(99)
    restore_rng_state(state)
    actual = (random.random(), float(np.random.random()), float(torch.rand(()).item()))
    assert actual == expected



def test_matched_seed_runner_uses_identical_initialization_and_separate_rss_arms():
    batches = [(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 1]))]
    def build(seed):
        torch.manual_seed(seed)
        return nn.Linear(2, 2, bias=False)
    def train(model, seed, arm):
        with torch.no_grad():
            if arm == "control":
                model.weight.zero_()
            else:
                model.weight.copy_(torch.tensor([[4.0, 0.0], [0.0, 4.0]]))
    rows = run_matched_seed_comparisons(
        [11, 12, 13, 14, 15],
        build_model=build,
        train_arm=train,
        heldout_batches=batches,
        retention_batches=batches,
        isolated_peak_rss=lambda _model, _seed, _arm: 1024,
    )
    assert len(rows) == 5
    assert all(row.candidate_accuracy > row.baseline_accuracy for row in rows)
    assert all(row.baseline_peak_rss_bytes == row.candidate_peak_rss_bytes == 1024 for row in rows)



def test_lane_recovers_interrupted_experiment_without_new_research_call():
    base, reports = _adapters()
    calls = {"research": 0, "recover": 0}
    def research(args):
        calls["research"] += 1
        return base.deepseek_research(args)
    failing = LaneAdapters(
        shared_quota_snapshot=base.shared_quota_snapshot,
        shared_cpu_lease_snapshot=base.shared_cpu_lease_snapshot,
        deepseek_research=research,
        prepare_experiment=base.prepare_experiment,
        execute_fixture_or_authorized_cpu=lambda _: {"status": "INTERRUPTED"},
        independent_evaluate=base.independent_evaluate,
        persist_candidate=base.persist_candidate,
        telegram_report=base.telegram_report,
        active_campaigns=base.active_campaigns,
    )
    first = run_native_research_cycle({}, failing, now=1000)
    assert first["status"] == "RECOVERY_REQUIRED"
    def recover(pending):
        calls["recover"] += 1
        return {"status": "COMPLETED", "resumed": True}
    recovering = LaneAdapters(
        shared_quota_snapshot=base.shared_quota_snapshot,
        shared_cpu_lease_snapshot=base.shared_cpu_lease_snapshot,
        deepseek_research=research,
        prepare_experiment=base.prepare_experiment,
        execute_fixture_or_authorized_cpu=base.execute_fixture_or_authorized_cpu,
        independent_evaluate=base.independent_evaluate,
        persist_candidate=base.persist_candidate,
        telegram_report=base.telegram_report,
        active_campaigns=base.active_campaigns,
        recover_interrupted=recover,
    )
    resumed = run_native_research_cycle(first["state"], recovering, now=2000)
    assert resumed["status"] == "COMPLETED_RECOVERED"
    assert calls == {"research": 1, "recover": 1}
    assert resumed["candidate"]["promotion_allowed"] is False



def test_reasoning_task_accuracy_uses_exact_or_explicit_rubric_scoring():
    tasks = [
        {"id": "r1", "input": "2+2", "expected": "4"},
        {"id": "r2", "input": "capital", "expected": "Delhi"},
    ]
    exact = evaluate_reasoning_tasks(lambda prompt: {"2+2": "4", "capital": "Mumbai"}[prompt], tasks)
    assert exact.accuracy == 0.5
    rubric = evaluate_reasoning_tasks(lambda prompt: "Delhi, India" if prompt == "capital" else "4", tasks, scorer=lambda actual, expected: expected in actual)
    assert rubric.accuracy == 1.0



def test_sequence_retention_evaluation_counts_tokens_not_examples():
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 7))
    inputs = torch.randn(2, 3, 4)
    targets = torch.randint(0, 7, (2, 3))
    metrics = evaluate_retention_cross_entropy(model, [(inputs, targets)])
    assert metrics.examples == 2
    assert metrics.tokens == 6
    assert metrics.cross_entropy > 0.0



def test_existing_inferaft_adapter_uses_shared_ledger_and_no_new_client():
    from types import SimpleNamespace
    class Ledger:
        def adaptive_cycle_budget(self, *, complexity):
            assert complexity == 0.5
            return 1200
    class Client:
        provider_name = "inferaft"
        model = "deepseek-v4.1-flash"
        ledger = Ledger()
        cycle_token_budget = None
        cycle_tokens_used = 0
        def complete(self, model, messages, **kwargs):
            assert model == self.model
            assert kwargs["max_output_tokens"] == 768
            return SimpleNamespace(
                text='{"hypothesis":{"track":"fusion","mechanism":"gated residual","params":{}}}',
                prompt_tokens=100,
                completion_tokens=50,
            )
    client = Client()
    adapter = make_existing_inferaft_research_adapter(client, shared_ledger_verified=True)
    result = adapter({"shared_quota":{"healthy":True,"shared_ledger":True,"daily_cap":5_000_000,"rolling_5h_cap":2_000_000},"recent_memory":[]})
    assert result["provider"] == "inferaft"
    assert result["quota_ledger"] == "shared"
    assert result["usage"]["completion_tokens"] == 50
    assert client.cycle_token_budget == 1200



def test_existing_runner_persists_native_lane_state_without_new_scheduler():
    from vincent.frontier_autonomy.runner import run_native_lane_cycle
    class Store:
        def __init__(self):
            self.values = {}
        def read_json(self, key):
            return self.values.get(key)
        def write_json(self, key, value, message=""):
            self.values[key] = value
    store = Store()
    adapters, _ = _adapters()
    first = run_native_lane_cycle(store, adapters, now=1000, offline_fixture=True)
    assert first["status"] == "COMPLETED"
    assert "native_research_lane.json" in store.values
    second = run_native_lane_cycle(store, adapters, now=1200, offline_fixture=True)
    assert second["status"] == "COOLDOWN"



def test_runner_default_native_lane_holds_without_verified_adapters():
    from vincent.frontier_autonomy.runner import run_native_lane_cycle

    class Store:
        def __init__(self):
            self.files = {}
        def read_json(self, path):
            return self.files.get(path)
        def write_json(self, path, value, message=""):
            self.files[path] = value

    store = Store()
    result = run_native_lane_cycle(store, now=1000)
    assert result["status"] == "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED"
    assert store.files["native_research_lane.json"]["last_status"] == result["status"]


def test_runner_cycle_cli_wires_native_lane_into_existing_cycle(tmp_path, monkeypatch, capsys):
    import json
    from vincent.frontier_autonomy import runner as R

    monkeypatch.setattr(R, "run_cycle", lambda *_args, **_kwargs: {"status": "BASE_CYCLE_COMPLETE"})
    assert R.main(["cycle", "--state-dir", str(tmp_path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "BASE_CYCLE_COMPLETE"
    assert output["native_lane"]["status"] == "HOLD_CAMPAIGN_VISIBILITY_UNVERIFIED"


def test_telegram_adapter_sends_only_sanitized_receipt_fields():
    from contextlib import nullcontext
    captured = {}
    class Response:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *_):
            return False
    def opener(request, timeout):
        import json
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode())
        captured["timeout"] = timeout
        return Response()
    send = make_telegram_report_adapter("test-token", "test-chat", urlopen=opener)
    send({"status":"COMPLETED","fingerprint":"abcdef0123456789","evaluation":{"decision":"ACCEPT"},"candidate":{"status":"CANDIDATE"},"private_prompt":"must not be sent"})
    assert captured["payload"]["chat_id"] == "test-chat"
    assert "private_prompt" not in captured["payload"]["text"]
    assert "ACCEPT" in captured["payload"]["text"]
    assert captured["timeout"] == 10



def test_shared_inferaft_quota_snapshot_reuses_existing_caps():
    class Ledger:
        provider = "inferaft"
        def snapshot(self):
            return {
                "vincent_cap": 5_000_000,
                "rolling_5h_cap": 2_000_000,
                "rolling_5h_used_tokens": 500_000,
                "active_reserved_tokens": 100_000,
                "safe_remaining_tokens": 1_400_000,
                "billing_blocked": False,
                "quota_basis": "LOCAL_ACCOUNTING",
                "telemetry_present": False,
            }
    result = snapshot_existing_inferaft_quota(Ledger(), shared_ledger_verified=True)
    assert result["healthy"] is True
    assert result["remaining_rolling_5h"] == 1_400_000
    assert result["daily_cap"] == 5_000_000
    assert result["rolling_5h_cap"] == 2_000_000



def test_preparation_hold_is_remembered_and_deduplicated():
    base, _ = _adapters()
    calls = {"prepare": 0}
    def prepare(_):
        calls["prepare"] += 1
        return {"status": "HOLD", "reason": "CHECKPOINT_PERMISSION_MISSING"}
    held = LaneAdapters(
        shared_quota_snapshot=base.shared_quota_snapshot,
        shared_cpu_lease_snapshot=base.shared_cpu_lease_snapshot,
        deepseek_research=base.deepseek_research,
        prepare_experiment=prepare,
        execute_fixture_or_authorized_cpu=base.execute_fixture_or_authorized_cpu,
        independent_evaluate=base.independent_evaluate,
        persist_candidate=base.persist_candidate,
        telegram_report=base.telegram_report,
        active_campaigns=base.active_campaigns,
    )
    first = run_native_research_cycle({}, held, now=1000)
    assert first["status"] == "HOLD_PREPARATION"
    second = run_native_research_cycle(first["state"], held, now=2000)
    assert second["status"] == "DUPLICATE_PREVENTED"
    assert calls["prepare"] == 1
