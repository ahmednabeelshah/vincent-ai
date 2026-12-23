import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from research.controller import databricks_completion_watcher as m


def config():
    return {"schema": 2, "batch": 1, "run_id": 715219516282053, "job_id": 791539388474967,
            "task_run_id": 886977148969384, "source_commit": "8c28288c764f7e7876bd663c1b03bebe057f3e01",
            "task_key": "vincent", "source_branch": "research/cpu-bridge-folding-20261223",
            "monitor_future_runs": True}


def result(batch=1):
    return json.dumps({
        "status": "RESEARCH_CONTROLLER_CPU_V1_COMPLETE",
        "execution_device": "cpu", "quality_claim_allowed": False, "promotion_allowed": False,
        "quality_gate": {"status": "RESEARCH_CONTROLLER_CPU_V1_COMPLETE", "result": {
            "batch": batch, "units_run": 2, "records_total": 4, "halted": 0,
            "blocked_chain": 0, "blocked_noise": 0, "noise_verdict": 1,
            "fold_verdict": 0, "work_remaining": 1,
        }},
    })


def base_run(life="RUNNING", outcome=None):
    return SimpleNamespace(
        run_id=715219516282053, job_id=791539388474967,
        tasks=[SimpleNamespace(
            run_id=886977148969384, task_key="vincent",
            git_source=SimpleNamespace(
                git_commit=None, git_branch="research/cpu-bridge-folding-20261223",
                git_snapshot=SimpleNamespace(used_commit="8c28288c764f7e7876bd663c1b03bebe057f3e01"),
            ),
        )],
        state=SimpleNamespace(life_cycle_state=life, result_state=outcome),
        git_source=None,
    )


class FakeJobs:
    def __init__(self, run, raw=None):
        self.run = run
        self.raw = result() if raw is None else raw
        self.get_run_calls = 0
        self.get_output_calls = 0

    def list_runs(self, *, job_id, limit, expand_tasks):
        assert job_id == 791539388474967 and limit == 100 and expand_tasks is True
        return iter([])

    def get_run(self, *, run_id):
        self.get_run_calls += 1
        assert run_id == 715219516282053
        return self.run

    def get(self, *, job_id):
        assert job_id == 791539388474967
        return SimpleNamespace(settings=SimpleNamespace(
            git_source=SimpleNamespace(git_branch="research/cpu-bridge-folding-20261223")
        ))

    def get_run_output(self, *, run_id):
        self.get_output_calls += 1
        assert run_id == 886977148969384
        return SimpleNamespace(notebook_output=SimpleNamespace(result=self.raw))


class FakeClient:
    def __init__(self, jobs):
        self.jobs = jobs


def test_running_state_never_reads_output_or_publishes(tmp_path):
    jobs = FakeJobs(base_run())
    r = m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(jobs))
    assert r["status"] == "RUNNING"
    assert jobs.get_run_calls == 1 and jobs.get_output_calls == 0
    assert not list((tmp_path/"results").glob("*.json"))


def test_completed_state_validates_and_publishes_once(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"))
    state, results = tmp_path/"state.json", tmp_path/"results"
    r = m.poll(config(), state, results, client=FakeClient(jobs))
    assert r["status"] == "PUBLISHED" and jobs.get_output_calls == 1
    path = results/"1_715219516282053.json"
    assert json.loads(path.read_text())["status"] == "RESEARCH_CONTROLLER_CPU_V1_COMPLETE"
    again = m.poll(config(), state, results, client=FakeClient(jobs))
    assert again["status"] == "IDLE" and jobs.get_output_calls == 1


def test_failed_terminal_state_never_reads_output_or_publishes(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "FAILED"))
    r = m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(jobs))
    assert r["status"] == "FAILED" and jobs.get_output_calls == 0
    assert not list((tmp_path/"results").glob("*.json"))


def test_wrong_job_or_task_fails_closed(tmp_path):
    bad = base_run("TERMINATED", "SUCCESS")
    bad.job_id = 99
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(FakeJobs(bad)))
    except ValueError:
        pass
    else:
        assert False, "identity mismatch must fail"


def test_source_commit_mismatch_fails_closed(tmp_path):
    bad = base_run("TERMINATED", "SUCCESS")
    bad.tasks[0].git_source.git_snapshot.used_commit = "0"*40
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(FakeJobs(bad)))
    except ValueError:
        pass
    else:
        assert False, "source mismatch must fail"


def test_invalid_output_is_not_published(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"), raw="{}")
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(jobs))
    except ValueError:
        pass
    else:
        assert False, "invalid result must fail"
    assert not list((tmp_path/"results").glob("*.json"))


def test_batch_mismatch_is_not_published(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"), raw=result(batch=2))
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(jobs))
    except ValueError:
        pass
    else:
        assert False, "batch mismatch must fail"


def test_missing_configuration_is_non_mutating(tmp_path):
    r = m.poll(config(), tmp_path/"state.json", tmp_path/"results", host="", client_id="", client_secret="")
    assert r["status"] == "BLOCKED_CONFIGURATION"
    assert r["required"] == ["DATABRICKS_HOST", "DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET"]
    assert not (tmp_path/"state.json").exists() and not (tmp_path/"results").exists()


def test_existing_result_is_validated_before_deduplication(tmp_path):
    results = tmp_path/"results"
    results.mkdir()
    (results/"1_715219516282053.json").write_text("{}")
    try:
        m.poll(config(), tmp_path/"state.json", results, client=FakeClient(FakeJobs(base_run())))
    except ValueError:
        pass
    else:
        assert False, "invalid pre-existing result must fail closed"

def test_probe_only_does_not_write_state_or_result(tmp_path):
    jobs = FakeJobs(base_run())
    state, results = tmp_path/"state.json", tmp_path/"results"
    r = m.poll(config(), state, results, client=FakeClient(jobs), probe_only=True)
    assert r["status"] == "RUNNING" and r["probe_only"] is True
    assert not state.exists() and not results.exists()
    assert jobs.get_run_calls == 1 and jobs.get_output_calls == 0

def test_probe_only_success_validates_output_without_publishing(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"))
    state, results = tmp_path/"state.json", tmp_path/"results"
    r = m.poll(config(), state, results, client=FakeClient(jobs), probe_only=True)
    assert r["status"] == "VALIDATED_PROBE" and r["published"] is False
    assert jobs.get_run_calls == 1 and jobs.get_output_calls == 1
    assert not state.exists() and not results.exists()

def test_published_state_contains_full_identity_and_terminal_receipt(tmp_path):
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"))
    state = tmp_path/"state.json"
    m.poll(config(), state, tmp_path/"results", client=FakeClient(jobs))
    saved = json.loads(state.read_text())
    assert saved["run_id"] == config()["run_id"]
    assert saved["job_id"] == config()["job_id"]
    assert saved["task_run_id"] == config()["task_run_id"]
    assert saved["source_commit"] == config()["source_commit"]
    assert saved["life_cycle_state"] == "TERMINATED" and saved["result_state"] == "SUCCESS"


def test_existing_valid_result_without_receipt_rechecks_live_run(tmp_path):
    results = tmp_path/"results"
    results.mkdir()
    (results/"1_715219516282053.json").write_text(result())
    jobs = FakeJobs(base_run("TERMINATED", "SUCCESS"))
    state = tmp_path/"state.json"
    out = m.poll(config(), state, results, client=FakeClient(jobs))
    saved = json.loads(state.read_text())
    assert out["status"] == "PUBLISHED" and out["deduplicated"] is True
    assert jobs.get_run_calls == 1 and jobs.get_output_calls == 1
    assert saved["source_commit"] == config()["source_commit"]
    assert saved["life_cycle_state"] == "TERMINATED" and saved["result_state"] == "SUCCESS"


def test_missing_source_commit_fails_closed(tmp_path):
    bad = base_run("TERMINATED", "SUCCESS")
    bad.tasks[0].git_source = None
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(FakeJobs(bad)))
    except ValueError:
        pass
    else:
        assert False, "missing source commit must fail closed"


def test_existing_result_does_not_publish_until_run_is_terminal_success(tmp_path):
    results = tmp_path/"results"
    results.mkdir()
    (results/"1_715219516282053.json").write_text(result())
    jobs = FakeJobs(base_run("RUNNING"))
    state = tmp_path/"state.json"
    out = m.poll(config(), state, results, client=FakeClient(jobs))
    assert out["status"] == "RUNNING"
    assert not state.exists() or json.loads(state.read_text()).get("status") != "PUBLISHED"


def future_run(run_id=715219516282054, task_run_id=886977148969385, branch="research/cpu-bridge-folding-20261223",
               task_key="vincent", life="RUNNING", outcome=None, commit="b"*40):
    return SimpleNamespace(
        run_id=run_id, job_id=791539388474967,
        tasks=[SimpleNamespace(
            run_id=task_run_id, task_key=task_key,
            git_source=SimpleNamespace(
                git_commit=None, git_branch=branch,
                git_snapshot=SimpleNamespace(used_commit=commit),
            ),
        )],
        state=SimpleNamespace(life_cycle_state=life, result_state=outcome),
        git_source=None,
    )


class FutureJobs:
    def __init__(self, runs, run, raw=None):
        self.runs = runs
        self.run = run
        self.raw = result(batch=2) if raw is None else raw
        self.get_run_calls = []
        self.get_output_calls = 0
        self.list_runs_calls = 0

    def list_runs(self, *, job_id, limit, expand_tasks):
        self.list_runs_calls += 1
        assert job_id == 791539388474967 and limit == 100 and expand_tasks is True
        return iter(self.runs)

    def get_run(self, *, run_id):
        self.get_run_calls.append(run_id)
        assert run_id == self.run.run_id
        return self.run

    def get(self, *, job_id):
        assert job_id == 791539388474967
        return SimpleNamespace(settings=SimpleNamespace(
            git_source=SimpleNamespace(git_branch="research/cpu-bridge-folding-20261223")
        ))

    def get_run_output(self, *, run_id):
        self.get_output_calls += 1
        assert run_id == 886977148969385
        return SimpleNamespace(notebook_output=SimpleNamespace(result=self.raw))


def published_state():
    cfg = config()
    return {
        "schema": 2, "batch": 1, "run_id": cfg["run_id"], "job_id": cfg["job_id"],
        "task_run_id": cfg["task_run_id"], "source_commit": cfg["source_commit"],
        "task_key": cfg["task_key"], "source_branch": cfg["source_branch"],
        "status": "PUBLISHED", "life_cycle_state": "TERMINATED", "result_state": "SUCCESS",
        "result_path": "results/1_715219516282053.json",
        "last_completed_batch": 1, "last_run_id": cfg["run_id"],
    }


def test_future_batch_is_discovered_from_same_job_and_persisted(tmp_path):
    cfg = config()
    active_path = tmp_path/"ACTIVE_RUN.json"
    active_path.write_text(json.dumps(cfg))
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    run = future_run()
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id)], run)
    out = m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=active_path)
    assert out["status"] == "RUNNING"
    updated = json.loads(active_path.read_text())
    saved = json.loads(state_path.read_text())
    assert updated["batch"] == 2 and updated["run_id"] == run.run_id
    assert updated["task_run_id"] == 886977148969385 and updated["source_commit"] == "b"*40
    assert saved["batch"] == 2 and saved["last_completed_batch"] == 1 and saved["last_run_id"] == cfg["run_id"]
    assert jobs.list_runs_calls == 1 and jobs.get_output_calls == 0


def test_future_batch_terminal_success_publishes_next_numbered_result(tmp_path):
    cfg = config()
    active_path = tmp_path/"ACTIVE_RUN.json"
    active_path.write_text(json.dumps(cfg))
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    run = future_run(life="TERMINATED", outcome="SUCCESS")
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id)], run)
    out = m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=active_path)
    assert out["status"] == "PUBLISHED"
    assert (tmp_path/"results"/"2_715219516282054.json").is_file()
    saved = json.loads(state_path.read_text())
    assert saved["last_completed_batch"] == 2 and saved["last_run_id"] == run.run_id


def test_future_monitor_is_idle_without_new_job_runs(tmp_path):
    cfg = config()
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    jobs = FutureJobs([], future_run())
    out = m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=tmp_path/"ACTIVE_RUN.json")
    assert out["status"] == "IDLE"
    assert jobs.get_run_calls == [] and jobs.get_output_calls == 0


def test_future_monitor_rejects_multiple_unseen_runs(tmp_path):
    cfg = config()
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    run = future_run()
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id),
                       SimpleNamespace(run_id=run.run_id+1, job_id=run.job_id)], run)
    try:
        m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=tmp_path/"ACTIVE_RUN.json")
    except ValueError as exc:
        assert "multiple unseen runs" in str(exc)
    else:
        assert False, "ambiguous future runs must fail closed"


def test_future_monitor_rejects_wrong_source_branch(tmp_path):
    cfg = config()
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    run = future_run(branch="main")
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id)], run)
    try:
        m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=tmp_path/"ACTIVE_RUN.json")
    except ValueError as exc:
        assert "branch/commit" in str(exc)
    else:
        assert False, "wrong source branch must fail closed"


def test_future_monitor_rejects_wrong_task_key(tmp_path):
    cfg = config()
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    run = future_run(task_key="other")
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id)], run)
    try:
        m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs), config_path=tmp_path/"ACTIVE_RUN.json")
    except ValueError as exc:
        assert "controller task" in str(exc)
    else:
        assert False, "wrong task key must fail closed"


def test_future_monitor_probe_only_does_not_update_active_run_or_state(tmp_path):
    cfg = config()
    active_path = tmp_path/"ACTIVE_RUN.json"
    active_path.write_text(json.dumps(cfg))
    before_active = active_path.read_text()
    state_path = tmp_path/"WATCHER_STATE.json"
    state_path.write_text(json.dumps(published_state()))
    before_state = state_path.read_text()
    run = future_run()
    jobs = FutureJobs([SimpleNamespace(run_id=run.run_id, job_id=run.job_id)], run)
    out = m.poll(cfg, state_path, tmp_path/"results", client=FakeClient(jobs),
                 probe_only=True, config_path=active_path)
    assert out["status"] == "RUNNING"
    assert active_path.read_text() == before_active and state_path.read_text() == before_state
    assert not list((tmp_path/"results").glob("*.json"))


def test_build_client_uses_explicit_oauth_m2m(monkeypatch):
    calls = {}
    databricks = ModuleType("databricks")
    sdk = ModuleType("databricks.sdk")
    def fake_workspace_client(**kwargs):
        calls.update(kwargs)
        return object()
    sdk.WorkspaceClient = fake_workspace_client
    databricks.sdk = sdk
    monkeypatch.setitem(sys.modules, "databricks", databricks)
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)

    client = m.build_client("https://workspace.example.com", "watcher-client-id", "do-not-log-secret")
    assert client is not None
    assert calls == {
        "host": "https://workspace.example.com",
        "client_id": "watcher-client-id",
        "client_secret": "do-not-log-secret",
        "auth_type": "oauth-m2m",
        "scopes": ["jobs:read"],
    }


def test_missing_oauth_secret_blocks_client_creation(tmp_path):
    out = m.poll(config(), tmp_path/"state.json", tmp_path/"results",
                 host="https://workspace.example.com", client_id="watcher-client-id", client_secret="")
    assert out["status"] == "BLOCKED_CONFIGURATION"
    assert "DATABRICKS_CLIENT_SECRET" in out["required"]
    assert not (tmp_path/"state.json").exists()
    assert not (tmp_path/"results").exists()


def test_watcher_workflow_uses_m2m_and_has_no_oidc_permission():
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/vincent-databricks-completion-watcher.yml").read_text()
    assert "DATABRICKS_AUTH_TYPE: oauth-m2m" in workflow
    assert "DATABRICKS_CLIENT_SECRET: ${{ secrets.DATABRICKS_CLIENT_SECRET }}" in workflow
    assert "id-token: write" not in workflow
    assert "github-oidc" not in workflow
    assert "actions: write" in workflow
    assert "github.event_name == 'schedule'" in workflow
    assert "vars.VINCENT_DATABRICKS_WATCHER_ENABLED" not in workflow
    assert "gh variable set VINCENT_DATABRICKS_WATCHER_ENABLED" not in workflow
    assert "gh variable set VINCENT_CLAUDE_TRIGGER_ENABLED" not in workflow
    assert "Verify pinned source commit is on configured Git branch" in workflow
    assert "compare/{commit}...{encoded_branch}" in workflow
    assert '"gh", "api", endpoint' in workflow


def test_watcher_workflow_logs_redacted_probe_failure_classification():
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/vincent-databricks-completion-watcher.yml").read_text()
    assert 'poll_rc=$?' in workflow
    assert 'printf \'%s\\n\' "$result"' in workflow
    assert 'Watcher poll failed; see the redacted status classification above.' in workflow


def test_token_request_error_receipt_exposes_only_safe_fields():
    sdk_style_failure = type("_TokenRequestError", (Exception,), {
        "status_code": 401,
        "error": "invalid_client",
    })("secret value must never be reported")
    receipt = m.safe_error_receipt(sdk_style_failure)
    assert receipt == {
        "status": "ERROR", "reason": "_TokenRequestError",
        "http_status": 401, "oauth_error": "invalid_client",
    }
    assert "secret value" not in json.dumps(receipt)


def test_token_request_error_receipt_rejects_untrusted_error_codes():
    failure = type("_TokenRequestError", (Exception,), {
        "status_code": 500,
        "error": "invalid_client\\nsecret-value",
    })("body contains credentials")
    receipt = m.safe_error_receipt(failure)
    assert receipt == {"status": "ERROR", "reason": "_TokenRequestError", "http_status": 500}
    assert "body contains" not in json.dumps(receipt)


def test_probe_stage_receipt_identifies_failed_read_operation(tmp_path):
    class Jobs:
        def get_run(self, *, run_id):
            raise ValueError("this message may contain an unsafe response body")

    class Client:
        jobs = Jobs()

    diag = {}
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results",
               client=Client(), probe_only=True, diagnostic=diag)
    except ValueError as exc:
        receipt = m.safe_error_receipt(exc, diag.get("stage"))
    else:
        raise AssertionError("expected a read-probe failure")
    assert receipt == {
        "status": "ERROR", "reason": "ValueError", "stage": "jobs.get_run"
    }
    assert "unsafe response body" not in json.dumps(receipt)
    assert not (tmp_path/"state.json").exists()
    assert not (tmp_path/"results").exists()


def test_branch_run_requires_matching_resolved_snapshot_commit(tmp_path):
    bad = base_run()
    bad.tasks[0].git_source.git_snapshot.used_commit = "0"*40
    try:
        m.poll(config(), tmp_path/"state.json", tmp_path/"results", client=FakeClient(FakeJobs(bad)), probe_only=True)
    except ValueError as exc:
        assert "source commit" in str(exc)
    else:
        assert False, "a mismatched resolved branch commit must fail closed"


def test_safe_error_receipt_includes_only_source_pin_booleans():
    diagnostic = {
        "git_source_present": True,
        "git_snapshot_present": True,
        "source_commit_present": True,
        "source_commit_matches": False,
        "source_branch_present": True,
        "source_branch_matches": True,
        "source_commit": "must-not-be-disclosed",
        "secret": "must-not-be-disclosed",
    }
    receipt = m.safe_error_receipt(ValueError("body not allowed"), "validate.source_commit", diagnostic)
    assert receipt == {
        "status": "ERROR", "reason": "ValueError", "stage": "validate.source_commit",
        "git_source_present": True, "git_snapshot_present": True,
        "source_commit_present": True, "source_commit_matches": False,
        "source_branch_present": True, "source_branch_matches": True,
    }
    assert "must-not-be-disclosed" not in json.dumps(receipt)


def test_run_snapshot_branch_can_be_verified_from_read_only_job_settings(tmp_path):
    bad = base_run()
    bad.tasks[0].git_source.git_branch = None
    jobs = FakeJobs(bad)
    out = m.poll(config(), tmp_path/"state.json", tmp_path/"results",
                 client=FakeClient(jobs), probe_only=True)
    assert out["status"] == "RUNNING"
    assert jobs.get_run_calls == 1


def test_consumer_claude_fire_requires_explicit_validated_watcher_request():
    root = Path(__file__).resolve().parents[2]
    workflow = (root / ".github/workflows/vincent-databricks-result-consumer.yml").read_text()
    assert "default: false" in workflow
    assert "vars.VINCENT_CLAUDE_TRIGGER_ENABLED" not in workflow
    assert workflow.count("if: ${{ inputs.fire == true }}") == 3
    assert workflow.index("Validate publication and generate the existing controller report") < workflow.index("Reserve exactly-once Claude event")
    assert workflow.index("Reserve exactly-once Claude event") < workflow.index("Persist write-ahead Claude reservation")
    assert workflow.index("Persist write-ahead Claude reservation") < workflow.index("Fire existing Claude routine once and persist its receipt")
