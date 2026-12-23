import json
from types import SimpleNamespace
from research.controller import databricks_completion_watcher as m


def config():
    return {"batch": 1, "run_id": 715219516282053, "job_id": 791539388474967,
            "task_run_id": 886977148969384, "source_commit": "8c28288c764f7e7876bd663c1b03bebe057f3e01"}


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
        tasks=[SimpleNamespace(run_id=886977148969384)],
        state=SimpleNamespace(life_cycle_state=life, result_state=outcome),
        git_source=SimpleNamespace(git_commit="8c28288c764f7e7876bd663c1b03bebe057f3e01"),
    )


class FakeJobs:
    def __init__(self, run, raw=None):
        self.run = run
        self.raw = result() if raw is None else raw
        self.get_run_calls = 0
        self.get_output_calls = 0

    def get_run(self, *, run_id):
        self.get_run_calls += 1
        assert run_id == 715219516282053
        return self.run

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
    assert again["deduplicated"] and jobs.get_output_calls == 1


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
    bad.git_source.git_commit = "0"*40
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
    r = m.poll(config(), tmp_path/"state.json", tmp_path/"results", host="", client_id="")
    assert r["status"] == "BLOCKED_CONFIGURATION"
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
    bad.git_source = None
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
