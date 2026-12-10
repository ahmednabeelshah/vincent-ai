"""Dual-GPU Termux controller: planning, Asia/Kolkata scheduling, duplicate safety, retries, recovery, cancellation.
Everything runs against an in-memory fake of the Databricks Jobs API or a fake CLI executable: nothing is sent."""
import datetime as dt
import importlib.util
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "termux"))
spec = importlib.util.spec_from_file_location("gpu_controller", ROOT / "scripts" / "termux" / "gpu_controller.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

IST = G.IST
COMMIT = "a" * 40
NODE_TYPES = {"node_types": [
    {"node_type_id": "g5.2xlarge", "description": "1 x NVIDIA A10G GPU, 32 GB memory", "num_gpus": 1, "memory_mb": 32768},
    {"node_type_id": "g5.12xlarge", "description": "4 x NVIDIA A10G", "num_gpus": 4, "memory_mb": 196608},
    {"node_type_id": "rtxbig", "description": "1x NVIDIA RTX PRO 6000 Blackwell Server Edition", "num_gpus": 1,
     "memory_mb": 262144},
    {"node_type_id": "m5.xlarge", "description": "General purpose", "num_gpus": 0}]}
VERSIONS = {"versions": [{"key": "16.4.x-gpu-ml-scala2.12"}, {"key": "17.3.x-gpu-ml-scala2.13"},
                         {"key": "17.3.x-cpu-ml-scala2.13"}, {"key": "17.3.x-photon-gpu-ml-scala2.13"}]}
CONF = {"VINCENT_REPO_ROOT": "/Workspace/Users/x/vincent-ai", "VINCENT_CKPT_DEST": "/Volumes/c/s/v/vincent/gpu"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(G, "CONF", tmp_path / "gpu.env")
    monkeypatch.setenv("VINCENT_DATABRICKS_PROFILE", "vincent")
    yield


def found():
    return G.discover(NODE_TYPES, VERSIONS)


def plan(**kw):
    args = dict(platform="auto", mode="conservative", stage="readiness", at=None, allow_a10g_fallback=False,
                commit=COMMIT, confirm=G.GPU_PHRASE, now=dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST))
    args.update(kw)
    return G.build_plan(dict(CONF), args.pop("found", found()), **args)


class FakeJobs:
    """In-memory Jobs API with the CLI's call shapes; can drop the connection after a create lands."""

    def __init__(self, drop_create=False):
        self.jobs, self.runs, self.calls, self.drop_create = {}, {}, [], drop_create
        self.tokens = {}

    def __call__(self, *args, json_out=True, retries=0):
        self.calls.append(args)
        a = list(args)
        if a[:2] == ["jobs", "list"]:
            return [{"job_id": j, "settings": s} for j, s in self.jobs.items() if s["name"] == a[3]]
        if a[:2] == ["jobs", "create"]:
            body = json.loads(Path(a[3][1:]).read_text())
            jid = 100 + len(self.jobs)
            self.jobs[jid] = body
            if self.drop_create:
                self.drop_create = False
                raise G.ControllerError("databricks jobs create failed: connection reset by peer")
            return {"job_id": jid}
        if a[:2] == ["jobs", "reset"]:
            body = json.loads(Path(a[3][1:]).read_text())
            self.jobs[body["job_id"]] = body["new_settings"]
            return None
        if a[:2] == ["jobs", "get"]:
            return {"job_id": int(a[2]), "settings": json.loads(json.dumps(self.jobs[int(a[2])]))}
        if a[:2] == ["jobs", "run-now"]:
            body = json.loads(Path(a[3][1:]).read_text())
            tok = body.get("idempotency_token")
            if tok in self.tokens:
                return {"run_id": self.tokens[tok]}
            rid = 5000 + len(self.runs)
            self.runs[rid] = {"job_id": body["job_id"], "trigger": "ONE_TIME",
                              "state": {"life_cycle_state": "RUNNING"}, "start_time": rid}
            self.tokens[tok] = rid
            return {"run_id": rid}
        if a[:2] == ["jobs", "list-runs"]:
            jid = int(a[a.index("--job-id") + 1])
            out = [dict(r, run_id=k) for k, r in self.runs.items() if r["job_id"] == jid]
            if "--active-only" in a:
                out = [r for r in out if r["state"]["life_cycle_state"] in G.ACTIVE]
            return {"runs": out}
        if a[:2] == ["jobs", "cancel-run"]:
            self.runs[int(a[2])]["state"] = {"life_cycle_state": "TERMINATED", "result_state": "CANCELED"}
            return None
        if a[:2] == ["jobs", "get-run"]:
            r = self.runs[int(a[2])]
            return {"run_id": int(a[2]), "state": r["state"], "run_page_url": "https://x/run",
                    "tasks": [{"task_key": "readiness", "run_id": int(a[2]) * 10, "state": r["state"]}]}
        if a[:2] == ["jobs", "get-run-output"]:
            rep = {"verdict": "READY", "first_unpassed_gate": None, "ready_profiles": ["rtx6000_conservative"],
                   "gates": {"1": {"name": "hardware", "status": "PASS"}}}
            return {"notebook_output": {"result": json.dumps(rep)}}
        raise AssertionError(f"unexpected call {args}")


# ------------------------------------------------------------------------------------------------- discovery, plan
def test_discover_matches_single_gpu_descriptions_and_newest_gpu_ml_runtime():
    f = found()
    assert [n["node_type_id"] for n in f["node_types"]["a10g"]] == ["g5.2xlarge"]       # 4-GPU node excluded
    assert [n["node_type_id"] for n in f["node_types"]["rtx_pro_6000_blackwell"]] == ["rtxbig"]
    assert f["spark_version"] == "17.3.x-gpu-ml-scala2.13"                               # not cpu, not photon


def test_plan_auto_prefers_rtx_and_pins_commit_notebook_and_authorization():
    p = plan()
    assert (p["platform"], p["node_type"], p["fallback"]) == ("rtx_pro_6000_blackwell", "rtxbig", False)
    s = p["settings"]
    assert s["max_concurrent_runs"] == 1 and "schedule" not in s
    nc = s["job_clusters"][0]["new_cluster"]
    assert nc["num_workers"] == 0 and nc["spark_conf"]["spark.databricks.cluster.profile"] == "singleNode"
    bp = s["tasks"][0]["notebook_task"]["base_parameters"]
    assert bp["REPO_COMMIT"] == COMMIT and bp["REQUEST"] == "rtx6000" and bp["RUN"] == "yes"
    assert bp["EXPECT_NOTEBOOK_SHA256"] == G._sha(ROOT / G.READINESS_NB)
    start = dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST).timestamp()
    assert int(bp["AUTH_EXPIRES_UNIX"]) == int(start + G.AUTH_WINDOW_HOURS * 3600)
    assert s["tasks"][0]["notebook_task"]["notebook_path"].endswith("/notebooks/12_gpu_readiness")
    assert [t["task_key"] for t in s["tasks"]] == ["readiness"]


def test_plan_only_carries_no_authorization():
    bp = plan(confirm=None)["settings"]["tasks"][0]["notebook_task"]["base_parameters"]
    assert bp["RUN"] == "no" and bp["CONFIRM_GPU"] == ""
    with pytest.raises(G.ControllerError, match="phrase"):
        plan(confirm="yes")


def test_rtx_request_falls_back_to_a10g_only_when_authorized():
    no_rtx = G.discover({"node_types": NODE_TYPES["node_types"][:2]}, VERSIONS)
    with pytest.raises(G.ControllerError, match="no compatible"):
        plan(platform="rtx6000", found=no_rtx)
    p = plan(platform="rtx6000", found=no_rtx, allow_a10g_fallback=True)
    bp = p["settings"]["tasks"][0]["notebook_task"]["base_parameters"]
    assert p["platform"] == "a10g" and p["fallback"] and bp["REQUEST"] == "rtx6000" and bp["ALLOW_A10G_FALLBACK"] == "yes"
    p = plan(platform="a10g")
    assert p["node_type"] == "g5.2xlarge" and not p["fallback"]


def test_node_type_override_and_missing_settings():
    conf = dict(CONF, VINCENT_NODE_TYPE_RTX="custom-rtx")
    p = G.build_plan(conf, found(), platform="rtx6000", mode="optimized", stage="readiness", at=None,
                     allow_a10g_fallback=False, commit=COMMIT, confirm=None)
    assert p["node_type"] == "custom-rtx" and p["mode"] == "optimized"
    with pytest.raises(G.ControllerError, match="VINCENT_CKPT_DEST"):
        G.build_plan({"VINCENT_REPO_ROOT": "/x"}, found(), platform="auto", mode="conservative", stage="readiness",
                     at=None, allow_a10g_fallback=False, commit=COMMIT, confirm=None)
    with pytest.raises(G.ControllerError):
        plan(mode="fast")


def test_schedule_is_server_side_quartz_in_asia_kolkata():
    now = dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST)
    at = G.parse_at("2026-12-11 02:30", now=now)
    p = plan(at=at)
    sch = p["settings"]["schedule"]
    assert sch == {"quartz_cron_expression": "0 30 2 11 12 ? 2026", "timezone_id": "Asia/Kolkata",
                   "pause_status": "UNPAUSED"}
    bp = p["settings"]["tasks"][0]["notebook_task"]["base_parameters"]
    assert int(bp["AUTH_EXPIRES_UNIX"]) == int(at.timestamp() + G.AUTH_WINDOW_HOURS * 3600)
    assert at.utcoffset() == dt.timedelta(hours=5, minutes=30)
    with pytest.raises(G.ControllerError, match="future"):
        G.parse_at("2026-12-10 09:02", now=now)
    with pytest.raises(G.ControllerError, match="YYYY"):
        G.parse_at("tomorrow 2am", now=now)


def _train(plat, **kw):
    conf = dict(CONF, VINCENT_LICENSE_ACK="Owner 2026-12-10")
    args = dict(platform=plat, mode="conservative", stage="train", at=None, allow_a10g_fallback=False, commit=COMMIT,
                confirm=G.GPU_PHRASE, train_confirm=G.TRAIN_PHRASE, now=dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST))
    args.update(kw)
    return G.build_plan(conf, args.pop("found", found()), **args)


@pytest.mark.parametrize("plat,expect,request_", [("rtx6000", "rtx_pro_6000_blackwell", "rtx6000"),
                                                   ("a10g", "a10g", "a10g")])
def test_train_stage_runs_v8_on_either_gpu_only_after_readiness(plat, expect, request_):
    p = _train(plat, mode="optimized" if plat == "rtx6000" else "conservative")
    assert p["platform"] == expect
    tasks = {t["task_key"]: t for t in p["settings"]["tasks"]}
    assert tasks["train"]["depends_on"] == [{"task_key": "readiness"}] and tasks["train"]["run_if"] == "ALL_SUCCESS"
    assert tasks["train"]["job_cluster_key"] == tasks["readiness"]["job_cluster_key"]      # same machine, same receipts
    rp = tasks["readiness"]["notebook_task"]["base_parameters"]
    tp = tasks["train"]["notebook_task"]["base_parameters"]
    assert rp["FAIL_ON_NOT_READY"] == "yes" and rp["CONFIRM_GPU"] == G.GPU_PHRASE
    assert tasks["train"]["notebook_task"]["notebook_path"].endswith("notebooks/vincent_quant_32b_dual_v8")
    nb = G.REPO / "notebooks/vincent_quant_32b_dual_v8.ipynb"
    sha = hashlib.sha256(nb.read_bytes()).hexdigest()
    assert tp["EXPECT_NOTEBOOK_SHA256"] == sha == p["train_notebook_sha256"]
    assert tp["CONFIRM_GPU"] == G.TRAIN_PHRASE != G.GPU_PHRASE and tp["RUN"] == "yes" and tp["DRY_RUN"] == "no"
    assert tp["REPO_COMMIT"] == COMMIT and tp["STAGES"] == "all" and tp["RESUME"] == "auto"
    assert tp["RECEIPT_DIR"] == CONF["VINCENT_CKPT_DEST"] + "/receipts"                 # readiness writes them there
    assert tp["CKPT_DEST"] == CONF["VINCENT_CKPT_DEST"] + "/quant_v8"
    assert (tp["REQUEST"], tp["MODE"], tp["ALLOW_A10G_FALLBACK"]) == (rp["REQUEST"], rp["MODE"], rp["ALLOW_A10G_FALLBACK"])
    assert tp["REQUEST"] == request_
    assert int(tp["AUTH_EXPIRES_UNIX"]) > int(rp["AUTH_EXPIRES_UNIX"])                    # starts after readiness
    # the V8 notebook declares the same training phrase and every parameter the controller sends
    text = nb.read_text()
    assert f'GPU_CONFIRM_PHRASE = \\"{G.TRAIN_PHRASE}\\"' in text
    for k in tp:
        assert f'(\\"{k}\\"' in text, k


def test_training_needs_its_own_phrase_and_license_ack():
    for bad in (None, G.GPU_PHRASE, "nope", G.V7C.GPU_CONFIRM_PHRASE):
        with pytest.raises(G.ControllerError, match="training confirmation phrase"):
            _train("a10g", train_confirm=bad)
    with pytest.raises(G.ControllerError, match="LICENSE_ACK"):
        G.build_plan(dict(CONF), found(), platform="a10g", mode="conservative", stage="train", at=None,
                     allow_a10g_fallback=False, commit=COMMIT, confirm=G.GPU_PHRASE, train_confirm=G.TRAIN_PHRASE)
    plan_only = _train("rtx6000", confirm=None, train_confirm=None)                      # plan: no authorization at all
    tp = {t["task_key"]: t for t in plan_only["settings"]["tasks"]}["train"]["notebook_task"]["base_parameters"]
    assert tp["RUN"] == "no" and tp["CONFIRM_GPU"] == ""
    text = json.dumps(G.redacted(_train("a10g")))
    assert G.TRAIN_PHRASE not in text and G.GPU_PHRASE not in text


def test_train_fallback_to_a10g_is_explicit_and_scheduled_server_side():
    nts = {"node_types": [n for n in NODE_TYPES["node_types"] if "RTX" not in n.get("description", "")]}
    with pytest.raises(G.ControllerError, match="no compatible"):
        _train("rtx6000", found=G.discover(nts, VERSIONS))
    at = dt.datetime(2026, 12, 11, 2, 30, tzinfo=IST)
    p = _train("rtx6000", found=G.discover(nts, VERSIONS), allow_a10g_fallback=True, at=at)
    tp = {t["task_key"]: t for t in p["settings"]["tasks"]}["train"]["notebook_task"]["base_parameters"]
    assert p["fallback"] and p["platform"] == "a10g" and (tp["REQUEST"], tp["ALLOW_A10G_FALLBACK"]) == ("rtx6000", "yes")
    assert p["settings"]["schedule"] == {"quartz_cron_expression": "0 30 2 11 12 ? 2026", "timezone_id": "Asia/Kolkata",
                                         "pause_status": "UNPAUSED"}
    assert p["settings"]["max_concurrent_runs"] == 1
    # a readiness-only plan and a train plan never share a submission key; the training notebook sha is in it
    assert p["key"] != plan(platform="rtx6000", found=G.discover(nts, VERSIONS), allow_a10g_fallback=True, at=at)["key"]


def test_validate_and_train_commands_set_their_stage(monkeypatch):
    seen = []
    monkeypatch.setattr(G, "cmd_go", lambda argv: seen.append(argv) or 0)
    assert G.main(["validate", "--platform", "rtx6000", "--at", "2026-12-11 02:30"]) == 0
    assert G.main(["train", "--platform", "auto", "--allow-a10g-fallback"]) == 0
    assert seen == [["--platform", "rtx6000", "--at", "2026-12-11 02:30", "--stage", "readiness"],
                    ["--platform", "auto", "--allow-a10g-fallback", "--stage", "train"]]
    assert G.main(["train", "--stage", "readiness"]) == 1                                # the command owns the stage


def test_redacted_plan_hides_typed_phrases():
    text = json.dumps(G.redacted(plan()))
    assert G.GPU_PHRASE not in text and "<typed at launch>" in text


def test_submission_key_changes_with_every_pinned_input():
    base = ("c", "n", "a10g", "conservative", "readiness", None)
    keys = {G.submission_key(*base)}
    for i, alt in enumerate(["c2", "n2", "rtx", "optimized", "train", "2026-12-11 02:30"]):
        b = list(base)
        b[i] = alt
        keys.add(G.submission_key(*b))
    assert len(keys) == 7


# ------------------------------------------------------------------------------------------- submit, dedupe, recover
def test_run_now_is_submitted_once_and_duplicate_is_detected():
    fake = FakeJobs()
    p = plan()
    rec = G.submit(p, run=fake)
    assert rec["state"] == "submitted" and rec["run_id"] == 5000 and not rec.get("duplicate")
    again = G.submit(p, run=fake)
    assert again["duplicate"] and again["run_id"] == 5000
    assert sum(1 for c in fake.calls if c[:2] == ("jobs", "run-now")) == 1
    assert len(fake.runs) == 1


def test_lost_local_state_still_cannot_start_a_second_run():
    fake = FakeJobs()
    p = plan()
    G.submit(p, run=fake)
    fake.runs[5000]["state"] = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}
    (G.STATE_DIR / "state.json").unlink()                  # phone wiped the state: the idempotency token still holds
    rec = G.submit(p, run=fake)
    assert rec["run_id"] == 5000 and len(fake.runs) == 1


def test_create_that_landed_before_connection_drop_is_found_not_duplicated():
    fake = FakeJobs(drop_create=True)
    rec = G.submit(plan(), run=fake)
    assert len(fake.jobs) == 1 and rec["job_id"] == 100
    assert sum(1 for c in fake.calls if c[:2] == ("jobs", "create")) == 1


def test_existing_job_is_reset_not_recreated_and_two_jobs_with_the_name_refuse():
    fake = FakeJobs()
    G.submit(plan(), run=fake)
    fake.runs[5000]["state"] = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}
    G.submit(plan(mode="optimized"), run=fake)
    assert len(fake.jobs) == 1 and any(c[:2] == ("jobs", "reset") for c in fake.calls)
    fake.jobs[999] = dict(fake.jobs[100])
    with pytest.raises(G.ControllerError, match="2 jobs named"):
        G.submit(plan(stage="readiness", mode="conservative", commit="b" * 40), run=fake)


def test_active_run_or_other_armed_schedule_blocks_a_new_submission():
    fake = FakeJobs()
    G.submit(plan(), run=fake)                                       # run 5000 still RUNNING
    with pytest.raises(G.ControllerError, match="active run"):
        G.submit(plan(mode="optimized"), run=fake)
    fake.runs[5000]["state"] = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}
    at = G.parse_at("2026-12-11 02:30", now=dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST))
    rec = G.submit(plan(at=at), run=fake)
    assert rec["state"] == "scheduled" and rec["run_id"] is None
    assert fake.jobs[100]["schedule"]["timezone_id"] == "Asia/Kolkata"
    with pytest.raises(G.ControllerError, match="armed schedule"):
        G.submit(plan(mode="optimized"), run=fake)                   # would silently disarm the scheduled run
    assert G.submit(plan(at=at), run=fake)["duplicate"]


def test_cancel_stops_run_and_pauses_schedule_then_recover_reconciles():
    fake = FakeJobs()
    at = G.parse_at("2026-12-11 02:30", now=dt.datetime(2026, 12, 10, 9, 0, tzinfo=IST))
    G.submit(plan(at=at), run=fake)
    # the scheduler fires server-side while the phone is offline
    fake.runs[7000] = {"job_id": 100, "trigger": "PERIODIC", "state": {"life_cycle_state": "RUNNING"},
                       "start_time": 1}
    rec = G.recover(run=fake)
    assert [r["run_id"] for r in rec["active"]] == [7000]
    sub = list(G.load_state()["submissions"].values())[0]
    assert sub["run_id"] == 7000 and sub["state"] == "running"
    out = G.cancel("7000", run=fake)
    assert out == {"cancelled_run": "7000", "paused_schedule": 100}
    assert fake.runs[7000]["state"]["result_state"] == "CANCELED"
    assert fake.jobs[100]["schedule"]["pause_status"] == "PAUSED"
    assert list(G.load_state()["submissions"].values())[0]["state"] == "cancelled"


def test_result_is_consolidated_and_saved_locally():
    fake = FakeJobs()
    rec = G.submit(plan(), run=fake)
    fake.runs[5000]["state"] = {"life_cycle_state": "TERMINATED", "result_state": "SUCCESS"}
    res = G.result(rec["run_id"], run=fake)
    assert res["readiness"]["verdict"] == "READY"
    assert json.loads((G.STATE_DIR / "results" / "run_5000.json").read_text())["readiness"]["verdict"] == "READY"
    text = G.summarise(res)
    assert "readiness verdict: READY" in text and "gate  1 hardware" in text


# --------------------------------------------------------------------------------------------- CLI, retries, secrets
def test_cli_uses_saved_profile_and_retries_only_transient_failures():
    calls, sleeps = [], []
    replies = [(1, "", "Error: connection reset by peer"), (1, "", "503 Service Unavailable"), (0, '{"ok": 1}', "")]

    def runner(cmd, **kw):
        calls.append(cmd)
        rc, out, err = replies.pop(0)
        return subprocess.CompletedProcess(cmd, rc, out, err)
    assert G.cli("jobs", "get", "1", retries=3, runner=runner, sleep=sleeps.append) == {"ok": 1}
    assert calls[0][-4:] == ["--profile", "vincent", "-o", "json"] and len(calls) == 3 and sleeps == [2.0, 4.0]

    calls.clear()

    def denied(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "PERMISSION_DENIED: cannot run job")
    with pytest.raises(G.ControllerError, match="PERMISSION_DENIED"):
        G.cli("jobs", "run-now", retries=4, runner=denied, sleep=sleeps.append)
    assert len(calls) == 1                                           # not transient: no retry

    def flaky(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1, "", "request timed out")
    calls.clear()
    with pytest.raises(G.ControllerError):
        G.cli("jobs", "get", "1", retries=2, runner=flaky, sleep=lambda s: None)
    assert len(calls) == 3                                           # bounded


def test_settings_refuse_credentials_and_unknown_keys(tmp_path):
    p = tmp_path / "gpu.env"
    p.write_text("VINCENT_REPO_ROOT=/Workspace/x\n# comment\nexport VINCENT_CKPT_DEST='/Volumes/a b'\n")
    assert G.load_conf(p) == {"VINCENT_REPO_ROOT": "/Workspace/x", "VINCENT_CKPT_DEST": "/Volumes/a b"}
    p.write_text("DATABRICKS_TOKEN=dapi" + "0" * 32 + "\n")
    with pytest.raises(G.ControllerError):
        G.load_conf(p)
    p.write_text("VINCENT_REPO_ROOT=dapi" + "0123456789abcdef" * 2 + "\n")
    with pytest.raises(G.ControllerError):
        G.load_conf(p)
    p.write_text("VINCENT_SURPRISE=1\n")
    with pytest.raises(G.ControllerError, match="unknown"):
        G.load_conf(p)


def test_launch_refuses_without_a_terminal(monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    assert G.main(["launch"]) == 1


def test_state_writes_are_atomic(tmp_path):
    st = G.load_state()
    G.log_event(st, action="x")
    G.save_state(st)
    assert not list(G.STATE_DIR.glob("*.tmp")) and G.load_state()["events"][0]["action"] == "x"


def test_end_to_end_plan_through_a_fake_databricks_executable(tmp_path, monkeypatch, capsys):
    """`plan` through the real subprocess path with a fake `databricks` on PATH: read-only calls only."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "calls.log"
    fake = bindir / "databricks"
    fake.write_text(f"""#!{sys.executable}
import json, sys
open({str(log)!r}, "a").write(" ".join(sys.argv[1:]) + "\\n")
a = sys.argv[1:]
if a[:2] == ["clusters", "list-node-types"]:
    print(json.dumps({json.dumps(NODE_TYPES)}))
elif a[:2] == ["clusters", "spark-versions"]:
    print(json.dumps({json.dumps(VERSIONS)}))
else:
    sys.exit("unexpected " + " ".join(a))
""")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    G.CONF.write_text("VINCENT_REPO_ROOT=/Workspace/Users/x/vincent-ai\nVINCENT_CKPT_DEST=/Volumes/c/s/v/g\n")
    monkeypatch.setattr(G, "local_head", lambda: COMMIT)
    monkeypatch.setattr(G, "dirty", lambda: False)
    assert G.main(["plan", "--platform", "rtx6000", "--mode", "optimized", "--at", "2099-01-02 03:04"]) == 0
    out = capsys.readouterr().out
    assert "nothing was sent" in out and G.GPU_PHRASE not in out
    plan_json = json.loads(out[:out.rindex("}") + 1])
    assert plan_json["settings"]["schedule"]["quartz_cron_expression"] == "0 4 3 2 1 ? 2099"
    called = log.read_text().splitlines()
    assert all(c.split()[:2] in (["clusters", "list-node-types"], ["clusters", "spark-versions"]) for c in called)
    assert all("--profile vincent" in c for c in called)


def test_dirty_checkout_refuses_to_plan(monkeypatch):
    G.CONF.write_text("VINCENT_REPO_ROOT=/x\nVINCENT_CKPT_DEST=/y\n")
    monkeypatch.setattr(G, "local_head", lambda: COMMIT)
    monkeypatch.setattr(G, "dirty", lambda: True)
    assert G.main(["plan"]) == 1


def test_shell_wrapper_never_traces_and_delegates():
    sh = (ROOT / "scripts" / "termux" / "vincent_gpu.sh").read_text()
    assert "set +x" in sh and 'gpu_controller.py" "$@"' in sh
    assert os.access(ROOT / "scripts" / "termux" / "vincent_gpu.sh", os.X_OK)
