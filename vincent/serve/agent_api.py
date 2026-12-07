"""Opt-in, authenticated repository-agent endpoints for the standalone OpenAI-compatible app.

  POST /v1/agent/runs        {"task", "path", "model"?, "seconds"?, "completion_budget"?, "wait"?} -> 202 (or 200 when wait)
                             or {"mode": "workspace", "task", "model"?, ...} (no "path": the operator fixes the file set)
  GET  /v1/agent/runs/{id}   status, patch, independent check result, usage (visible only to the submitting key)
  GET  /v1/agent/usage       the caller's accumulated usage and quotas

The workspace is fixed by the operator (VINCENT_AGENT_WORKSPACE, a git checkout); clients only name a tracked,
repository-relative Python file inside it, validated by the editor's own `_target` rules. The server never applies or
stages patches: it returns the verified diff. Contracts come only from the operator's VINCENT_CODE_CONTRACTS.

Env: VINCENT_AGENT_ENABLED=1 (otherwise every route answers 404), VINCENT_AGENT_WORKSPACE, VINCENT_AGENT_MODELS
(comma-separated allowed registry ids, default "vincent-1"), VINCENT_AGENT_MAX_SECONDS (run deadline cap, default 90),
VINCENT_AGENT_STEP_SECONDS (per provider call, default 20), VINCENT_AGENT_MAX_CONCURRENCY (default 2), plus the quota and
telemetry variables in usage.py (VINCENT_AGENT_USAGE_DB makes quotas and run records persistent across workers/restarts).

Workspace mode (package-aware multi-file editor, `vincent.agents.workspace`): enabled only when the operator sets
VINCENT_AGENT_WORKSPACE_SPEC (JSON file: approved edit/create/delete set and package roots) and VINCENT_AGENT_HIDDEN_TESTS
(hidden test directory outside the repository). Clients send only `mode: "workspace"` and a task; the request schema has
no field for paths, specs or test locations, so a client cannot widen the approved set. Optional
VINCENT_AGENT_SESSION_DIR holds per-run session state (default: a temporary directory per run).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..http_auth import require_key
from .registry import ModelRegistry, RegistryError
from .usage import QuotaExceeded, Telemetry, UsageLedger, key_id, ledger_from_env

MAX_RUNS_KEPT = 1000


class AgentRunReq(BaseModel):
    task: str = Field(min_length=1, max_length=8000)
    mode: Literal["file", "workspace"] = "file"
    path: Optional[str] = Field(default=None, min_length=1, max_length=256)
    model: Optional[str] = None
    seconds: float = 60.0
    completion_budget: int = Field(default=8192, ge=1, le=12288)
    wait: bool = False
    model_config = {"extra": "forbid"}


def _enabled() -> bool:
    return os.environ.get("VINCENT_AGENT_ENABLED", "").strip().lower() in ("1", "true", "yes")


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def agent_key(request: Request, x_vincent_key: Optional[str] = Header(default=None),
              authorization: Optional[str] = Header(default=None)) -> str:
    require_key(request, x_vincent_key, authorization)
    supplied = x_vincent_key or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    return key_id(supplied)


class AgentService:
    def __init__(self, registry: ModelRegistry, ledger: Optional[UsageLedger] = None, telemetry: Optional[Telemetry] = None):
        self.registry = registry
        self.ledger = ledger or ledger_from_env()
        self.telemetry = telemetry or Telemetry()
        self.runs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(max(1, int(_float("VINCENT_AGENT_MAX_CONCURRENCY", 2))))

    def workspace(self) -> Path:
        ws = os.environ.get("VINCENT_AGENT_WORKSPACE")
        if not ws or not Path(ws).is_dir():
            raise HTTPException(503, "Agent workspace not configured")
        return Path(ws).resolve()

    def workspace_config(self, root: Path, commit: str):
        """Operator-fixed spec + hidden tests; validated against the pinned commit before any quota is charged."""
        from ..agents.package_checks import load_test_suite
        from ..agents.workspace import WorkspaceSpec, load_workspace
        spec_path, tests = os.environ.get("VINCENT_AGENT_WORKSPACE_SPEC"), os.environ.get("VINCENT_AGENT_HIDDEN_TESTS")
        if not spec_path or not tests:
            raise HTTPException(503, "Workspace mode not configured")
        try:
            spec = WorkspaceSpec.from_dict(json.loads(Path(spec_path).read_text(encoding="utf-8")))
            load_workspace(root, commit, spec)
            load_test_suite(Path(tests), root)
        except Exception:
            raise HTTPException(503, "Workspace mode misconfigured")
        return spec, Path(tests)

    def submit(self, req: AgentRunReq, kid: str) -> Dict[str, Any]:
        from ..agents.repository import _git, _target
        if (req.mode == "file") != (req.path is not None):
            raise HTTPException(400, "path is required in file mode and not accepted in workspace mode")
        allowed = [m.strip() for m in os.environ.get("VINCENT_AGENT_MODELS", "vincent-1").split(",") if m.strip()]
        model = req.model or allowed[0]
        if model not in allowed:
            raise HTTPException(400, "model is not enabled for agent runs")
        try:
            self.registry.resolve(model)
        except RegistryError as e:
            raise HTTPException(404, str(e))
        ws = self.workspace()
        try:
            root = Path(_git(ws, "rev-parse", "--show-toplevel").decode().rstrip("\n")).resolve()
            if root != ws:
                raise HTTPException(503, "Agent workspace must be a repository root")
            commit = _git(root, "rev-parse", "--verify", "HEAD^{commit}").decode().strip()
            if req.mode == "file":
                _target(root, commit, req.path)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(400, f"invalid target: {e}" if isinstance(e, ValueError) else "invalid target")
        workspace = self.workspace_config(root, commit) if req.mode == "workspace" else None
        if not self.slots.acquire(blocking=False):
            raise HTTPException(429, "agent concurrency limit reached", headers={"Retry-After": "5"})
        try:
            self.ledger.start_run(kid)
        except QuotaExceeded as e:
            self.slots.release()
            self.telemetry.record("agent_run_rejected", key=kid, status="quota_exhausted", reason=str(e))
            raise HTTPException(429, str(e))
        seconds = max(1.0, min(req.seconds, _float("VINCENT_AGENT_MAX_SECONDS", 90)))
        run = {"id": "run-" + uuid.uuid4().hex[:20], "object": "agent.run", "status": "running", "model": model,
               "mode": req.mode, "path": req.path, "commit": commit, "created": int(time.time()), "deadline_seconds": seconds,
               "patch": "", "check": None, "model_calls": 0, "usage": {}, "_key": kid}
        if workspace is not None:
            run["approved"] = workspace[0].as_dict()
            run["telemetry"] = []
        with self.lock:
            self.runs[run["id"]] = run
            while len(self.runs) > MAX_RUNS_KEPT:
                self.runs.popitem(last=False)
        self._persist(run)
        worker = threading.Thread(target=self._execute, args=(run, req, root, seconds, workspace), daemon=True)
        worker.start()
        if req.wait:
            worker.join(seconds + 5)
        return run

    def _persist(self, run: Dict[str, Any]) -> None:
        save = getattr(self.ledger, "save_run", None)
        if save is not None:
            try:
                save(run)
            except Exception:
                pass

    def lookup(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self.lock:
            run = self.runs.get(run_id)
        if run is None and hasattr(self.ledger, "load_run"):
            try:
                run = self.ledger.load_run(run_id)
            except Exception:
                run = None
            if run is not None:
                run = self._reap(run)
        return run

    def _reap(self, run: Dict[str, Any]) -> Dict[str, Any]:
        """A stored run still 'running' that no live worker in this process owns, and whose
        deadline (plus grace) has passed, belonged to a process that died: mark it abandoned."""
        grace = _float("VINCENT_AGENT_REAP_GRACE", 60)
        if (run.get("status") == "running"
                and time.time() > run.get("created", 0) + run.get("deadline_seconds", 0) + grace):
            run = {**run, "status": "abandoned",
                   "check": {"status": "abandoned", "detail": "Worker stopped before the run finished", "suite": None}}
            self._persist(run)
            self.telemetry.record("agent_run", key=run.get("_key"), run_id=run["id"], model=run.get("model"),
                                  mode=run.get("mode"), status="abandoned")
        return run

    def _edit_workspace(self, root: Path, req: AgentRunReq, provider, seconds: float, workspace):
        from ..agents.workspace import edit_workspace
        spec, tests = workspace
        base = os.environ.get("VINCENT_AGENT_SESSION_DIR") or None
        with tempfile.TemporaryDirectory(prefix="vincent-ws-", dir=base) as session:
            return edit_workspace(root, spec, req.task, provider, tests_dir=tests, session_dir=Path(session) / "s",
                                  apply=False, seconds=seconds, completion_budget=req.completion_budget)

    def _execute(self, run: Dict[str, Any], req: AgentRunReq, root: Path, seconds: float, workspace=None) -> None:
        from ..agents.provider import ProviderTimeout, registry_provider
        from ..agents.repository import edit_repository
        started = time.monotonic()
        calls: list = []
        totals = {"prompt_tokens": 0, "completion_tokens": 0, "prompt_bytes": 0, "completion_bytes": 0}

        def on_call(row):
            calls.append(row)
            for k in totals:
                totals[k] += row[k]
        try:
            provider = registry_provider(self.registry, run["model"], step_seconds=_float("VINCENT_AGENT_STEP_SECONDS", 20),
                                         run_deadline=started + seconds, ledger=self.ledger, key=run["_key"], on_call=on_call)
            if workspace is not None:
                result = self._edit_workspace(root, req, provider, seconds, workspace)
                run["telemetry"] = result.telemetry
            else:
                result = edit_repository(root, req.path, req.task, provider, apply=False, seconds=seconds,
                                         completion_budget=req.completion_budget)
            run.update(status=result.status, patch=result.patch, model_calls=result.model_calls,
                       check={"status": result.status, "detail": result.detail, "suite": result.suite})
        except ProviderTimeout as e:
            run.update(status="timeout", check={"status": "timeout", "detail": str(e), "suite": None})
        except QuotaExceeded as e:
            run.update(status="quota_exhausted", check={"status": "quota_exhausted", "detail": str(e), "suite": None})
        except Exception as e:  # never leak internals beyond the exception type
            run.update(status="error", check={"status": "error", "detail": type(e).__name__, "suite": None})
        finally:
            self.slots.release()
            run["model_calls"] = max(run["model_calls"], len(calls))
            run["usage"] = {**totals, "total_tokens": totals["prompt_tokens"] + totals["completion_tokens"]}
            run["elapsed_seconds"] = round(time.monotonic() - started, 3)
            self._persist(run)
            self.telemetry.record("agent_run", key=run["_key"], run_id=run["id"], model=run["model"], mode=run["mode"],
                                  path=run["path"],
                                  commit=run["commit"], status=run["status"], model_calls=run["model_calls"],
                                  elapsed_seconds=run["elapsed_seconds"], usage=run["usage"],
                                  call_seconds=[c["seconds"] for c in calls])

    def public(self, run: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in run.items() if not k.startswith("_")}


def mount_agent(app: FastAPI, registry: ModelRegistry, service: Optional[AgentService] = None) -> AgentService:
    svc = service or AgentService(registry)
    app.state.agent = svc

    def gate():
        if not _enabled():
            raise HTTPException(404, "Not Found")

    @app.post("/v1/agent/runs", dependencies=[Depends(gate)])
    def create_run(req: AgentRunReq, kid: str = Depends(agent_key)):
        run = svc.submit(req, kid)
        return JSONResponse(svc.public(run), status_code=200 if run["status"] != "running" else 202)

    @app.get("/v1/agent/runs/{run_id}", dependencies=[Depends(gate)])
    def get_run(run_id: str, kid: str = Depends(agent_key)):
        run = svc.lookup(run_id)
        if run is None or run["_key"] != kid:
            raise HTTPException(404, "unknown run")
        return svc.public(run)

    @app.get("/v1/agent/usage", dependencies=[Depends(gate)])
    def usage(kid: str = Depends(agent_key)):
        return {"usage": svc.ledger.snapshot(kid), "quotas": {"tokens": svc.ledger.token_quota,
                "runs": svc.ledger.run_quota, "bytes": svc.ledger.byte_quota}}
    return svc
