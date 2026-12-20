"use client";

import { useEffect, useMemo, useState } from "react";

const API_URL = (process.env.NEXT_PUBLIC_VINCENT_API_URL || "http://localhost:8787").replace(/\/+$/, "");
const SUPABASE_URL = (process.env.NEXT_PUBLIC_SUPABASE_URL || "").replace(/\/+$/, "");
const SUPABASE_KEY = process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY || "";
const DEFAULT_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct";

async function readJson(response) {
  let body;
  try { body = await response.json(); } catch { body = { error: "INVALID_SERVER_RESPONSE" }; }
  if (!response.ok) throw new Error(body.error || "HTTP_" + response.status);
  return body;
}

export default function Home() {
  const [apiStatus, setApiStatus] = useState("Checking API…");
  const [session, setSession] = useState(null);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authBusy, setAuthBusy] = useState(false);
  const [repository, setRepository] = useState("");
  const [baseBranch, setBaseBranch] = useState("main");
  const [prompt, setPrompt] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submissionKey, setSubmissionKey] = useState("");
  const [tasks, setTasks] = useState([]);
  const [selectedTaskId, setSelectedTaskId] = useState("");
  const [detail, setDetail] = useState(null);
  const [busyAction, setBusyAction] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const selectedTask = useMemo(
    () => tasks.find(task => task.id === selectedTaskId) || detail?.task || null,
    [tasks, selectedTaskId, detail]
  );

  async function supabaseAuth(grant, payload) {
    if (!SUPABASE_URL || !SUPABASE_KEY) throw new Error("SUPABASE_CLIENT_NOT_CONFIGURED");
    const response = await fetch(SUPABASE_URL + "/auth/v1/token?grant_type=" + grant, {
      method: "POST",
      headers: { apikey: SUPABASE_KEY, "content-type": "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store"
    });
    return readJson(response);
  }

  async function saveSession(next) {
    const value = {
      access_token: next.access_token,
      refresh_token: next.refresh_token,
      expires_at: next.expires_at || Math.floor(Date.now() / 1000) + Number(next.expires_in || 3600),
      user: next.user || session?.user
    };
    setSession(value);
    if (typeof window !== "undefined") window.sessionStorage.setItem("vincent-studio-session", JSON.stringify(value));
    return value;
  }

  async function refreshSession(current = session) {
    if (!current?.refresh_token) throw new Error("SESSION_EXPIRED");
    const next = await supabaseAuth("refresh_token", { refresh_token: current.refresh_token });
    return saveSession(next);
  }

  async function apiRequest(path, options = {}) {
    if (!session?.access_token) throw new Error("AUTH_REQUIRED");
    let token = session.access_token;
    let response = await fetch(API_URL + path, {
      ...options,
      headers: {
        ...(options.body ? { "content-type": "application/json" } : {}),
        ...(options.headers || {}),
        authorization: "Bearer " + token
      },
      cache: "no-store"
    });
    if (response.status === 401 && session.refresh_token) {
      const next = await refreshSession(session);
      token = next.access_token;
      response = await fetch(API_URL + path, {
        ...options,
        headers: {
          ...(options.body ? { "content-type": "application/json" } : {}),
          ...(options.headers || {}),
          authorization: "Bearer " + token
        },
        cache: "no-store"
      });
    }
    return readJson(response);
  }

  async function signIn(event) {
    event.preventDefault();
    setAuthBusy(true);
    setError("");
    setNotice("");
    try {
      const next = await supabaseAuth("password", { email: email.trim(), password });
      await saveSession(next);
      setPassword("");
      setNotice("Authenticated with Supabase.");
    } catch (err) {
      setError(err.message || "SIGN_IN_FAILED");
    } finally {
      setAuthBusy(false);
    }
  }

  async function signOut() {
    const current = session;
    try {
      if (current?.access_token && SUPABASE_URL && SUPABASE_KEY) {
        await fetch(SUPABASE_URL + "/auth/v1/logout", {
          method: "POST",
          headers: { apikey: SUPABASE_KEY, authorization: "Bearer " + current.access_token },
          cache: "no-store"
        });
      }
    } catch { /* Local session is cleared even when remote sign-out is unavailable. */ }
    setSession(null);
    setTasks([]);
    setDetail(null);
    setSelectedTaskId("");
    if (typeof window !== "undefined") window.sessionStorage.removeItem("vincent-studio-session");
  }

  async function refreshTasks() {
    const data = await apiRequest("/api/tasks");
    const nextTasks = Array.isArray(data.tasks) ? data.tasks : [];
    setTasks(nextTasks);
    if (!selectedTaskId && nextTasks.length) setSelectedTaskId(nextTasks[0].id);
    return nextTasks;
  }

  async function refreshDetail(taskId = selectedTaskId) {
    if (!taskId) return null;
    const data = await apiRequest("/api/tasks/" + encodeURIComponent(taskId));
    setDetail(data);
    return data;
  }

  async function submitTask(event) {
    event.preventDefault();
    if (!repository.trim() || !prompt.trim()) return;
    setSubmitting(true);
    setError("");
    setNotice("");
    try {
      const key = submissionKey || crypto.randomUUID();
      if (!submissionKey) setSubmissionKey(key);
      const data = await apiRequest("/api/tasks", {
        method: "POST",
        body: JSON.stringify({
          repository: repository.trim(),
          baseBranch: baseBranch.trim() || "main",
          prompt: prompt.trim(),
          model: DEFAULT_MODEL,
          idempotencyKey: key
        })
      });
      setPrompt("");
      setSubmissionKey("");
      setSelectedTaskId(data.task.id);
      await refreshTasks();
      await refreshDetail(data.task.id);
      setNotice((data.deduplicated ? "Existing task returned. " : "Coding task queued. ") + "Worker dispatch: " + (data.workerDispatch || "not_configured") + ".");
    } catch (err) {
      setError(err.message || "TASK_SUBMISSION_FAILED");
    } finally {
      setSubmitting(false);
    }
  }

  async function controlTask(action) {
    if (!selectedTaskId) return;
    if (action === "cancel" && typeof window !== "undefined" && !window.confirm("Cancel this coding task?")) return;
    setBusyAction(action);
    setError("");
    setNotice("");
    try {
      await apiRequest("/api/tasks/control", {
        method: "POST",
        body: JSON.stringify({ action, taskId: selectedTaskId })
      });
      await refreshTasks();
      await refreshDetail(selectedTaskId);
      setNotice("Task " + action + " request completed.");
    } catch (err) {
      setError(err.message || "TASK_CONTROL_FAILED");
    } finally {
      setBusyAction("");
    }
  }

  async function approveAndPublish() {
    if (!selectedTaskId) return;
    setBusyAction("publish");
    setError("");
    setNotice("");
    try {
      const approval = await apiRequest("/api/tasks/" + encodeURIComponent(selectedTaskId) + "/approve", {
        method: "POST",
        body: JSON.stringify({})
      });
      const published = await apiRequest("/api/github/publish-task", {
        method: "POST",
        body: JSON.stringify({
          approvalToken: approval.approvalToken,
          checkpointSha256: approval.checkpointSha256
        })
      });
      await refreshTasks();
      await refreshDetail(selectedTaskId);
      setNotice("Approved changes published to " + published.branchName + ". No merge was performed.");
    } catch (err) {
      setError(err.message || "APPROVAL_OR_PUBLISH_FAILED");
    } finally {
      setBusyAction("");
    }
  }

  useEffect(() => {
    fetch(API_URL + "/health", { cache: "no-store" })
      .then(readJson)
      .then(() => setApiStatus("API reachable"))
      .catch(() => setApiStatus("API not connected"));
    try {
      const saved = window.sessionStorage.getItem("vincent-studio-session");
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed?.access_token && parsed?.refresh_token) setSession(parsed);
      }
    } catch {
      window.sessionStorage.removeItem("vincent-studio-session");
    }
  }, []);

  useEffect(() => {
    if (!session?.access_token) return undefined;
    let mounted = true;
    const load = async () => {
      try {
        const next = await apiRequest("/api/tasks");
        if (mounted) {
          const items = Array.isArray(next.tasks) ? next.tasks : [];
          setTasks(items);
          if (!selectedTaskId && items.length) setSelectedTaskId(items[0].id);
        }
      } catch (err) {
        if (mounted) setError(err.message || "TASK_LIST_FAILED");
      }
    };
    load();
    const timer = setInterval(load, 5000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [session?.access_token]);

  useEffect(() => {
    if (!session?.access_token || !selectedTaskId) {
      setDetail(null);
      return undefined;
    }
    let mounted = true;
    const load = async () => {
      try {
        const next = await apiRequest("/api/tasks/" + encodeURIComponent(selectedTaskId));
        if (mounted) setDetail(next);
      } catch (err) {
        if (mounted && err.message !== "TASK_NOT_FOUND") setError(err.message || "TASK_DETAIL_FAILED");
      }
    };
    load();
    const timer = setInterval(load, 5000);
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [session?.access_token, selectedTaskId]);

  const status = detail?.task?.status || selectedTask?.status || "unknown";
  const checkpoint = detail?.checkpoint;
  const receipts = checkpoint?.verification?.receipts || [];
  const events = detail?.events || selectedTask?.recentEvents || [];
  const canApprove = status === "awaiting_approval" &&
    checkpoint?.verification?.status === "passed" &&
    checkpoint?.verification?.passed === true;

  return (
    <main className="shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">VINCENT / ENGINEERING WORKSPACE</p>
          <h1>Qwen Coding Studio</h1>
          <p className="muted">Durable task lifecycle · isolated code changes · explicit GitHub approval</p>
        </div>
        <div className="header-state">
          <span className="status">{apiStatus}</span>
          {session?.user?.email && <span className="user-chip">{session.user.email}</span>}
        </div>
      </header>

      {error && <div className="alert error" role="alert">{error}</div>}
      {notice && <div className="alert notice" role="status">{notice}</div>}

      {!session ? (
        <section className="panel auth-panel">
          <div className="panel-head">
            <div><p className="eyebrow">AUTHENTICATION</p><h2>Sign in to Studio</h2></div>
            <span className="pill">Supabase session required</span>
          </div>
          <form onSubmit={signIn}>
            <label htmlFor="email">Email</label>
            <input id="email" type="email" autoComplete="username" required value={email} onChange={event => setEmail(event.target.value)} />
            <label htmlFor="password">Password</label>
            <input id="password" type="password" autoComplete="current-password" required value={password} onChange={event => setPassword(event.target.value)} />
            <button type="submit" disabled={authBusy || !SUPABASE_URL || !SUPABASE_KEY}>
              {authBusy ? "Signing in…" : "Sign in"}
            </button>
            {(!SUPABASE_URL || !SUPABASE_KEY) && <p className="note">Supabase public URL and publishable key are not configured in this frontend.</p>}
          </form>
        </section>
      ) : (
        <>
          <section className="grid">
            <aside className="panel">
              <div className="panel-head"><h2>Runtime policy</h2><button className="secondary compact" onClick={signOut}>Sign out</button></div>
              <div className="metric"><span>Inference model</span><b>{DEFAULT_MODEL}</b></div>
              <div className="metric"><span>Provider activation</span><b className="warning-text">Gated</b></div>
              <div className="metric"><span>Account zero-cost proof</span><b>Required server-side</b></div>
              <div className="metric"><span>Repository scope</span><b>Exact allowlist</b></div>
              <div className="metric"><span>Public runner</span><b>Public repositories only</b></div>
              <div className="metric"><span>Repair budget</span><b>Maximum 2 retries</b></div>
              <p className="note">The task queue and UI do not prove provider pricing. Inference remains disabled until the exact Qwen route and account-level zero-cost controls are independently verified.</p>
              <p className="note">The worker workflow is isolated to this feature branch. Task dispatch still requires the owner-configured controller secret and a default-branch workflow registration.</p>
            </aside>

            <section className="panel">
              <div className="panel-head"><h2>Submit coding task</h2><span className="pill">Durable queue</span></div>
              <form onSubmit={submitTask}>
                <label htmlFor="repository">Authorized public GitHub repository</label>
                <input id="repository" value={repository} onChange={event => setRepository(event.target.value)} placeholder="owner/repository" required pattern="[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+" />
                <label htmlFor="baseBranch">Base branch</label>
                <input id="baseBranch" value={baseBranch} onChange={event => setBaseBranch(event.target.value)} placeholder="main" />
                <label htmlFor="taskPrompt">Coding task</label>
                <textarea id="taskPrompt" rows={7} value={prompt} onChange={event => setPrompt(event.target.value)} placeholder="Describe the desired code change and acceptance criteria…" required maxLength={12000} />
                <div className="form-footer">
                  <span className="muted small">Qwen only · no paid fallback · no merge</span>
                  <button type="submit" disabled={submitting || !repository.trim() || !prompt.trim()}>{submitting ? "Queueing…" : "Queue coding task"}</button>
                </div>
              </form>
            </section>
          </section>

          <section className="panel task-panel">
            <div className="panel-head">
              <div><p className="eyebrow">TASK CONTROL</p><h2>Execution history</h2></div>
              <button className="secondary compact" onClick={() => refreshTasks().catch(err => setError(err.message))}>Refresh</button>
            </div>
            {tasks.length === 0 ? <p className="muted">No coding tasks have been submitted.</p> : (
              <div className="task-layout">
                <div className="task-list">
                  {tasks.map(task => (
                    <button key={task.id} className={"task-row " + (task.id === selectedTaskId ? "selected" : "")} onClick={() => setSelectedTaskId(task.id)}>
                      <span className="task-row-top"><b>{task.repository}</b><span className={"status-tag " + String(task.status).replaceAll("_", "-")}>{task.status}</span></span>
                      <span className="muted small">{task.stage || task.status} · {Math.round(task.progress || 0)}%</span>
                      <span className="progress-track"><span style={{ width: Math.max(0, Math.min(100, task.progress || 0)) + "%" }} /></span>
                      <span className="task-date">{new Date(task.updatedAt || task.createdAt).toLocaleString()}</span>
                    </button>
                  ))}
                </div>

                <div className="task-detail">
                  {!detail ? <p className="muted">Select a task to inspect progress and results.</p> : (
                    <>
                      <div className="detail-title">
                        <div><p className="eyebrow">SELECTED TASK</p><h3>{detail.task.repository}</h3><p className="muted small">{detail.task.id}</p></div>
                        <span className={"status-tag " + String(status).replaceAll("_", "-")}>{status}</span>
                      </div>
                      <p className="task-summary">{detail.task.resultSummary || detail.task.prompt}</p>
                      <div className="progress-track large"><span style={{ width: Math.max(0, Math.min(100, detail.task.progress || 0)) + "%" }} /></div>
                      <div className="metric"><span>Stage</span><b>{detail.task.stage || status}</b></div>
                      <div className="metric"><span>Attempts / leases</span><b>{detail.task.attemptCount || 0}</b></div>
                      <div className="metric"><span>Approval state</span><b>{detail.task.approvalStatus || "Not started"}</b></div>

                      <div className="control-row">
                        {["queued", "running"].includes(status) && <button className="secondary" disabled={!!busyAction} onClick={() => controlTask("pause")}>Pause</button>}
                        {status === "paused" && <button className="secondary" disabled={!!busyAction} onClick={() => controlTask("resume")}>Resume</button>}
                        {["queued", "running", "paused"].includes(status) && <button className="danger" disabled={!!busyAction} onClick={() => controlTask("cancel")}>Cancel</button>}
                        {canApprove && <button disabled={!!busyAction} onClick={approveAndPublish}>{busyAction === "publish" ? "Publishing…" : "Approve & publish branch"}</button>}
                      </div>

                      {detail.task.branchName && <div className="result-line"><b>Branch:</b> <code>{detail.task.branchName}</code></div>}
                      {detail.task.commitSha && <div className="result-line"><b>Commit:</b> <code>{detail.task.commitSha}</code></div>}
                      {detail.task.branchName && <a className="text-link" href={"https://github.com/" + detail.task.repository + "/tree/" + detail.task.branchName} target="_blank" rel="noreferrer">Open isolated GitHub branch ↗</a>}

                      <h4>Progress events</h4>
                      <div className="event-list">
                        {events.length === 0 ? <p className="muted small">No progress events recorded.</p> : events.map(event => (
                          <div className="event" key={event.id}>
                            <span className="event-dot" />
                            <div><b>{event.type}</b><p>{event.detail?.message || event.detail?.stage || ""}</p><time>{new Date(event.createdAt).toLocaleString()}</time></div>
                          </div>
                        ))}
                      </div>

                      {checkpoint?.verification && (
                        <>
                          <h4>Test receipts</h4>
                          <div className="receipt-list">
                            <div className="metric"><span>Verification</span><b className={checkpoint.verification.passed ? "success-text" : "warning-text"}>{checkpoint.verification.status}</b></div>
                            <div className="metric"><span>Attempts</span><b>{checkpoint.verification.attempts}</b></div>
                            <div className="metric"><span>Repairs</span><b>{checkpoint.verification.repairsUsed}</b></div>
                            {receipts.map((receipt, index) => (
                              <details key={index} className="receipt">
                                <summary>Attempt {receipt.attempt + 1} · {receipt.ok ? "Passed" : "Failed"}</summary>
                                <p>{receipt.summary}</p>
                                <pre>{receipt.log || "No test log."}</pre>
                              </details>
                            ))}
                          </div>
                        </>
                      )}

                      {checkpoint?.diff && (
                        <>
                          <h4>Proposed diff</h4>
                          <pre className="diff-view">{checkpoint.diff}</pre>
                        </>
                      )}
                    </>
                  )}
                </div>
              </div>
            )}
          </section>
        </>
      )}

      <footer>Vincent Qwen Studio · isolated feature branch · no production Vincent/Rupaiyya writes · no automatic deployment</footer>
    </main>
  );
}
