import { authenticateSupabaseRequest } from "./security/supabase-auth.mjs";
import { issueApprovalToken, verifyApprovalToken } from "./security/github-approval.mjs";
import { QWEN_MODELS, selectQwenModel, assertZeroCostQwenResponse } from "./qwen-policy.mjs";

const json = (body, status = 200, origin) => {
  const headers = new Headers({ "content-type":"application/json; charset=utf-8", "cache-control":"no-store", "vary":"Origin" });
  if (origin) {
    headers.set("access-control-allow-origin",origin);
    headers.set("access-control-allow-methods","GET, POST, OPTIONS");
    headers.set("access-control-allow-headers","authorization, content-type");
  }
  return new Response(JSON.stringify(body),{status,headers});
};

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = env.ALLOWED_ORIGIN;
    const requestOrigin = request.headers.get("origin");
    if (requestOrigin && origin && requestOrigin !== origin) return json({ error:"ORIGIN_NOT_ALLOWED" },403);
    if (request.method === "OPTIONS") return new Response(null, {
      status: 204,
      headers: {
        ...(origin ? { "access-control-allow-origin":origin } : {}),
        "access-control-allow-methods":"GET, POST, OPTIONS",
        "access-control-allow-headers":"authorization, content-type",
        "access-control-max-age":"86400",
        "vary":"Origin"
      }
    });
    if (request.method === "GET" && url.pathname === "/health") {
      return json({ status: "ok", service: "vincent-qwen-studio-api", inference: "disabled-until-key-and-zero-cost-proof" }, 200, origin);
    }
    if (request.method === "GET" && url.pathname === "/api/providers") {
      return json({ providers: QWEN_MODELS.map(({ id, provider, enabled, reason }) => ({ id, provider, enabled, reason: reason ?? null })) }, 200, origin);
    }
    if (url.pathname === "/api/github/approve-branch" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE || !env.APPROVAL_HMAC_SECRET) return json({ error: "APPROVALS_NOT_CONFIGURED" }, 503, origin);
      let input;
      try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (typeof input.repository !== "string" || !allowedRepos.includes(input.repository)) return json({ error: "REPOSITORY_NOT_ALLOWLISTED" }, 403, origin);
      if (input.operation !== "create_branch" || typeof input.branchName !== "string" || !/^studio\/[a-z0-9][a-z0-9._/-]{0,70}$/.test(input.branchName) || input.branchName.includes("..")) return json({ error: "OPERATION_NOT_ALLOWED" }, 400, origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const taskResponse = await stub.fetch("https://state/tasks/get", { method:"POST", headers:{"content-type":"application/json"}, body:JSON.stringify({ taskId:input.taskId, ownerId:auth.user.id }) });
      if (!taskResponse.ok) return json({ error:"TASK_NOT_FOUND" },404,origin);
      const { task } = await taskResponse.json();
      if (task.repository !== input.repository || task.status === "cancelled") return json({ error:"TASK_REPOSITORY_MISMATCH" },403,origin);
      const expiresAt = Date.now() + 5*60*1000;
      const nonce = crypto.randomUUID();
      const token = await issueApprovalToken(env.APPROVAL_HMAC_SECRET,{ userId:auth.user.id, taskId:task.id, repository:input.repository, operation:"create_branch", branchName:input.branchName, nonce, expiresAt });
      return json({ approved:true, approvalToken:token, expiresAt, warning:"This token authorizes exactly one branch creation in the allowlisted repository." },200,origin);
    }
    if (url.pathname === "/api/github/create-branch" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE || !env.APPROVAL_HMAC_SECRET || !env.GITHUB_WRITE_TOKEN) return json({ error: "GITHUB_WRITE_NOT_CONFIGURED" }, 503, origin);
      let input;
      try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
      let claims;
      try { claims = await verifyApprovalToken(env.APPROVAL_HMAC_SECRET,input.approvalToken); }
      catch (error) { return json({ error:error.message },403,origin); }
      if (claims.userId !== auth.user.id || claims.operation !== "create_branch") return json({ error:"APPROVAL_SCOPE_MISMATCH" },403,origin);
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (!allowedRepos.includes(claims.repository)) return json({ error:"REPOSITORY_NOT_ALLOWLISTED" },403,origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const taskResponse = await stub.fetch("https://state/tasks/get",{ method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({taskId:claims.taskId,ownerId:auth.user.id}) });
      if (!taskResponse.ok) return json({error:"TASK_NOT_FOUND"},404,origin);
      const { task } = await taskResponse.json();
      if (task.repository !== claims.repository) return json({error:"TASK_REPOSITORY_MISMATCH"},403,origin);
      const consumed = await stub.fetch("https://state/approvals/consume",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({nonce:claims.nonce,expiresAt:claims.expiresAt})});
      if (!consumed.ok) return json({error:"APPROVAL_ALREADY_USED"},409,origin);
      const [owner, name] = claims.repository.split("/");
      const api = `https://api.github.com/repos/${encodeURIComponent(owner)}/${encodeURIComponent(name)}`;
      const headers = { authorization:`Bearer ${env.GITHUB_WRITE_TOKEN}`, accept:"application/vnd.github+json", "x-github-api-version":"2022-11-28", "content-type":"application/json", "user-agent":"Vincent-Qwen-Studio" };
      const base = await fetch(`${api}/git/ref/heads/main`,{headers});
      if (!base.ok) return json({error:"GITHUB_BASE_REF_LOOKUP_FAILED",status:base.status},502,origin);
      const baseData = await base.json();
      const created = await fetch(`${api}/git/refs`,{method:"POST",headers,body:JSON.stringify({ref:`refs/heads/${claims.branchName}`,sha:baseData.object.sha})});
      if (!created.ok) return json({error:"GITHUB_BRANCH_CREATE_FAILED",status:created.status},502,origin);
      const branchData = await created.json();
      return json({created:true,repository:claims.repository,branch:claims.branchName,ref:branchData.ref},201,origin);
    }

    if (url.pathname === "/api/tasks" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE) return json({ error: "DURABLE_TASK_STORE_NOT_CONFIGURED" }, 503, origin);
      let input;
      try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
      let model;
      try { model = selectQwenModel(input.model ?? "qwen/qwen3-coder:free"); } catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400, origin); }
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (typeof input.repository !== "string" || !allowedRepos.includes(input.repository)) return json({ error: "REPOSITORY_NOT_ALLOWLISTED" }, 403, origin);
      const id = env.STUDIO_STATE.idFromName("studio-task-queue");
      const stub = env.STUDIO_STATE.get(id);
      const response = await stub.fetch("https://state/tasks/create", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ownerId: auth.user.id, prompt: input.prompt, modelId: model.id, repository: input.repository }) });
      return new Response(response.body, { status: response.status, headers: { "content-type": "application/json", "cache-control": "no-store", ...(origin ? { "access-control-allow-origin": origin } : {}) } });
    }
    if (url.pathname === "/api/tasks" && request.method === "GET") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE) return json({ error: "DURABLE_TASK_STORE_NOT_CONFIGURED" }, 503, origin);
      const id = env.STUDIO_STATE.idFromName("studio-task-queue");
      const stub = env.STUDIO_STATE.get(id);
      const response = await stub.fetch("https://state/tasks/list", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ownerId: auth.user.id }) });
      return new Response(response.body, { status: response.status, headers: { "content-type": "application/json", "cache-control": "no-store", "access-control-allow-origin": origin } });
    }
    if (request.method !== "POST" || url.pathname !== "/api/chat") return json({ error: "NOT_FOUND" }, 404, origin);
    if (env.ALLOW_INFERENCE !== "true") return json({ error: "INFERENCE_DISABLED" }, 503, origin);
    if (!env.OPENROUTER_API_KEY) return json({ error: "PROVIDER_NOT_CONFIGURED" }, 503, origin);
    let input;
    let raw;
    try { raw = await request.text(); } catch { return json({ error: "INVALID_BODY" }, 400, origin); }
    if (new TextEncoder().encode(raw).byteLength > 65536) return json({ error: "REQUEST_TOO_LARGE" }, 413, origin);
    try { input = JSON.parse(raw); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
    if (!Array.isArray(input.messages) || input.messages.length < 1 || input.messages.length > 40) return json({ error: "INVALID_MESSAGES" }, 400, origin);
    let model;
    try { model = selectQwenModel(input.model ?? "qwen/qwen3-coder:free"); }
    catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400, origin); }
    const auth = await authenticateSupabaseRequest(request, env);
    if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
    if (!env.STUDIO_STATE) return json({ error: "QUOTA_LEDGER_NOT_CONFIGURED" }, 503, origin);
    const requestId = crypto.randomUUID();
    const stateId = env.STUDIO_STATE.idFromName("studio-task-queue");
    const state = env.STUDIO_STATE.get(stateId);
    const reservationResponse = await state.fetch("https://state/quota/reserve", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ requestId, ownerId: auth.user.id, modelId: model.id }) });
    const reservation = await reservationResponse.json();
    if (!reservationResponse.ok) return json(reservation, reservationResponse.status, origin);

    const upstream = await fetch("https://openrouter.ai/api/v1/chat/completions", {
      method: "POST",
      headers: { "authorization": `Bearer ${env.OPENROUTER_API_KEY}`, "content-type": "application/json", "http-referer": "https://vincent-qwen-studio.invalid", "x-title": "Vincent Qwen Coding Studio" },
      body: JSON.stringify({ model: model.id, messages: input.messages, stream: false, max_tokens: Math.min(Math.max(Number(input.max_tokens) || 1024, 1), 4096), usage: { include: true } })
    });
    if (!upstream.ok) return json({ error: "QWEN_PROVIDER_ERROR", provider_status: upstream.status }, 502, origin);
    const payload = await upstream.json();
    try { assertZeroCostQwenResponse(payload, model.id); }
    catch (error) { return json({ error: error.message, inference_rejected: true, quota_consumed: true }, 502, origin); }
    const settled = await state.fetch("https://state/quota/settle", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ requestId, costUsd: 0, promptTokens: payload.usage?.prompt_tokens, completionTokens: payload.usage?.completion_tokens, providerRequestId: payload.id }) });
    if (!settled.ok) return json({ error: "QUOTA_SETTLEMENT_FAILED", inference_rejected: true }, 502, origin);
    return json({ model: payload.model, content: payload.choices?.[0]?.message?.content ?? "", usage: payload.usage, cost_usd: 0, quota_remaining: reservation.remainingDaily }, 200, origin);
  }
};

export { StudioState } from "./runtime/studio-state.mjs";
