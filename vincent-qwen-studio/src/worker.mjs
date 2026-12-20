import { hasPassingTestReceipt } from "./runtime/coding-executor.mjs";
import { authenticateSupabaseRequest } from "./security/supabase-auth.mjs";
import { issueApprovalToken, verifyApprovalToken } from "./security/github-approval.mjs";
import { createDriveAuthorizationUrl, exchangeDriveCode, refreshDriveAccessToken, encryptDriveTokens, decryptDriveTokens, uploadDriveFile } from "./integrations/google-drive.mjs";
import { QWEN_MODELS, EXACT_QWEN_MODEL_ID, selectQwenModel, assertZeroCostQwenResponse, hasExactQwenBinding } from "./qwen-policy.mjs";

async function secretEquals(candidate, expected) {
  if (typeof candidate !== "string" || typeof expected !== "string" || !candidate || !expected) return false;
  const [a,b] = await Promise.all([crypto.subtle.digest("SHA-256",new TextEncoder().encode(candidate)),crypto.subtle.digest("SHA-256",new TextEncoder().encode(expected))]);
  const x = new Uint8Array(a), y = new Uint8Array(b);
  let diff = 0;
  for (let i=0;i<x.length;i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

const json = (body, status = 200, origin) => {
  const headers = new Headers({ "content-type":"application/json; charset=utf-8", "cache-control":"no-store", "vary":"Origin" });
  if (origin) {
    headers.set("access-control-allow-origin",origin);
    headers.set("access-control-allow-methods","GET, POST, OPTIONS");
    headers.set("access-control-allow-headers","authorization, content-type");
  }
  return new Response(JSON.stringify(body),{status,headers});
};

async function sha256Hex(value) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
}

async function dispatchCodingWorker(taskId, env) {
  if (!env.GITHUB_DISPATCH_TOKEN || env.STUDIO_WORKER_DISPATCH_REF !== "main") return "not_configured";
  const response = await fetch("https://api.github.com/repos/ahmednabeelshah/vincent-ai/actions/workflows/vincent-qwen-studio-worker.yml/dispatches", {
    method: "POST",
    headers: {
      authorization: "Bearer " + env.GITHUB_DISPATCH_TOKEN,
      accept: "application/vnd.github+json",
      "x-github-api-version": "2022-11-28",
      "user-agent": "Vincent-Qwen-Studio",
      "content-type": "application/json"
    },
    body: JSON.stringify({ ref: "main", inputs: { task_id: taskId } }),
    signal: AbortSignal.timeout(10000)
  });
  if (response.status === 204) return "dispatched";
  if (response.status === 404) return "workflow_not_registered_on_default_branch";
  if (response.status === 401 || response.status === 403) return "dispatch_permission_missing";
  return "dispatch_deferred";
}

async function githubApi(url, token, method = "GET", body = undefined) {
  const response = await fetch(url, {
    method,
    headers: {
      authorization: "Bearer " + token,
      accept: "application/vnd.github+json",
      "x-github-api-version": "2022-11-28",
      "user-agent": "Vincent-Qwen-Studio",
      ...(body === undefined ? {} : { "content-type": "application/json" })
    },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    signal: AbortSignal.timeout(12000)
  });
  let data = null;
  try { data = await response.json(); } catch { /* ignore non-JSON error bodies */ }
  return { ok: response.ok, status: response.status, data };
}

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
    if (url.pathname.startsWith("/internal/tasks/") && request.method === "POST") {
      if (!await secretEquals(request.headers.get("authorization")?.replace(/^Bearer\s+/i,""),env.STUDIO_CONTROLLER_SECRET)) return json({error:"CONTROLLER_UNAUTHORIZED"},401,origin);
      if (!env.STUDIO_STATE) return json({error:"DURABLE_TASK_STORE_NOT_CONFIGURED"},503,origin);
      const route = url.pathname.slice("/internal/tasks/".length);
      const allowed = new Set(["lease","heartbeat","complete","progress","checkpoint","get"]);
      if (!allowed.has(route)) return json({error:"NOT_FOUND"},404,origin);
      let input;
      try { input = await request.json(); } catch { return json({error:"INVALID_JSON"},400,origin); }
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const response = await stub.fetch("https://state/tasks/"+route,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify(input)});
      return new Response(response.body,{status:response.status,headers:{"content-type":"application/json","cache-control":"no-store"}});
    }
    if (url.pathname === "/internal/inference" && request.method === "POST") {
      const controllerSecret = request.headers.get("authorization")?.replace(/^Bearer\s+/i, "");
      if (!await secretEquals(controllerSecret, env.STUDIO_CONTROLLER_SECRET)) return json({ error: "CONTROLLER_UNAUTHORIZED" }, 401, origin);
      if (env.ALLOW_INFERENCE !== "true" || env.QWEN_ACCOUNT_ZERO_COST_CONFIRMED !== "true") return json({ error: "ZERO_COST_ACCOUNT_GATE_CLOSED" }, 503, origin);
      if (!env.OPENROUTER_API_KEY || !env.STUDIO_STATE) return json({ error: "QWEN_PROVIDER_NOT_CONFIGURED" }, 503, origin);
      let raw;
      try { raw = await request.text(); } catch { return json({ error: "INVALID_BODY" }, 400, origin); }
      if (new TextEncoder().encode(raw).byteLength > 600 * 1024) return json({ error: "INFERENCE_REQUEST_TOO_LARGE" }, 413, origin);
      let input;
      try { input = JSON.parse(raw); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
      if (typeof input.taskId !== "string" || typeof input.ownerId !== "string" || typeof input.leaseToken !== "string" ||
          !Array.isArray(input.messages) || input.messages.length < 1 || input.messages.length > 40) return json({ error: "INFERENCE_REQUEST_INVALID" }, 400, origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const taskResponse = await stub.fetch("https://state/tasks/get", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ taskId: input.taskId }) });
      if (!taskResponse.ok) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const { task } = await taskResponse.json();
      if (task.ownerId !== input.ownerId || task.status !== "running" || task.leaseToken !== input.leaseToken || task.leaseExpiresAt <= Date.now()) return json({ error: "LEASE_INVALID" }, 409, origin);
      let model;
      try { if (!hasExactQwenBinding(task)) throw new Error("MODEL_BINDING_INVALID"); model = selectQwenModel(task.modelId); if (model.provider !== "openrouter") throw new Error("PROVIDER_ADAPTER_NOT_AVAILABLE"); } catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400, origin); }
      if (input.messages.some(item => !item || !["system", "user", "assistant"].includes(item.role) || typeof item.content !== "string")) return json({ error: "INFERENCE_MESSAGE_INVALID" }, 400, origin);
      const messages = input.messages.map(item => ({ role: item.role, content: item.content }));
      const messageBytes = messages.reduce((sum, item) => sum + new TextEncoder().encode(item.content).byteLength, 0);
      if (messageBytes > 512 * 1024) return json({ error: "INFERENCE_MESSAGE_TOO_LARGE" }, 413, origin);
      const requestId = crypto.randomUUID();
      const reservationResponse = await stub.fetch("https://state/quota/reserve", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ requestId, ownerId: task.ownerId, modelId: model.id })
      });
      const reservation = await reservationResponse.json();
      if (!reservationResponse.ok) return json(reservation, reservationResponse.status, origin);
      let upstream;
      try {
        upstream = await fetch("https://openrouter.ai/api/v1/chat/completions", {
          method: "POST",
          headers: { authorization: "Bearer " + env.OPENROUTER_API_KEY, "content-type": "application/json", "http-referer": "https://vincent-qwen-studio.invalid", "x-title": "Vincent Qwen Coding Studio" },
          body: JSON.stringify({ model: model.id, messages, stream: false, max_tokens: Math.min(Math.max(Number(input.max_tokens) || 2048, 1), 4096), usage: { include: true } }),
          signal: AbortSignal.timeout(90000)
        });
      } catch {
        return json({ error: "QWEN_PROVIDER_UNAVAILABLE", quota_consumed: true }, 502, origin);
      }
      if (!upstream.ok) return json({ error: "QWEN_PROVIDER_ERROR", provider_status: upstream.status, quota_consumed: true }, 502, origin);
      let payload;
      try { payload = await upstream.json(); } catch { return json({ error: "QWEN_RESPONSE_INVALID", quota_consumed: true }, 502, origin); }
      try { assertZeroCostQwenResponse(payload, model.id); }
      catch (error) { return json({ error: error.message, inference_rejected: true, quota_consumed: true }, 502, origin); }
      const settled = await stub.fetch("https://state/quota/settle", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ requestId, costUsd: 0, promptTokens: payload.usage?.prompt_tokens, completionTokens: payload.usage?.completion_tokens, providerRequestId: payload.id })
      });
      if (!settled.ok) return json({ error: "QUOTA_SETTLEMENT_FAILED", inference_rejected: true }, 502, origin);
      return json({ model: payload.model, content: payload.choices?.[0]?.message?.content ?? "", usage: payload.usage, cost_usd: 0, quota_remaining: reservation.remainingDaily }, 200, origin);
    }

    if (url.pathname === "/api/tasks/control" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request,env);
      if (!auth.ok) return json({error:auth.error},auth.status,origin);
      if (!env.STUDIO_STATE) return json({error:"DURABLE_TASK_STORE_NOT_CONFIGURED"},503,origin);
      let input;
      try { input = await request.json(); } catch { return json({error:"INVALID_JSON"},400,origin); }
      if (!["pause","resume","cancel"].includes(input.action) || typeof input.taskId !== "string") return json({error:"TASK_CONTROL_INVALID"},400,origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const response = await stub.fetch("https://state/tasks/"+input.action,{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({taskId:input.taskId,ownerId:auth.user.id})});
      return new Response(response.body,{status:response.status,headers:{"content-type":"application/json","cache-control":"no-store",...(origin?{"access-control-allow-origin":origin}:{})}});
    }

    if (url.pathname === "/api/drive/connect" && request.method === "GET") {
      const auth = await authenticateSupabaseRequest(request,env);
      if (!auth.ok) return json({error:auth.error},auth.status,origin);
      if (!env.STUDIO_STATE || !env.GOOGLE_CLIENT_ID || !env.GOOGLE_REDIRECT_URI) return json({error:"DRIVE_OAUTH_NOT_CONFIGURED"},503,origin);
      const state = crypto.randomUUID();
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const saved = await stub.fetch("https://state/drive/oauth/begin",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({ownerId:auth.user.id,state,expiresAt:Date.now()+5*60*1000})});
      if (!saved.ok) return json({error:"DRIVE_OAUTH_STATE_FAILED"},503,origin);
      const authorizationUrl = createDriveAuthorizationUrl({clientId:env.GOOGLE_CLIENT_ID,redirectUri:env.GOOGLE_REDIRECT_URI,state});
      return Response.redirect(authorizationUrl,302);
    }
    if (url.pathname === "/api/drive/callback" && request.method === "GET") {
      if (!env.STUDIO_STATE || !env.GOOGLE_CLIENT_ID || !env.GOOGLE_CLIENT_SECRET || !env.GOOGLE_REDIRECT_URI || !env.DRIVE_TOKEN_ENCRYPTION_KEY || !env.STUDIO_APP_ORIGIN) return json({error:"DRIVE_OAUTH_NOT_CONFIGURED"},503,origin);
      const code = url.searchParams.get("code");
      const stateValue = url.searchParams.get("state");
      if (!code || !stateValue) return json({error:"DRIVE_OAUTH_CALLBACK_INVALID"},400,origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const consumed = await stub.fetch("https://state/drive/oauth/consume",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({state:stateValue})});
      if (!consumed.ok) return json({error:"DRIVE_OAUTH_STATE_INVALID"},400,origin);
      const {ownerId} = await consumed.json();
      try {
        const tokens = await exchangeDriveCode({code,clientId:env.GOOGLE_CLIENT_ID,clientSecret:env.GOOGLE_CLIENT_SECRET,redirectUri:env.GOOGLE_REDIRECT_URI});
        const ciphertext = await encryptDriveTokens(tokens,env.DRIVE_TOKEN_ENCRYPTION_KEY);
        const stored = await stub.fetch("https://state/drive/token/set",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({ownerId,ciphertext})});
        if (!stored.ok) throw new Error("DRIVE_TOKEN_STORAGE_FAILED");
        const appOrigin = new URL(env.STUDIO_APP_ORIGIN);
        if (appOrigin.protocol !== "https:") throw new Error("STUDIO_APP_ORIGIN_INVALID");
        return Response.redirect(new URL("/settings/integrations?drive=connected",appOrigin),303);
      } catch {
        const appOrigin = new URL(env.STUDIO_APP_ORIGIN);
        return Response.redirect(new URL("/settings/integrations?drive=error",appOrigin),303);
      }
    }
    if (url.pathname === "/api/drive/upload" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request,env);
      if (!auth.ok) return json({error:auth.error},auth.status,origin);
      if (!env.STUDIO_STATE || !env.DRIVE_TOKEN_ENCRYPTION_KEY || !env.GOOGLE_CLIENT_ID || !env.GOOGLE_CLIENT_SECRET || !env.DRIVE_FOLDER_ID) return json({error:"DRIVE_UPLOAD_NOT_CONFIGURED"},503,origin);
      const declaredSize = Number(request.headers.get("content-length") || 0);
      if (!Number.isInteger(declaredSize) || declaredSize < 1) return json({error:"CONTENT_LENGTH_REQUIRED"},411,origin);
      if (declaredSize > 5*1024*1024) return json({error:"DRIVE_FILE_TOO_LARGE"},413,origin);
      const bytes = await request.arrayBuffer();
      if (bytes.byteLength !== declaredSize) return json({error:"CONTENT_LENGTH_MISMATCH"},400,origin);
      if (bytes.byteLength < 1 || bytes.byteLength > 5*1024*1024) return json({error:"DRIVE_FILE_SIZE_INVALID"},413,origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const stored = await stub.fetch("https://state/drive/token/get",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({ownerId:auth.user.id})});
      if (!stored.ok) return json({error:"DRIVE_NOT_CONNECTED"},404,origin);
      const {ciphertext} = await stored.json();
      let tokens;
      try { tokens = await decryptDriveTokens(ciphertext,env.DRIVE_TOKEN_ENCRYPTION_KEY); }
      catch { return json({error:"DRIVE_TOKEN_DECRYPT_FAILED"},503,origin); }
      if (!tokens.accessToken || tokens.expiresAt <= Date.now()+30000) {
        try {
          const refreshed = await refreshDriveAccessToken({refreshToken:tokens.refreshToken,clientId:env.GOOGLE_CLIENT_ID,clientSecret:env.GOOGLE_CLIENT_SECRET});
          tokens = {...tokens,...refreshed};
          const nextCiphertext = await encryptDriveTokens(tokens,env.DRIVE_TOKEN_ENCRYPTION_KEY);
          await stub.fetch("https://state/drive/token/set",{method:"POST",headers:{"content-type":"application/json"},body:JSON.stringify({ownerId:auth.user.id,ciphertext:nextCiphertext})});
        } catch { return json({error:"DRIVE_TOKEN_REFRESH_FAILED"},503,origin); }
      }
      try {
        const result = await uploadDriveFile({accessToken:tokens.accessToken,fileName:request.headers.get("x-file-name") || "studio-file",mimeType:request.headers.get("content-type") || "application/octet-stream",bytes,folderId:env.DRIVE_FOLDER_ID});
        return json({uploaded:true,file:result},201,origin);
      } catch (error) { return json({error:error.message || "DRIVE_UPLOAD_FAILED"},502,origin); }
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
      try { model = selectQwenModel(input.model ?? EXACT_QWEN_MODEL_ID); if (model.provider !== "openrouter") throw new Error("PROVIDER_ADAPTER_NOT_AVAILABLE"); } catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400, origin); }
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (typeof input.repository !== "string" || !allowedRepos.includes(input.repository)) return json({ error: "REPOSITORY_NOT_ALLOWLISTED" }, 403, origin);
      const id = env.STUDIO_STATE.idFromName("studio-task-queue");
      const stub = env.STUDIO_STATE.get(id);
      const response = await stub.fetch("https://state/tasks/create", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ownerId: auth.user.id, prompt: input.prompt, modelId: model.id, repository: input.repository, baseBranch: input.baseBranch, idempotencyKey: input.idempotencyKey }) });
      const created = await response.json();
      if (!response.ok) return json(created, response.status, origin);
      let workerDispatch = "not_configured";
      if (created.task?.id) {
        try { workerDispatch = await dispatchCodingWorker(created.task.id, env); }
        catch { workerDispatch = "dispatch_deferred"; }
      }
      return json({ ...created, workerDispatch }, response.status, origin);
    }
    if (request.method === "GET" && url.pathname.startsWith("/api/tasks/")) {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE) return json({ error: "DURABLE_TASK_STORE_NOT_CONFIGURED" }, 503, origin);
      const taskId = decodeURIComponent(url.pathname.slice("/api/tasks/".length));
      if (!/^[a-f0-9-]{36}$/i.test(taskId)) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const response = await stub.fetch("https://state/tasks/get", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ taskId, ownerId: auth.user.id }) });
      if (!response.ok) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const data = await response.json();
      const safeTask = { ...data.task };
      delete safeTask.ownerId;
      delete safeTask.leaseToken;
      delete safeTask.leaseExpiresAt;
      return json({ task: safeTask, events: data.events || [], checkpoint: data.checkpoint || null }, 200, origin);
    }

    if (url.pathname.startsWith("/api/tasks/") && url.pathname.endsWith("/approve") && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE || !env.APPROVAL_HMAC_SECRET) return json({ error: "APPROVALS_NOT_CONFIGURED" }, 503, origin);
      const taskId = url.pathname.slice("/api/tasks/".length, -"/approve".length);
      if (!/^[a-f0-9-]{36}$/i.test(taskId)) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const taskResponse = await stub.fetch("https://state/tasks/get", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ taskId, ownerId: auth.user.id }) });
      if (!taskResponse.ok) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const { task, checkpoint } = await taskResponse.json();
      if (task.status !== "awaiting_approval" || !checkpoint) return json({ error: "TASK_NOT_AWAITING_APPROVAL" }, 409, origin);
      if (!hasPassingTestReceipt(checkpoint)) return json({ error: "TESTS_MUST_PASS_BEFORE_APPROVAL" }, 409, origin);
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (!allowedRepos.includes(task.repository)) return json({ error: "REPOSITORY_NOT_ALLOWLISTED" }, 403, origin);
      const branchName = "studio/" + task.id.toLowerCase();
      if (checkpoint.repository !== task.repository || checkpoint.branchName !== branchName ||
          typeof checkpoint.baseSha !== "string" || !/^[a-f0-9]{40}$/i.test(checkpoint.baseSha)) return json({ error: "CHECKPOINT_INVALID" }, 409, origin);
      const checkpointSha256 = await sha256Hex(JSON.stringify(checkpoint));
      const expiresAt = Date.now() + 5 * 60 * 1000;
      const nonce = crypto.randomUUID();
      const approvalToken = await issueApprovalToken(env.APPROVAL_HMAC_SECRET, {
        userId: auth.user.id, taskId: task.id, repository: task.repository, operation: "publish_task",
        branchName, baseSha: checkpoint.baseSha, checkpointSha256, nonce, expiresAt
      });
      return json({
        approved: true,
        approvalToken,
        expiresAt,
        branchName,
        checkpointSha256,
        verification: checkpoint.verification || { status: "unknown", passed: false },
        warning: "This one-use token authorizes one commit to the isolated studio/<task-id> branch. It cannot merge or modify the base branch."
      }, 200, origin);
    }

    if (url.pathname === "/api/github/publish-task" && request.method === "POST") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE || !env.APPROVAL_HMAC_SECRET || !env.GITHUB_WRITE_TOKEN) return json({ error: "GITHUB_WRITE_NOT_CONFIGURED" }, 503, origin);
      let input;
      try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
      let claims;
      try { claims = await verifyApprovalToken(env.APPROVAL_HMAC_SECRET, input.approvalToken); }
      catch (error) { return json({ error: error.message }, 403, origin); }
      if (claims.userId !== auth.user.id || claims.operation !== "publish_task" || typeof claims.taskId !== "string") return json({ error: "APPROVAL_SCOPE_MISMATCH" }, 403, origin);
      const allowedRepos = (env.ALLOWED_REPOSITORIES || "").split(",").map(x => x.trim()).filter(Boolean);
      if (!allowedRepos.includes(claims.repository) || !/^studio\/[a-f0-9-]{36}$/i.test(claims.branchName || "")) return json({ error: "APPROVAL_SCOPE_MISMATCH" }, 403, origin);
      const stub = env.STUDIO_STATE.get(env.STUDIO_STATE.idFromName("studio-task-queue"));
      const taskResponse = await stub.fetch("https://state/tasks/get", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ taskId: claims.taskId, ownerId: auth.user.id }) });
      if (!taskResponse.ok) return json({ error: "TASK_NOT_FOUND" }, 404, origin);
      const { task, checkpoint } = await taskResponse.json();
      if (task.status !== "awaiting_approval" || task.repository !== claims.repository || !checkpoint) return json({ error: "TASK_NOT_AWAITING_APPROVAL" }, 409, origin);
      const actualHash = await sha256Hex(JSON.stringify(checkpoint));
      if (actualHash !== claims.checkpointSha256 || checkpoint.baseSha !== claims.baseSha || checkpoint.branchName !== claims.branchName ||
          !hasPassingTestReceipt(checkpoint)) return json({ error: "APPROVAL_CHECKPOINT_MISMATCH" }, 409, origin);
      const [owner, name] = claims.repository.split("/");
      const api = "https://api.github.com/repos/" + encodeURIComponent(owner) + "/" + encodeURIComponent(name);
      const repoInfo = await githubApi(api, env.GITHUB_WRITE_TOKEN);
      if (!repoInfo.ok) return json({ error: "GITHUB_REPOSITORY_LOOKUP_FAILED", provider_status: repoInfo.status }, 502, origin);
      if (repoInfo.data.private || repoInfo.data.archived || repoInfo.data.visibility !== "public") return json({ error: "REPOSITORY_NOT_ELIGIBLE_FOR_PUBLIC_RUNNER" }, 403, origin);
      const refPath = claims.baseBranch || checkpoint.baseBranch || task.baseBranch || "main";
      const refUrl = api + "/git/ref/heads/" + refPath.split("/").map(encodeURIComponent).join("/");
      const baseRef = await githubApi(refUrl, env.GITHUB_WRITE_TOKEN);
      if (!baseRef.ok || baseRef.data.object?.sha !== claims.baseSha) return json({ error: "BASE_BRANCH_MOVED_REAPPROVAL_REQUIRED", provider_status: baseRef.status }, 409, origin);
      const branchRefUrl = api + "/git/ref/heads/" + claims.branchName.split("/").map(encodeURIComponent).join("/");
      const existingBranch = await githubApi(branchRefUrl, env.GITHUB_WRITE_TOKEN);
      if (existingBranch.ok) return json({ error: "TASK_BRANCH_ALREADY_EXISTS", branchName: claims.branchName }, 409, origin);
      if (existingBranch.status !== 404) return json({ error: "GITHUB_BRANCH_LOOKUP_FAILED", provider_status: existingBranch.status }, 502, origin);
      const baseCommit = await githubApi(api + "/git/commits/" + claims.baseSha, env.GITHUB_WRITE_TOKEN);
      if (!baseCommit.ok || !baseCommit.data.tree?.sha) return json({ error: "GITHUB_BASE_COMMIT_LOOKUP_FAILED", provider_status: baseCommit.status }, 502, origin);
      const consumed = await stub.fetch("https://state/approvals/consume", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ nonce: claims.nonce, expiresAt: claims.expiresAt }) });
      if (!consumed.ok) return json({ error: "APPROVAL_ALREADY_USED" }, 409, origin);
      const tree = checkpoint.edits.map(edit => edit.operation === "delete"
        ? { path: edit.path, mode: "100644", type: "blob", sha: null }
        : { path: edit.path, mode: "100644", type: "blob", content: edit.content });
      const createdTree = await githubApi(api + "/git/trees", env.GITHUB_WRITE_TOKEN, "POST", { base_tree: baseCommit.data.tree.sha, tree });
      if (!createdTree.ok || !createdTree.data.sha) return json({ error: "GITHUB_TREE_CREATE_FAILED", provider_status: createdTree.status }, 502, origin);
      const commitMessage = ("Vincent Studio: " + task.id + " — " + String(checkpoint.summary || "Approved coding task")).slice(0, 180);
      const commit = await githubApi(api + "/git/commits", env.GITHUB_WRITE_TOKEN, "POST", {
        message: commitMessage,
        tree: createdTree.data.sha,
        parents: [claims.baseSha]
      });
      if (!commit.ok || !commit.data.sha) return json({ error: "GITHUB_COMMIT_CREATE_FAILED", provider_status: commit.status }, 502, origin);
      const createdRef = await githubApi(api + "/git/refs", env.GITHUB_WRITE_TOKEN, "POST", { ref: "refs/heads/" + claims.branchName, sha: commit.data.sha });
      if (!createdRef.ok) return json({ error: "GITHUB_BRANCH_PUBLISH_FAILED", provider_status: createdRef.status, commitSha: commit.data.sha }, 502, origin);
      const recorded = await stub.fetch("https://state/tasks/published", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ taskId: task.id, ownerId: auth.user.id, branchName: claims.branchName, commitSha: commit.data.sha }) });
      if (!recorded.ok) return json({ error: "TASK_RESULT_RECORD_FAILED", branchName: claims.branchName, commitSha: commit.data.sha }, 502, origin);
      return json({ published: true, merged: false, repository: claims.repository, branchName: claims.branchName, commitSha: commit.data.sha, url: "https://github.com/" + claims.repository + "/tree/" + claims.branchName }, 201, origin);
    }

    if (url.pathname === "/api/tasks" && request.method === "GET") {
      const auth = await authenticateSupabaseRequest(request, env);
      if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
      if (!env.STUDIO_STATE) return json({ error: "DURABLE_TASK_STORE_NOT_CONFIGURED" }, 503, origin);
      const id = env.STUDIO_STATE.idFromName("studio-task-queue");
      const stub = env.STUDIO_STATE.get(id);
      const response = await stub.fetch("https://state/tasks/list", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ ownerId: auth.user.id }) });
      const data = await response.json();
      const tasks = (data.tasks || []).map(task => {
        const safeTask = { ...task };
        delete safeTask.ownerId;
        delete safeTask.leaseToken;
        delete safeTask.leaseExpiresAt;
        return safeTask;
      });
      return json({ tasks }, response.status, origin);
    }
    if (request.method !== "POST" || url.pathname !== "/api/chat") return json({ error: "NOT_FOUND" }, 404, origin);
    if (env.ALLOW_INFERENCE !== "true") return json({ error: "INFERENCE_DISABLED" }, 503, origin);
    if (env.QWEN_ACCOUNT_ZERO_COST_CONFIRMED !== "true") return json({ error: "ZERO_COST_ACCOUNT_GATE_CLOSED" }, 503, origin);
    if (!env.OPENROUTER_API_KEY) return json({ error: "PROVIDER_NOT_CONFIGURED" }, 503, origin);
    let input;
    let raw;
    try { raw = await request.text(); } catch { return json({ error: "INVALID_BODY" }, 400, origin); }
    if (new TextEncoder().encode(raw).byteLength > 65536) return json({ error: "REQUEST_TOO_LARGE" }, 413, origin);
    try { input = JSON.parse(raw); } catch { return json({ error: "INVALID_JSON" }, 400, origin); }
    if (!Array.isArray(input.messages) || input.messages.length < 1 || input.messages.length > 40) return json({ error: "INVALID_MESSAGES" }, 400, origin);
    let model;
    try { model = selectQwenModel(input.model ?? EXACT_QWEN_MODEL_ID); if (model.provider !== "openrouter") throw new Error("PROVIDER_ADAPTER_NOT_AVAILABLE"); }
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
