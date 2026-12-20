import { authenticateSupabaseRequest } from "./security/supabase-auth.mjs";
import { QWEN_MODELS, selectQwenModel, assertZeroCostQwenResponse } from "./qwen-policy.mjs";

const json = (body, status = 200, origin = "*") => new Response(JSON.stringify(body), {
  status,
  headers: {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "access-control-allow-origin": origin,
    "access-control-allow-methods": "GET, POST, OPTIONS",
    "access-control-allow-headers": "content-type"
  }
});

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const origin = env.ALLOWED_ORIGIN || "*";
    if (request.method === "OPTIONS") return new Response(null, {
      status: 204,
      headers: {
        "access-control-allow-origin": origin,
        "access-control-allow-methods": "GET, POST, OPTIONS",
        "access-control-allow-headers": "content-type",
        "access-control-max-age": "86400"
      }
    });
    if (request.method === "GET" && url.pathname === "/health") {
      return json({ status: "ok", service: "vincent-qwen-studio-api", inference: "disabled-until-key-and-zero-cost-proof" }, 200, origin);
    }
    if (request.method === "GET" && url.pathname === "/api/providers") {
      return json({ providers: QWEN_MODELS.map(({ id, provider, enabled, reason }) => ({ id, provider, enabled, reason: reason ?? null })) }, 200, origin);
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
      return new Response(response.body, { status: response.status, headers: { "content-type": "application/json", "cache-control": "no-store", "access-control-allow-origin": origin } });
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
    const auth = await authenticateSupabaseRequest(request, env);
    if (!auth.ok) return json({ error: auth.error }, auth.status, origin);
    if (!env.STUDIO_STATE) return json({ error: "QUOTA_LEDGER_NOT_CONFIGURED" }, 503, origin);
    let model;
    try { model = selectQwenModel(input.model ?? "qwen/qwen3-coder:free"); }
    catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400, origin); }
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
