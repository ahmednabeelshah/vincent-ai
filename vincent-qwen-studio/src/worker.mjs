import { QWEN_MODELS, selectQwenModel, assertZeroCostQwenResponse } from "./qwen-policy.mjs";

const json = (body, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" }
});

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {
      return json({ status: "ok", service: "vincent-qwen-studio-api", inference: "disabled-until-key-and-zero-cost-proof" });
    }
    if (request.method === "GET" && url.pathname === "/api/providers") {
      return json({ providers: QWEN_MODELS.map(({ id, provider, enabled, reason }) => ({ id, provider, enabled, reason: reason ?? null })) });
    }
    if (request.method !== "POST" || url.pathname !== "/api/chat") return json({ error: "NOT_FOUND" }, 404);
    if (!env.OPENROUTER_API_KEY) return json({ error: "PROVIDER_NOT_CONFIGURED" }, 503);
    let input;
    try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400); }
    if (!Array.isArray(input.messages) || input.messages.length < 1 || input.messages.length > 40) return json({ error: "INVALID_MESSAGES" }, 400);
    let model;
    try { model = selectQwenModel(input.model ?? "qwen/qwen3-coder:free"); }
    catch { return json({ error: "MODEL_NOT_ALLOWLISTED_OR_DISABLED" }, 400); }

    const upstream = await fetch("https://openrouter.ai/api/v1/chat/completions", {
      method: "POST",
      headers: { "authorization": `Bearer ${env.OPENROUTER_API_KEY}`, "content-type": "application/json", "http-referer": "https://vincent-qwen-studio.invalid", "x-title": "Vincent Qwen Coding Studio" },
      body: JSON.stringify({ model: model.id, messages: input.messages, stream: false, max_tokens: Math.min(Math.max(Number(input.max_tokens) || 1024, 1), 4096), usage: { include: true } })
    });
    if (!upstream.ok) return json({ error: "QWEN_PROVIDER_ERROR", provider_status: upstream.status }, 502);
    const payload = await upstream.json();
    try { assertZeroCostQwenResponse(payload, model.id); }
    catch (error) { return json({ error: error.message, inference_rejected: true }, 502); }
    return json({ model: payload.model, content: payload.choices?.[0]?.message?.content ?? "", usage: payload.usage, cost_usd: 0 });
  }
};
