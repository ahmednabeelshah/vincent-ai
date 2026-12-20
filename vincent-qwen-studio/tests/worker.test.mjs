import test from "node:test";
import assert from "node:assert/strict";
import worker from "../src/worker.mjs";

test("health and provider discovery are read-only and CORS-enabled", async () => {
  const health = await worker.fetch(new Request("https://studio.test/health"), { ALLOWED_ORIGIN: "https://studio.example" });
  assert.equal(health.status, 200);
  assert.equal(health.headers.get("access-control-allow-origin"), "https://studio.example");
  assert.equal((await health.json()).service, "vincent-qwen-studio-api");
  const providers = await worker.fetch(new Request("https://studio.test/api/providers"), {});
  const data = await providers.json();
  assert.equal(data.providers.find(x => x.id === "qwen/qwen3-coder:free").enabled, true);
  assert.equal(data.providers.find(x => x.id === "qwen/qwen3-coder-480b-a35b-instruct:free").enabled, false);
});
test("preflight is supported and inference fails closed without a provider secret", async () => {
  const preflight = await worker.fetch(new Request("https://studio.test/api/chat", { method: "OPTIONS" }), {});
  assert.equal(preflight.status, 204);
  const disabled = await worker.fetch(new Request("https://studio.test/api/chat", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] })
  }), { OPENROUTER_API_KEY: "test-only-not-used" });
  assert.equal(disabled.status, 503);
  assert.equal((await disabled.json()).error, "INFERENCE_DISABLED");
  const unconfigured = await worker.fetch(new Request("https://studio.test/api/chat", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ messages: [{ role: "user", content: "hello" }] })
  }), { ALLOW_INFERENCE: "true" });
  assert.equal(unconfigured.status, 503);
  assert.equal((await unconfigured.json()).error, "PROVIDER_NOT_CONFIGURED");
});
test("disabled and non-Qwen models never reach inference", async () => {
  const response = await worker.fetch(new Request("https://studio.test/api/chat", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: "openrouter/free", messages: [{ role: "user", content: "hello" }] })
  }), { ALLOW_INFERENCE: "true", OPENROUTER_API_KEY: "test-only-not-used" });
  assert.equal(response.status, 400);
  assert.equal((await response.json()).error, "MODEL_NOT_ALLOWLISTED_OR_DISABLED");
});

test("task and Drive operations require a Supabase bearer session", async () => {
  const tasks = await worker.fetch(new Request("https://studio.test/api/tasks", { method:"POST", headers:{"content-type":"application/json"}, body:JSON.stringify({prompt:"x"}) }), {});
  assert.equal(tasks.status,401);
  assert.equal((await tasks.json()).error,"AUTH_REQUIRED");
  const drive = await worker.fetch(new Request("https://studio.test/api/drive/upload", { method:"POST", body:new Uint8Array([1]) }), {});
  assert.equal(drive.status,401);
  assert.equal((await drive.json()).error,"AUTH_REQUIRED");
});
