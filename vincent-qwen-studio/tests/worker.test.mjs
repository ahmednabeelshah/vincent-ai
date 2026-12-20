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
  assert.equal(data.providers.find(x => x.id === "qwen/qwen3-coder:free").enabled, false);
  assert.equal(data.providers.find(x => x.id === "qwen3-coder-next").enabled, false);
  assert.equal(data.providers.some(x => x.enabled), false);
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
  }), { ALLOW_INFERENCE: "true", QWEN_ACCOUNT_ZERO_COST_CONFIRMED: "true" });
  assert.equal(unconfigured.status, 503);
  assert.equal((await unconfigured.json()).error, "PROVIDER_NOT_CONFIGURED");
});
test("disabled and non-Qwen models never reach inference", async () => {
  const response = await worker.fetch(new Request("https://studio.test/api/chat", {
    method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: "openrouter/free", messages: [{ role: "user", content: "hello" }] })
  }), { ALLOW_INFERENCE: "true", QWEN_ACCOUNT_ZERO_COST_CONFIRMED: "true", OPENROUTER_API_KEY: "test-only-not-used" });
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


test("internal task controller rejects requests without its controller secret", async () => {
  const denied = await worker.fetch(new Request("https://studio.test/internal/tasks/lease", {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({})
  }), { STUDIO_CONTROLLER_SECRET: "controller-secret-that-is-long-enough-for-this-test" });
  assert.equal(denied.status, 401);
  assert.equal((await denied.json()).error, "CONTROLLER_UNAUTHORIZED");
});

test("Qwen task inference remains blocked until both inference and account-level zero-cost gates are set", async () => {
  const controller = "controller-secret-that-is-long-enough-for-this-test";
  const body = JSON.stringify({
    taskId: "00000000-0000-4000-8000-000000000001",
    ownerId: "00000000-0000-4000-8000-000000000002",
    leaseToken: "lease-token",
    messages: [{ role: "user", content: "Create a safe code change." }]
  });
  const request = () => new Request("https://studio.test/internal/inference", {
    method: "POST",
    headers: { authorization: "Bearer " + controller, "content-type": "application/json" },
    body
  });
  const missingInference = await worker.fetch(request(), { STUDIO_CONTROLLER_SECRET: controller });
  assert.equal(missingInference.status, 503);
  assert.equal((await missingInference.json()).error, "ZERO_COST_ACCOUNT_GATE_CLOSED");
  const missingAccountProof = await worker.fetch(request(), {
    STUDIO_CONTROLLER_SECRET: controller,
    ALLOW_INFERENCE: "true"
  });
  assert.equal(missingAccountProof.status, 503);
  assert.equal((await missingAccountProof.json()).error, "ZERO_COST_ACCOUNT_GATE_CLOSED");
});
