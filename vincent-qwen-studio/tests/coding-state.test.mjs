import { EXACT_QWEN_MODEL_ID, EXACT_QWEN_REVISION } from "../src/qwen-policy.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { StudioState } from "../src/runtime/studio-state.mjs";

class MemoryStorage {
  constructor() { this.data = new Map(); }
  async get(key) { return this.data.get(key); }
  async put(key, value) { this.data.set(key, value); }
  async delete(key) { return this.data.delete(key); }
  async transaction(fn) {
    const tx = {
      get: async key => this.data.get(key),
      put: async (key, value) => this.data.set(key, value),
      delete: async key => this.data.delete(key)
    };
    return fn(tx);
  }
}

function makeState() {
  const storage = new MemoryStorage();
  return { state: new StudioState({ storage }), storage };
}

async function post(state, path, body) {
  const response = await state.fetch(new Request("https://state" + path, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body)
  }));
  return { response, data: await response.json() };
}

async function createTask(state, overrides = {}) {
  const created = await post(state, "/tasks/create", {
    ownerId: "owner-a",
    prompt: "Add a testable parser.",
    modelId: EXACT_QWEN_MODEL_ID,
    repository: "example/repo",
    idempotencyKey: "task-create-key-01",
    ...overrides
  });
  assert.equal(created.response.status, 201);
  return created.data.task;
}

function passingCheckpoint(task, baseSha = "a".repeat(40)) {
  return {
    taskId: task.id,
    modelId: EXACT_QWEN_MODEL_ID,
    modelRevision: EXACT_QWEN_REVISION,
    phase: "final",
    approved: false,
    repository: task.repository,
    baseBranch: "main",
    baseSha,
    branchName: "studio/" + task.id,
    summary: "Add parser",
    edits: [{ path: "src/parser.mjs", operation: "create", content: "export const parse = value => String(value);\n" }],
    diff: "diff --git a/src/parser.mjs b/src/parser.mjs\n+export const parse = value => String(value);\n",
    verification: { status: "passed", passed: true, attempts: 1, repairsUsed: 0, receipts: [{ attempt: 0, supported: true, ok: true, exitCode: 0, commands: ["npm test"] }] },
    repairAttempt: 0,
    testReceipts: [{ attempt: 0, supported: true, ok: true, exitCode: 0, commands: ["npm test"] }]
  };
}

test("task creation is idempotent per owner and input model/repository are validated", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const duplicate = await post(state, "/tasks/create", {
    ownerId: "owner-a",
    prompt: "Different retry payload is ignored by the idempotency key.",
    modelId: EXACT_QWEN_MODEL_ID,
    repository: "example/repo",
    idempotencyKey: "task-create-key-01"
  });
  assert.equal(duplicate.response.status, 200);
  assert.equal(duplicate.data.deduplicated, true);
  assert.equal(duplicate.data.task.id, task.id);
  const badModel = await post(state, "/tasks/create", {
    ownerId: "owner-a", prompt: "x", modelId: "openrouter/free", repository: "example/repo"
  });
  assert.equal(badModel.response.status, 400);
  const disabledQwen = await post(state, "/tasks/create", {
    ownerId: "owner-a", prompt: "x", modelId: "qwen/qwen3-coder-480b-a35b-instruct:free", repository: "example/repo"
  });
  assert.equal(disabledQwen.response.status, 400);
  const badRepo = await post(state, "/tasks/create", {
    ownerId: "owner-a", prompt: "x", modelId: EXACT_QWEN_MODEL_ID, repository: "../repo"
  });
  assert.equal(badRepo.response.status, 400);
});

test("progress events and checkpoints are durable and owner-isolated", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id, leaseMs: 60000 });
  const leaseToken = lease.data.leased.leaseToken;
  const progress = await post(state, "/tasks/progress", {
    taskId: task.id, ownerId: "owner-a", leaseToken, stage: "validation", progress: 68, message: "Running safe tests."
  });
  assert.equal(progress.response.status, 200);
  const checkpoint = passingCheckpoint(task);
  const saved = await post(state, "/tasks/checkpoint", {
    taskId: task.id, ownerId: "owner-a", leaseToken, repository: task.repository, checkpoint
  });
  assert.equal(saved.response.status, 200);
  const ownRead = await post(state, "/tasks/get", { taskId: task.id, ownerId: "owner-a" });
  assert.equal(ownRead.response.status, 200);
  assert.equal(ownRead.data.checkpoint.summary, "Add parser");
  assert.equal(ownRead.data.events.some(event => event.type === "progress"), true);
  const otherRead = await post(state, "/tasks/get", { taskId: task.id, ownerId: "owner-b" });
  assert.equal(otherRead.response.status, 404);
});

test("awaiting approval is blocked without a passing test receipt", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id });
  const checkpoint = passingCheckpoint(task);
  checkpoint.verification = { status: "failed", passed: false, receipts: [{ ok: false }] };
  await post(state, "/tasks/checkpoint", {
    taskId: task.id, ownerId: "owner-a", leaseToken: lease.data.leased.leaseToken,
    repository: task.repository, checkpoint
  });
  const completed = await post(state, "/tasks/complete", {
    taskId: task.id, ownerId: "owner-a", leaseToken: lease.data.leased.leaseToken,
    status: "awaiting_approval", result: { summary: "Unverified" }
  });
  assert.equal(completed.response.status, 409);
  assert.equal(completed.data.error, "TESTS_MUST_PASS_BEFORE_APPROVAL");
});

test("only a passed checkpoint reaches approval; publish receipt validates branch and SHA", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id });
  const leaseToken = lease.data.leased.leaseToken;
  const checkpoint = passingCheckpoint(task);
  await post(state, "/tasks/checkpoint", {
    taskId: task.id, ownerId: "owner-a", leaseToken, repository: task.repository, checkpoint
  });
  const completed = await post(state, "/tasks/complete", {
    taskId: task.id, ownerId: "owner-a", leaseToken, status: "awaiting_approval",
    result: { summary: "Proposed changes" }
  });
  assert.equal(completed.response.status, 200);
  assert.equal(completed.data.task.status, "awaiting_approval");
  assert.equal(completed.data.task.approvalStatus, "pending");
  assert.equal(completed.data.task.commitSha, undefined);
  const invalid = await post(state, "/tasks/published", {
    taskId: task.id, ownerId: "owner-a", branchName: "studio/wrong-task", commitSha: "d".repeat(40)
  });
  assert.equal(invalid.response.status, 409);
  const published = await post(state, "/tasks/published", {
    taskId: task.id, ownerId: "owner-a", branchName: "studio/" + task.id, commitSha: "d".repeat(40)
  });
  assert.equal(published.response.status, 200);
  assert.equal(published.data.task.status, "succeeded");
  assert.equal(published.data.task.approvalStatus, "published");
});

test("checkpoint rejects protected files and oversized content", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id });
  const base = passingCheckpoint(task);
  const badPath = { ...base, edits: [{ path: ".github/workflows/deploy.yml", operation: "create", content: "bad" }] };
  const rejectedPath = await post(state, "/tasks/checkpoint", {
    taskId: task.id, ownerId: "owner-a", leaseToken: lease.data.leased.leaseToken,
    repository: task.repository, checkpoint: badPath
  });
  assert.equal(rejectedPath.response.status, 400);
  const tooLarge = { ...base, edits: [{ path: "src/large.mjs", operation: "create", content: "x".repeat(129 * 1024) }] };
  const rejectedSize = await post(state, "/tasks/checkpoint", {
    taskId: task.id, ownerId: "owner-a", leaseToken: lease.data.leased.leaseToken,
    repository: task.repository, checkpoint: tooLarge
  });
  assert.equal(rejectedSize.response.status, 413);
});

test("running cancellation revokes its lease; a stale worker cannot heartbeat or complete", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id });
  const leaseToken = lease.data.leased.leaseToken;
  const cancelled = await post(state, "/tasks/cancel", { taskId: task.id, ownerId: "owner-a" });
  assert.equal(cancelled.data.task.status, "cancelled");
  const heartbeat = await post(state, "/tasks/heartbeat", { taskId: task.id, leaseToken });
  assert.equal(heartbeat.response.status, 409);
  const complete = await post(state, "/tasks/complete", {
    taskId: task.id, ownerId: "owner-a", leaseToken, status: "succeeded"
  });
  assert.equal(complete.response.status, 409);
});

test("expired leases can be reclaimed, bounded attempts fail, and task pause/resume is owner-scoped", async () => {
  const { state, storage } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", { taskId: task.id, leaseMs: 30000 });
  const runningTask = lease.data.leased.task;
  runningTask.leaseExpiresAt = Date.now() - 1;
  await storage.put("task:" + task.id, runningTask);
  const recovered = await post(state, "/tasks/lease", { taskId: task.id, leaseMs: 60000 });
  assert.equal(recovered.data.leased.task.attemptCount, 2);
  for (let attempt = 0; attempt < 2; attempt++) {
    const current = recovered.data.leased.task;
    current.leaseExpiresAt = Date.now() - 1;
    await storage.put("task:" + task.id, current);
    const next = await post(state, "/tasks/lease", { taskId: task.id });
    if (attempt === 1) assert.equal(next.data.leased, null);
  }
  const after = await post(state, "/tasks/get", { taskId: task.id, ownerId: "owner-a" });
  assert.equal(after.data.task.status, "failed");
  const pausedTask = await createTask(state, { idempotencyKey: "separate-idempotency-02" });
  const paused = await post(state, "/tasks/pause", { taskId: pausedTask.id, ownerId: "owner-a" });
  assert.equal(paused.data.task.status, "paused");
  const wrongOwner = await post(state, "/tasks/resume", { taskId: pausedTask.id, ownerId: "owner-b" });
  assert.equal(wrongOwner.response.status, 404);
  const resumed = await post(state, "/tasks/resume", { taskId: pausedTask.id, ownerId: "owner-a" });
  assert.equal(resumed.data.task.status, "queued");
});

test("checkpoint model binding and unsupported or nonzero test receipts are rejected", async () => {
  const { state } = makeState();
  const task = await createTask(state);
  const lease = await post(state, "/tasks/lease", {taskId:task.id});
  const access = {taskId:task.id, ownerId:task.ownerId, leaseToken:lease.data.leased.leaseToken, repository:task.repository};
  const wrong = {...passingCheckpoint(task),modelRevision:"0".repeat(40)};
  assert.equal((await post(state,"/tasks/checkpoint",{...access,checkpoint:wrong})).response.status,400);
  for (const receipt of [
    {attempt:0,supported:true,ok:true,exitCode:1,commands:["npm test"]},
    {attempt:0,supported:true,ok:true,exitCode:0,commands:["npm run build"]}
  ]) {
    const cp=passingCheckpoint(task);
    cp.verification.receipts=[receipt];
    cp.testReceipts=[receipt];
    assert.equal((await post(state,"/tasks/checkpoint",{...access,checkpoint:cp})).response.status,200);
    const rejected=await post(state,"/tasks/complete",{...access,status:"awaiting_approval"});
    assert.equal(rejected.response.status,409);
    assert.equal(rejected.data.error,"TESTS_MUST_PASS_BEFORE_APPROVAL");
  }
});
