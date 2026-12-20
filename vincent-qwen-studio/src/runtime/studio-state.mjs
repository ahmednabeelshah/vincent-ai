import { EXACT_QWEN_MODEL_ID, EXACT_QWEN_REVISION, hasExactQwenBinding } from "../qwen-policy.mjs";
import { hasPassingTestReceipt } from "./coding-executor.mjs";
const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });
const DAY_LIMIT = 50;
const MINUTE_LIMIT = 20;
const MODEL_IDS = new Set([EXACT_QWEN_MODEL_ID]);
const MAX_CHECKPOINT_BYTES = 512 * 1024;
const EVENT_LIMIT = 200;

function safeCheckpointPath(path) {
  if (typeof path !== "string" || !path || path.length > 240 || path.startsWith("/") || path.includes("\\") || path.includes("\0")) return false;
  const parts = path.split("/");
  if (parts.some(part => !part || part === "." || part === "..")) return false;
  if (/^\.git(?:\/|$)/i.test(path) || /^\.github\/(?:workflows|actions)(?:\/|$)/i.test(path) ||
      /^\.vercel(?:\/|$)/i.test(path) || /^\.cloudflare(?:\/|$)/i.test(path) ||
      /(^|\/)\.env(?:$|\.)/i.test(path) ||
      /(^|\/)(?:secrets?|credentials?)(?:\/|$)/i.test(path) ||
      /(^|\/)(?:id_rsa|id_ed25519|authorized_keys)$/i.test(path) ||
      /(^|\/)(?:node_modules|\.next|\.turbo|dist|build|coverage|vendor|target)(?:\/|$)/i.test(path) ||
      /(^|\/)(?:vercel\.json|wrangler\.[^/]+|package-lock\.json|npm-shrinkwrap\.json|pnpm-lock\.yaml|yarn\.lock|\.npmrc|\.gitmodules)$/i.test(path) ||
      /\.(?:pem|key|p12|pfx|jks|keystore)$/i.test(path)) return false;
  return true;
}

export class StudioState {
  constructor(state) {
    this.state = state;
    this.storage = state.storage;
  }

  async appendEvent(tx, task, eventType, detail = {}) {
    const key = `task-events:${task.id}`;
    const events = await tx.get(key) || [];
    const safeDetail = {
      stage: typeof detail.stage === "string" ? detail.stage.slice(0, 80) : null,
      progress: Number.isInteger(detail.progress) ? Math.min(100, Math.max(0, detail.progress)) : null,
      message: typeof detail.message === "string" ? detail.message.slice(0, 500) : null,
      branchName: typeof detail.branchName === "string" ? detail.branchName.slice(0, 120) : null,
      errorCode: typeof detail.errorCode === "string" ? detail.errorCode.slice(0, 120) : null
    };
    events.push({ id: crypto.randomUUID(), type: eventType.slice(0, 80), detail: safeDetail, createdAt: Date.now() });
    if (events.length > EVENT_LIMIT) events.splice(0, events.length - EVENT_LIMIT);
    await tx.put(key, events);
  }

  async activeLease(tx, input) {
    const task = await tx.get(`task:${input.taskId}`);
    if (!task || task.status !== "running" || task.leaseToken !== input.leaseToken || !task.leaseExpiresAt || task.leaseExpiresAt <= Date.now()) return null;
    return task;
  }

  async fetch(request) {
    const url = new URL(request.url);
    if (request.method !== "POST") return json({ error: "METHOD_NOT_ALLOWED" }, 405);
    let input;
    try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400); }

    if (url.pathname === "/quota/reserve") {
      if (!input.requestId || !input.ownerId || !MODEL_IDS.has(input.modelId)) return json({ error: "INVALID_RESERVATION" }, 400);
      const now = Date.now();
      const day = new Date(now).toISOString().slice(0, 10);
      const minute = Math.floor(now / 60000);
      const result = await this.storage.transaction(async tx => {
        const existing = await tx.get(`reservation:${input.requestId}`);
        if (existing) return { ok: false, error: "DUPLICATE_RESERVATION" };
        const dailyKey = `daily:${day}`;
        const minuteKey = `minute:${minute}`;
        const daily = await tx.get(dailyKey) || 0;
        const perMinute = await tx.get(minuteKey) || 0;
        if (daily >= DAY_LIMIT) return { ok: false, error: "DAILY_FREE_QUOTA_EXHAUSTED" };
        if (perMinute >= MINUTE_LIMIT) return { ok: false, error: "RATE_LIMITED" };
        await tx.put(dailyKey, daily + 1);
        await tx.put(minuteKey, perMinute + 1, { expirationTtl: 180 });
        await tx.put(`reservation:${input.requestId}`, { ownerId: input.ownerId, modelId: input.modelId, reservedAt: now, status: "reserved" }, { expirationTtl: 172800 });
        return { ok: true, remainingDaily: DAY_LIMIT - daily - 1, remainingMinute: MINUTE_LIMIT - perMinute - 1 };
      });
      return json(result, result.ok ? 200 : 429);
    }

    if (url.pathname === "/quota/settle") {
      if (!input.requestId || typeof input.costUsd !== "number" || input.costUsd !== 0) return json({ error: "ZERO_COST_NOT_PROVEN" }, 400);
      const result = await this.storage.transaction(async tx => {
        const key = `reservation:${input.requestId}`;
        const reservation = await tx.get(key);
        if (!reservation) return { ok: false, error: "RESERVATION_NOT_FOUND" };
        if (reservation.status === "settled") return { ok: false, error: "ALREADY_SETTLED" };
        reservation.status = "settled";
        reservation.settledAt = Date.now();
        reservation.promptTokens = Number.isInteger(input.promptTokens) && input.promptTokens >= 0 ? input.promptTokens : 0;
        reservation.completionTokens = Number.isInteger(input.completionTokens) && input.completionTokens >= 0 ? input.completionTokens : 0;
        reservation.providerRequestId = typeof input.providerRequestId === "string" ? input.providerRequestId.slice(0, 160) : null;
        await tx.put(key, reservation, { expirationTtl: 172800 });
        return { ok: true };
      });
      return json(result, result.ok ? 200 : 409);
    }

    if (url.pathname === "/tasks/create") {
      if (typeof input.ownerId !== "string" || typeof input.prompt !== "string" || input.prompt.trim().length < 1 || input.prompt.length > 12000 ||
          typeof input.repository !== "string" || !/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(input.repository) || input.repository.split("/").some(part => part === "." || part === "..") || !MODEL_IDS.has(input.modelId)) {
        return json({ error: "INVALID_TASK" }, 400);
      }
      if (input.idempotencyKey !== undefined && (typeof input.idempotencyKey !== "string" || !/^[A-Za-z0-9._:-]{8,128}$/.test(input.idempotencyKey))) return json({ error: "IDEMPOTENCY_KEY_INVALID" }, 400);
      const result = await this.storage.transaction(async tx => {
        if (input.idempotencyKey) {
          const priorId = await tx.get(`task-idempotency:${input.ownerId}:${input.idempotencyKey}`);
          if (priorId) {
            const existing = await tx.get(`task:${priorId}`);
            if (existing) return { task: existing, deduplicated: true };
          }
        }
        const id = crypto.randomUUID();
        const task = {
          id,
          ownerId: input.ownerId,
          prompt: input.prompt,
          modelId: input.modelId,
          modelRevision: EXACT_QWEN_REVISION,
          repository: input.repository,
          baseBranch: typeof input.baseBranch === "string" && /^[A-Za-z0-9][A-Za-z0-9._/-]{0,119}$/.test(input.baseBranch) && !input.baseBranch.includes("..") && !input.baseBranch.includes("//") && !input.baseBranch.endsWith("/") && !input.baseBranch.includes("@{") ? input.baseBranch : "main",
          status: "queued",
          stage: "queued",
          progress: 0,
          createdAt: Date.now(),
          updatedAt: Date.now(),
          attemptCount: 0,
          idempotencyKey: input.idempotencyKey || null,
          approvalStatus: "not_required"
        };
        await tx.put(`task:${id}`, task);
        const queue = await tx.get("task-queue") || [];
        queue.push(id);
        await tx.put("task-queue", queue);
        if (input.idempotencyKey) await tx.put(`task-idempotency:${input.ownerId}:${input.idempotencyKey}`, id, { expirationTtl: 30 * 86400 });
        await this.appendEvent(tx, task, "queued", { stage: "queued", progress: 0, message: "Task accepted into the durable queue." });
        return { task, deduplicated: false };
      });
      return json(result, result.deduplicated ? 200 : 201);
    }

    if (url.pathname === "/drive/oauth/begin") {
      if (!input.ownerId || !input.state || !Number.isInteger(input.expiresAt) || input.expiresAt <= Date.now()) return json({ error: "INVALID_OAUTH_STATE" }, 400);
      await this.storage.put(`drive-oauth:${input.state}`, { ownerId: input.ownerId, expiresAt: input.expiresAt }, { expirationTtl: 600 });
      return json({ ok: true });
    }
    if (url.pathname === "/drive/oauth/consume") {
      const result = await this.storage.transaction(async tx => {
        const key = `drive-oauth:${input.state}`;
        const record = await tx.get(key);
        if (!record || record.expiresAt <= Date.now()) return null;
        await tx.delete(key);
        return record;
      });
      if (!result) return json({ error: "OAUTH_STATE_INVALID" }, 400);
      return json({ ownerId: result.ownerId });
    }
    if (url.pathname === "/drive/token/set") {
      if (!input.ownerId || typeof input.ciphertext !== "string" || input.ciphertext.length > 20000) return json({ error: "INVALID_DRIVE_TOKEN" }, 400);
      await this.storage.put(`drive-token:${input.ownerId}`, input.ciphertext);
      return json({ ok: true });
    }
    if (url.pathname === "/drive/token/get") {
      const ciphertext = await this.storage.get(`drive-token:${input.ownerId}`);
      if (!ciphertext) return json({ error: "DRIVE_NOT_CONNECTED" }, 404);
      return json({ ciphertext });
    }
    if (url.pathname === "/drive/token/delete") {
      await this.storage.delete(`drive-token:${input.ownerId}`);
      return json({ ok: true });
    }

    if (url.pathname === "/tasks/get") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || (input.ownerId && task.ownerId !== input.ownerId)) return json({ error: "TASK_NOT_FOUND" }, 404);
      const events = await this.storage.get(`task-events:${task.id}`) || [];
      const checkpoint = await this.storage.get(`task-checkpoint:${task.id}`) || null;
      return json({ task, events, checkpoint });
    }

    if (url.pathname === "/approvals/consume") {
      if (typeof input.nonce !== "string" || !Number.isInteger(input.expiresAt) || input.expiresAt <= Date.now()) return json({ error: "INVALID_APPROVAL" }, 400);
      const result = await this.storage.transaction(async tx => {
        const key = `approval:${input.nonce}`;
        if (await tx.get(key)) return { ok: false, error: "APPROVAL_ALREADY_USED" };
        await tx.put(key, { usedAt: Date.now() }, { expirationTtl: 600 });
        return { ok: true };
      });
      return json(result, result.ok ? 200 : 409);
    }

    if (url.pathname === "/tasks/list") {
      const queue = await this.storage.get("task-queue") || [];
      const tasks = [];
      for (const id of queue) {
        const task = await this.storage.get(`task:${id}`);
        if (task?.ownerId === input.ownerId) {
          const events = await this.storage.get(`task-events:${id}`) || [];
          tasks.push({ ...task, recentEvents: events.slice(-10) });
        }
      }
      tasks.sort((a, b) => b.createdAt - a.createdAt);
      return json({ tasks });
    }

    if (url.pathname === "/tasks/lease") {
      const leaseMs = Math.min(Math.max(Number(input.leaseMs) || 300000, 30000), 900000);
      const leased = await this.storage.transaction(async tx => {
        const queue = await tx.get("task-queue") || [];
        for (const id of queue) {
          if (input.taskId && id !== input.taskId) continue;
          const task = await tx.get(`task:${id}`);
          if (!task) continue;
          const reclaimable = task.status === "running" && task.leaseExpiresAt && task.leaseExpiresAt <= Date.now();
          if (task.status !== "queued" && !reclaimable) continue;
          if ((task.attemptCount || 0) >= 3) {
            task.status = "failed";
            task.stage = "failed";
            task.lastErrorCode = "MAX_ATTEMPTS_EXCEEDED";
            task.updatedAt = Date.now();
            await tx.put(`task:${id}`, task);
            await this.appendEvent(tx, task, "failed", { stage: "failed", progress: task.progress, errorCode: task.lastErrorCode, message: "Maximum lease attempts exceeded." });
            continue;
          }
          const leaseToken = crypto.randomUUID();
          task.status = "running";
          task.stage = task.stage === "queued" ? "starting" : task.stage;
          task.attemptCount = (task.attemptCount || 0) + 1;
          task.leaseToken = leaseToken;
          task.leaseExpiresAt = Date.now() + leaseMs;
          task.updatedAt = Date.now();
          await tx.put(`task:${id}`, task);
          await this.appendEvent(tx, task, "leased", { stage: task.stage, progress: task.progress, message: "A worker acquired the task lease." });
          return { task, leaseToken };
        }
        return null;
      });
      return json({ leased });
    }

    if (url.pathname === "/tasks/heartbeat") {
      const result = await this.storage.transaction(async tx => {
        const task = await this.activeLease(tx, input);
        if (!task) return null;
        task.leaseExpiresAt = Date.now() + Math.min(Math.max(Number(input.leaseMs) || 300000, 30000), 900000);
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        return { ok: true, leaseExpiresAt: task.leaseExpiresAt };
      });
      return json(result || { error: "LEASE_INVALID" }, result ? 200 : 409);
    }

    if (url.pathname === "/tasks/progress") {
      const result = await this.storage.transaction(async tx => {
        const task = await this.activeLease(tx, input);
        if (!task || task.ownerId !== input.ownerId) return null;
        task.stage = typeof input.stage === "string" ? input.stage.slice(0, 80) : task.stage;
        task.progress = Number.isInteger(input.progress) ? Math.min(99, Math.max(0, input.progress)) : task.progress;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, "progress", { stage: task.stage, progress: task.progress, message: input.message });
        return { ok: true, stage: task.stage, progress: task.progress };
      });
      return json(result || { error: "LEASE_INVALID" }, result ? 200 : 409);
    }

    if (url.pathname === "/tasks/checkpoint") {
      if (!input.checkpoint || typeof input.checkpoint !== "object" || Array.isArray(input.checkpoint)) return json({ error: "CHECKPOINT_INVALID" }, 400);
      const encoded = JSON.stringify(input.checkpoint);
      if (new TextEncoder().encode(encoded).byteLength > MAX_CHECKPOINT_BYTES) return json({ error: "CHECKPOINT_TOO_LARGE" }, 413);
      const checkpoint = input.checkpoint;
      if (!hasExactQwenBinding(checkpoint) || checkpoint.taskId !== input.taskId || !["proposal", "failed_test", "final"].includes(checkpoint.phase) || checkpoint.repository !== input.repository || !/^[a-f0-9]{40}$/i.test(checkpoint.baseSha || "") ||
          typeof checkpoint.branchName !== "string" || !/^studio\/[a-z0-9-]{8,80}$/.test(checkpoint.branchName) ||
          !Array.isArray(checkpoint.edits) || checkpoint.edits.length < 1 || checkpoint.edits.length > 24 ||
          (checkpoint.repairAttempt !== undefined && (!Number.isInteger(checkpoint.repairAttempt) || checkpoint.repairAttempt < 0 || checkpoint.repairAttempt > 2)) ||
          (checkpoint.testReceipts !== undefined && (!Array.isArray(checkpoint.testReceipts) || checkpoint.testReceipts.length > 3))) {
        return json({ error: "CHECKPOINT_MANIFEST_INVALID" }, 400);
      }
      let totalEditBytes = 0;
      for (const edit of checkpoint.edits) {
        if (!edit || !safeCheckpointPath(edit.path) || !["create", "update", "delete"].includes(edit.operation) ||
            (edit.operation === "delete" && typeof edit.content !== "undefined") ||
            (edit.operation !== "delete" && (typeof edit.content !== "string" || edit.content.includes("\0")))) {
          return json({ error: "CHECKPOINT_EDIT_INVALID" }, 400);
        }
        if (edit.operation !== "delete") {
          const size = new TextEncoder().encode(edit.content).byteLength;
          if (size > 128 * 1024) return json({ error: "CHECKPOINT_FILE_TOO_LARGE" }, 413);
          totalEditBytes += size;
          if (totalEditBytes > MAX_CHECKPOINT_BYTES) return json({ error: "CHECKPOINT_TOO_LARGE" }, 413);
        }
      }
      if (typeof checkpoint.diff === "string" && new TextEncoder().encode(checkpoint.diff).byteLength > MAX_CHECKPOINT_BYTES) return json({ error: "CHECKPOINT_DIFF_TOO_LARGE" }, 413);
      const result = await this.storage.transaction(async tx => {
        const task = await this.activeLease(tx, input);
        if (!task || task.ownerId !== input.ownerId || task.repository !== input.repository) return null;
        if (!hasExactQwenBinding(task) || checkpoint.branchName !== `studio/${task.id.toLowerCase()}` || checkpoint.baseBranch !== task.baseBranch) return null;
        await tx.put(`task-checkpoint:${task.id}`, checkpoint);
        task.checkpointUpdatedAt = Date.now();
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, "checkpoint", { stage: task.stage, progress: task.progress, message: "A resumable code checkpoint was saved." });
        return { ok: true, checkpointUpdatedAt: task.checkpointUpdatedAt };
      });
      return json(result || { error: "LEASE_INVALID" }, result ? 200 : 409);
    }

    if (url.pathname === "/tasks/complete") {
      const result = await this.storage.transaction(async tx => {
        const task = await this.activeLease(tx, input);
        if (!task || task.ownerId !== input.ownerId) return null;
        if (!["failed", "paused", "awaiting_approval"].includes(input.status)) return { error: "TASK_STATUS_INVALID" };
        if (input.status === "awaiting_approval") {
          const checkpoint = await tx.get(`task-checkpoint:${task.id}`);
          if (!checkpoint) return { error: "CHECKPOINT_REQUIRED" };
          if (!hasPassingTestReceipt(checkpoint)) return { error: "TESTS_MUST_PASS_BEFORE_APPROVAL" };
        }
        task.status = input.status;
        task.stage = input.status;
        task.progress = input.status === "awaiting_approval" || input.status === "succeeded" ? 100 : task.progress;
        task.leaseToken = null;
        task.leaseExpiresAt = null;
        task.result = input.result && typeof input.result === "object" ? input.result : null;
        task.resultSummary = typeof input.resultSummary === "string" ? input.resultSummary.slice(0, 4000) : (typeof input.result?.summary === "string" ? input.result.summary.slice(0, 4000) : null);
        task.lastErrorCode = typeof input.errorCode === "string" ? input.errorCode.slice(0, 120) : null;
        task.approvalStatus = input.status === "awaiting_approval" ? "pending" : task.approvalStatus;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, input.status, { stage: task.stage, progress: task.progress, message: task.resultSummary, errorCode: task.lastErrorCode });
        return { task };
      });
      if (!result) return json({ error: "LEASE_INVALID" }, 409);
      if (result.error) return json({ error: result.error }, 409);
      return json(result);
    }

    if (url.pathname === "/tasks/published") {
      const result = await this.storage.transaction(async tx => {
        const task = await tx.get(`task:${input.taskId}`);
        if (!task || task.ownerId !== input.ownerId || task.status !== "awaiting_approval" ||
            !/^studio\/[a-f0-9-]{36}$/i.test(input.branchName || "") ||
            input.branchName !== `studio/${task.id.toLowerCase()}` ||
            !/^[a-f0-9]{40}$/i.test(input.commitSha || "")) return null;
        task.status = "succeeded";
        task.stage = "published";
        task.progress = 100;
        task.approvalStatus = "published";
        task.branchName = input.branchName;
        task.commitSha = input.commitSha;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, "published", { stage: "published", progress: 100, branchName: task.branchName, message: "Approved changes were committed to the isolated branch." });
        return { task };
      });
      return json(result || { error: "TASK_NOT_AWAITING_APPROVAL" }, result ? 200 : 409);
    }

    if (url.pathname === "/tasks/resume") {
      const result = await this.storage.transaction(async tx => {
        const task = await tx.get(`task:${input.taskId}`);
        if (!task || task.ownerId !== input.ownerId) return { error: "TASK_NOT_FOUND" };
        if (task.status !== "paused" && task.status !== "failed") return { error: "TASK_NOT_RESUMABLE" };
        task.status = "queued";
        task.stage = "queued";
        task.progress = 0;
        task.attemptCount = 0;
        task.leaseToken = null;
        task.leaseExpiresAt = null;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        const queue = await tx.get("task-queue") || [];
        if (!queue.includes(task.id)) queue.push(task.id);
        await tx.put("task-queue", queue);
        await this.appendEvent(tx, task, "resumed", { stage: "queued", progress: 0, message: "Task returned to the durable queue." });
        return { task };
      });
      return json(result, result.error ? (result.error === "TASK_NOT_FOUND" ? 404 : 409) : 200);
    }

    if (url.pathname === "/tasks/pause") {
      const result = await this.storage.transaction(async tx => {
        const task = await tx.get(`task:${input.taskId}`);
        if (!task || task.ownerId !== input.ownerId) return { error: "TASK_NOT_FOUND" };
        if (task.status !== "queued" && task.status !== "running") return { error: "TASK_NOT_PAUSABLE" };
        task.status = "paused";
        task.stage = "paused";
        task.leaseToken = null;
        task.leaseExpiresAt = null;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, "paused", { stage: "paused", progress: task.progress, message: "Task paused by its owner." });
        return { task };
      });
      return json(result, result.error ? (result.error === "TASK_NOT_FOUND" ? 404 : 409) : 200);
    }

    if (url.pathname === "/tasks/cancel") {
      const result = await this.storage.transaction(async tx => {
        const task = await tx.get(`task:${input.taskId}`);
        if (!task || task.ownerId !== input.ownerId) return { error: "TASK_NOT_FOUND" };
        if (!["queued", "paused", "running"].includes(task.status)) return { error: "TASK_NOT_CANCELLABLE" };
        task.status = "cancelled";
        task.stage = "cancelled";
        task.leaseToken = null;
        task.leaseExpiresAt = null;
        task.updatedAt = Date.now();
        await tx.put(`task:${task.id}`, task);
        await this.appendEvent(tx, task, "cancelled", { stage: "cancelled", progress: task.progress, message: "Task cancelled by its owner; active lease revoked." });
        return { task };
      });
      return json(result, result.error ? (result.error === "TASK_NOT_FOUND" ? 404 : 409) : 200);
    }

    return json({ error: "NOT_FOUND" }, 404);
  }
}
