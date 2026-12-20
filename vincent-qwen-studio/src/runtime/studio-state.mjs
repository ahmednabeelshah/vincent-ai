const json = (body, status = 200) => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "no-store" } });
const DAY_LIMIT = 50;
const MINUTE_LIMIT = 20;

export class StudioState {
  constructor(state) { this.state = state; this.storage = state.storage; }

  async fetch(request) {
    const url = new URL(request.url);
    if (request.method !== "POST") return json({ error: "METHOD_NOT_ALLOWED" }, 405);
    let input;
    try { input = await request.json(); } catch { return json({ error: "INVALID_JSON" }, 400); }

    if (url.pathname === "/quota/reserve") {
      if (!input.requestId || !input.ownerId || !input.modelId) return json({ error: "INVALID_RESERVATION" }, 400);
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
        reservation.promptTokens = Number.isInteger(input.promptTokens) ? input.promptTokens : 0;
        reservation.completionTokens = Number.isInteger(input.completionTokens) ? input.completionTokens : 0;
        reservation.providerRequestId = typeof input.providerRequestId === "string" ? input.providerRequestId.slice(0, 160) : null;
        await tx.put(key, reservation, { expirationTtl: 172800 });
        return { ok: true };
      });
      return json(result, result.ok ? 200 : 409);
    }

    if (url.pathname === "/tasks/create") {
      if (typeof input.ownerId !== "string" || typeof input.prompt !== "string" || input.prompt.trim().length < 1 || input.prompt.length > 12000) return json({ error: "INVALID_TASK" }, 400);
      const id = crypto.randomUUID();
      const task = { id, ownerId: input.ownerId, prompt: input.prompt, modelId: input.modelId, repository: input.repository, status: "queued", createdAt: Date.now(), attemptCount: 0 };
      await this.storage.put(`task:${id}`, task);
      const queue = await this.storage.get("task-queue") || [];
      queue.push(id);
      await this.storage.put("task-queue", queue);
      return json({ task }, 201);
    }

    if (url.pathname === "/drive/oauth/begin") {
      if (!input.ownerId || !input.state || !Number.isInteger(input.expiresAt) || input.expiresAt <= Date.now()) return json({error:"INVALID_OAUTH_STATE"},400);
      await this.storage.put(`drive-oauth:${input.state}`,{ownerId:input.ownerId,expiresAt:input.expiresAt},{expirationTtl:600});
      return json({ok:true});
    }
    if (url.pathname === "/drive/oauth/consume") {
      const key = `drive-oauth:${input.state}`;
      const record = await this.storage.get(key);
      if (!record || record.expiresAt <= Date.now()) return json({error:"OAUTH_STATE_INVALID"},400);
      await this.storage.delete(key);
      return json({ownerId:record.ownerId});
    }
    if (url.pathname === "/drive/token/set") {
      if (!input.ownerId || typeof input.ciphertext !== "string") return json({error:"INVALID_DRIVE_TOKEN"},400);
      await this.storage.put(`drive-token:${input.ownerId}`,input.ciphertext);
      return json({ok:true});
    }
    if (url.pathname === "/drive/token/get") {
      const ciphertext = await this.storage.get(`drive-token:${input.ownerId}`);
      if (!ciphertext) return json({error:"DRIVE_NOT_CONNECTED"},404);
      return json({ciphertext});
    }
    if (url.pathname === "/drive/token/delete") {
      await this.storage.delete(`drive-token:${input.ownerId}`);
      return json({ok:true});
    }

    if (url.pathname === "/tasks/get") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.ownerId !== input.ownerId) return json({ error: "TASK_NOT_FOUND" }, 404);
      return json({ task });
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
        if (task?.ownerId === input.ownerId) tasks.push(task);
      }
      return json({ tasks });
    }

    if (url.pathname === "/tasks/lease") {
      const leaseMs = Math.min(Math.max(Number(input.leaseMs) || 300000,30000),900000);
      const leased = await this.storage.transaction(async tx => {
        const queue = await tx.get("task-queue") || [];
        for (const id of queue) {
          const task = await tx.get(`task:${id}`);
          if (!task) continue;
          const reclaimable = task.status === "running" && task.leaseExpiresAt && task.leaseExpiresAt <= Date.now();
          if (task.status !== "queued" && !reclaimable) continue;
          if ((task.attemptCount || 0) >= 3) { task.status = "failed"; task.lastErrorCode = "MAX_ATTEMPTS_EXCEEDED"; await tx.put(`task:${id}`,task); continue; }
          const leaseToken = crypto.randomUUID();
          task.status = "running";
          task.attemptCount = (task.attemptCount || 0) + 1;
          task.leaseToken = leaseToken;
          task.leaseExpiresAt = Date.now() + leaseMs;
          task.updatedAt = Date.now();
          await tx.put(`task:${id}`,task);
          return { task, leaseToken };
        }
        return null;
      });
      return json({ leased });
    }

    if (url.pathname === "/tasks/heartbeat") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.status !== "running" || task.leaseToken !== input.leaseToken || task.leaseExpiresAt <= Date.now()) return json({error:"LEASE_INVALID"},409);
      task.leaseExpiresAt = Date.now() + Math.min(Math.max(Number(input.leaseMs)||300000,30000),900000);
      task.updatedAt = Date.now();
      await this.storage.put(`task:${task.id}`,task);
      return json({ok:true,leaseExpiresAt:task.leaseExpiresAt});
    }

    if (url.pathname === "/tasks/complete") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.status !== "running" || task.leaseToken !== input.leaseToken || task.leaseExpiresAt <= Date.now()) return json({error:"LEASE_INVALID"},409);
      if (!["succeeded","failed","paused"].includes(input.status)) return json({error:"TASK_STATUS_INVALID"},400);
      task.status = input.status;
      task.leaseToken = null;
      task.leaseExpiresAt = null;
      task.resultSummary = typeof input.resultSummary === "string" ? input.resultSummary.slice(0,4000) : null;
      task.lastErrorCode = typeof input.errorCode === "string" ? input.errorCode.slice(0,120) : null;
      task.updatedAt = Date.now();
      await this.storage.put(`task:${task.id}`,task);
      return json({task});
    }

    if (url.pathname === "/tasks/resume") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.ownerId !== input.ownerId) return json({error:"TASK_NOT_FOUND"},404);
      if (task.status !== "paused" && task.status !== "failed") return json({error:"TASK_NOT_RESUMABLE"},409);
      task.status = "queued";
      task.attemptCount = 0;
      task.leaseToken = null;
      task.leaseExpiresAt = null;
      task.updatedAt = Date.now();
      await this.storage.put(`task:${task.id}`,task);
      const queue = await this.storage.get("task-queue") || [];
      if (!queue.includes(task.id)) queue.push(task.id);
      await this.storage.put("task-queue",queue);
      return json({task});
    }

    if (url.pathname === "/tasks/pause") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.ownerId !== input.ownerId) return json({error:"TASK_NOT_FOUND"},404);
      if (task.status !== "queued" && task.status !== "running") return json({error:"TASK_NOT_PAUSABLE"},409);
      task.status = "paused";
      task.leaseToken = null;
      task.leaseExpiresAt = null;
      task.updatedAt = Date.now();
      await this.storage.put(`task:${task.id}`,task);
      return json({task});
    }

    if (url.pathname === "/tasks/cancel") {
      const task = await this.storage.get(`task:${input.taskId}`);
      if (!task || task.ownerId !== input.ownerId) return json({ error: "TASK_NOT_FOUND" }, 404);
      if (task.status !== "queued" && task.status !== "paused") return json({ error: "TASK_NOT_CANCELLABLE" }, 409);
      task.status = "cancelled";
      task.updatedAt = Date.now();
      await this.storage.put(`task:${task.id}`, task);
      return json({ task });
    }

    return json({ error: "NOT_FOUND" }, 404);
  }
}
