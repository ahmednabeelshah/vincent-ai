const cors = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "Authorization, Content-Type",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS"
};

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), {
    status,
    headers: { ...cors, "Content-Type": "application/json", "Cache-Control": "no-store" }
  });

async function init(db) {
  await db.batch([
    db.prepare("CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY AUTOINCREMENT, account TEXT NOT NULL CHECK(account IN ('account_1','account_2')), task_id TEXT, status TEXT NOT NULL DEFAULT 'update', message TEXT NOT NULL, artifacts TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"),
    db.prepare("CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, account TEXT NOT NULL CHECK(account IN ('account_1','account_2')), title TEXT NOT NULL, instructions TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','acknowledged','completed','failed')), created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"),
    db.prepare("CREATE INDEX IF NOT EXISTS idx_reports_account_id ON reports(account,id DESC)"),
    db.prepare("CREATE INDEX IF NOT EXISTS idx_tasks_account_status_created ON tasks(account,status,created_at)")
  ]);
}

function identify(request, env) {
  const header = request.headers.get("Authorization") || "";
  const token = header.startsWith("Bearer ") ? header.slice(7) : "";
  if (env.MUSE1_TOKEN && token === env.MUSE1_TOKEN) return "account_1";
  if (env.MUSE2_TOKEN && token === env.MUSE2_TOKEN) return "account_2";
  return null;
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: cors });
    const url = new URL(request.url);
    const path = url.pathname;

    if (path === "/health" && request.method === "GET") {
      return json({ ok: true, service: "muse-chatgpt-bridge", version: "0.3.0" });
    }

    const account = identify(request, env);
    if (!account) return json({ error: "unauthorized" }, 401);
    await init(env.DB);

    if (path === "/v1/report" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch { return json({ error: "invalid_json" }, 400); }
      if (typeof body.message !== "string" || !body.message.trim()) {
        return json({ error: "message_required" }, 400);
      }
      if (body.message.length > 50000) return json({ error: "message_too_large" }, 413);
      const artifacts = Array.isArray(body.artifacts) ? body.artifacts.slice(0, 20) : [];
      const result = await env.DB.prepare(
        "INSERT INTO reports(account,task_id,status,message,artifacts) VALUES(?,?,?,?,?)"
      ).bind(account, body.task_id || null, body.status || "update", body.message, JSON.stringify(artifacts)).run();
      return json({ ok: true, id: result.meta.last_row_id, account }, 201);
    }

    if (path === "/v1/tasks" && request.method === "POST") {
      let body;
      try { body = await request.json(); } catch { return json({ error: "invalid_json" }, 400); }
      if (typeof body.title !== "string" || !body.title.trim()) return json({ error: "title_required" }, 400);
      if (typeof body.instructions !== "string" || !body.instructions.trim()) return json({ error: "instructions_required" }, 400);
      if (body.title.length > 200 || body.instructions.length > 20000) return json({ error: "task_too_large" }, 413);
      const pending = await env.DB.prepare("SELECT COUNT(*) AS count FROM tasks WHERE account=? AND status='pending'").bind(account).first();
      if ((pending?.count || 0) >= 10) return json({ error: "pending_task_limit", limit: 10 }, 429);
      const id = typeof body.id === "string" && /^[a-zA-Z0-9._-]{8,100}$/.test(body.id) ? body.id : crypto.randomUUID();
      try {
        await env.DB.prepare("INSERT INTO tasks(id,account,title,instructions,status) VALUES(?,?,?,?, 'pending')")
          .bind(id, account, body.title.trim(), body.instructions.trim()).run();
      } catch (error) {
        return json({ error: "task_create_failed", detail: String(error).slice(0, 200) }, 409);
      }
      return json({ ok: true, id, account, status: "pending" }, 201);
    }

    if (path === "/v1/reports" && request.method === "GET") {
      const limit = Math.min(Math.max(Number(url.searchParams.get("limit") || 20), 1), 50);
      const result = await env.DB.prepare(
        "SELECT id,task_id,status,message,artifacts,created_at FROM reports WHERE account=? ORDER BY id DESC LIMIT ?"
      ).bind(account, limit).all();
      return json({ account, reports: result.results });
    }

    if (path === "/v1/tasks" && request.method === "GET") {
      const result = await env.DB.prepare(
        "SELECT id,title,instructions,created_at FROM tasks WHERE account=? AND status='pending' ORDER BY created_at ASC LIMIT 50"
      ).bind(account).all();
      return json({ account, tasks: result.results });
    }

    const taskMatch = path.match(/^\/v1\/tasks\/([^/]+)\/(ack|status)$/);
    if (taskMatch && request.method === "POST") {
      const [, id, action] = taskMatch;
      if (action === "ack") {
        const result = await env.DB.prepare(
          "UPDATE tasks SET status='acknowledged',updated_at=CURRENT_TIMESTAMP WHERE id=? AND account=? AND status='pending'"
        ).bind(id, account).run();
        return json({ ok: true, changes: result.meta.changes });
      }
      let body;
      try { body = await request.json(); } catch { return json({ error: "invalid_json" }, 400); }
      if (!["completed", "failed"].includes(body.status)) return json({ error: "invalid_status" }, 400);
      const result = await env.DB.prepare(
        "UPDATE tasks SET status=?,updated_at=CURRENT_TIMESTAMP WHERE id=? AND account=? AND status IN ('pending','acknowledged')"
      ).bind(body.status, id, account).run();
      return json({ ok: true, changes: result.meta.changes });
    }

    return json({ error: "not_found" }, 404);
  }
};
