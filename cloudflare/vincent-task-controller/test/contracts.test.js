import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { CLAIM_SQL, canVerify, scopeFor } from "../src/contracts.js";

const schema = fs.readFileSync(new URL("../schema.sql", import.meta.url), "utf8");
function fixture() {
  const db = new DatabaseSync(":memory:");
  db.exec(schema);
  const stamp = "2026-12-19T00:00:00.000Z";
  const agents = [
    ["coordinator","Coordinator","coordinator",["tasks:assign","tasks:read","tasks:verify","instructions:read"]],
    ["claude","Claude","worker",["tasks:read","tasks:claim","tasks:progress","tasks:complete","tasks:verify","instructions:read"]],
    ["gemini","Gemini","worker",["tasks:read","tasks:claim","tasks:progress","tasks:complete","tasks:verify","instructions:read"]],
    ["chatgpt_free","Free ChatGPT","worker",["tasks:read","tasks:claim","tasks:progress","tasks:complete","tasks:verify","instructions:read"]],
    ["muse","Muse","worker",["tasks:read","tasks:claim","tasks:progress","tasks:complete","tasks:verify","instructions:read"]]
  ];
  for (const a of agents) db.prepare("INSERT INTO agents(agent_id,display_name,role,token_sha256,scopes_json,instructions,enabled,created_at) VALUES(?,?,?,?,?,?,1,?)").run(a[0],a[1],a[2],a[0].padEnd(64,"0"),JSON.stringify(a[3]),"test instructions",stamp);
  return db;
}
function addTask(db,id,dedupe,status="queued") {
  db.prepare("INSERT INTO tasks(id,title,created_by,status,priority,dedupe_key,created_at,updated_at) VALUES(?,?,? ,?,3,?,?,?)").run(id,"Task "+id,"coordinator",status,dedupe,"2026-12-19T00:00:00.000Z","2026-12-19T00:00:00.000Z");
}
test("D1 schema creates the full coordination data model",()=> {
  const db=fixture();
  const names=db.prepare("SELECT name FROM sqlite_master WHERE type='table'").all().map(x=>x.name);
  for (const name of ["agents","tasks","task_dependencies","task_events","handoffs"]) assert.ok(names.includes(name));
  db.close();
});
test("unique dedupe key prevents duplicate task creation",()=> {
  const db=fixture(); addTask(db,"00000000-0000-4000-8000-000000000001","same-key");
  const r=db.prepare("INSERT INTO tasks(id,title,created_by,status,priority,dedupe_key,created_at,updated_at) VALUES(?,?,?,'queued',3,?,?,?) ON CONFLICT(dedupe_key) DO NOTHING").run("00000000-0000-4000-8000-000000000002","duplicate","coordinator","same-key","now","now");
  assert.equal(r.changes,0);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM tasks WHERE dedupe_key='same-key'").get().n,1);
  db.close();
});
test("atomic claim SQL admits no more than five active tasks",()=> {
  const db=fixture();
  for(let i=1;i<=6;i++) addTask(db,"00000000-0000-4000-8000-"+String(i).padStart(12,"0"),"dedupe-"+i);
  const claim=db.prepare(CLAIM_SQL);
  let successes=0;
  for(let i=1;i<=6;i++) {
    const id="00000000-0000-4000-8000-"+String(i).padStart(12,"0");
    successes+=claim.all("claude","claim-"+i,"now",id,"claude").length;
  }
  assert.equal(successes,5);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM tasks WHERE status='claimed'").get().n,5);
  db.close();
});
test("dependency cannot be claimed until parent is verified",()=> {
  const db=fixture();
  const parent="10000000-0000-4000-8000-000000000001",child="10000000-0000-4000-8000-000000000002";
  addTask(db,parent,"parent"); addTask(db,child,"child","blocked");
  db.prepare("INSERT INTO task_dependencies(task_id,depends_on_task_id) VALUES(?,?)").run(child,parent);
  const claim=db.prepare(CLAIM_SQL);
  assert.equal(claim.all("claude","child-claim-1","now",child,"claude").length,0);
  db.prepare("UPDATE tasks SET status='verified' WHERE id=?").run(parent);
  db.prepare("UPDATE tasks SET status='queued' WHERE status='blocked' AND NOT EXISTS(SELECT 1 FROM task_dependencies d JOIN tasks p ON p.id=d.depends_on_task_id WHERE d.task_id=tasks.id AND p.status<>'verified')").run();
  assert.equal(claim.all("claude","child-claim-2","now",child,"claude").length,1);
  db.close();
});
test("verifier must differ from completing agent",()=> {
  assert.equal(canVerify("claude","claude"),false);
  assert.equal(canVerify("claude","gemini"),true);
});
test("tool scopes separate coordinator assignment from worker execution",()=> {
  assert.equal(scopeFor.task_assign,"tasks:assign");
  assert.equal(scopeFor.task_claim,"tasks:claim");
  assert.equal(scopeFor.task_verify,"tasks:verify");
  assert.notEqual(scopeFor.task_assign,scopeFor.task_claim);
});
test("automatic handoff and audit event tables are persistent",()=> {
  const db=fixture();
  db.prepare("INSERT INTO tasks(id,title,created_by,status,priority,dedupe_key,created_at,updated_at) VALUES(?,?,?,'queued',3,?,?,?)").run("20000000-0000-4000-8000-000000000001","Handoff","coordinator","handoff-test","now","now");
  db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) VALUES(?,?,?,?,?,?)").run("event-1","20000000-0000-4000-8000-000000000001","coordinator","assigned","{}","now");
  db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) VALUES(?,?,?,?,?,?,?)").run("handoff-1","20000000-0000-4000-8000-000000000001","coordinator","claude","assignment","assigned","now");
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM task_events").get().n,1);
  assert.equal(db.prepare("SELECT COUNT(*) AS n FROM handoffs").get().n,1);
  db.close();
});
test("plaintext bearer tokens are not part of the D1 agent schema",()=> {
  assert.match(schema,/token_sha256 TEXT NOT NULL UNIQUE/);
  assert.doesNotMatch(schema,/api_key TEXT|bearer_token TEXT|plaintext_token/i);
});

test("MCP initialize is public but protected tool discovery remains authenticated",()=> {
  const source=fs.readFileSync(new URL("../src/index.js",import.meta.url),"utf8");
  const init=source.indexOf('message.method==="initialize" && Object.hasOwn(message,"id")');
  const auth=source.indexOf("authenticate(request,env.DB,env)",init);
  const denial=source.indexOf('if (!agent) { const metadata=',auth);
  assert.ok(init>=0 && auth>init && denial>auth);
});
test("external smoke workflow uses a browser-like user agent and checks MCP initialize",()=> {
  const workflow=fs.readFileSync(new URL("../../../.github/workflows/vincent-task-controller.yml",import.meta.url),"utf8");
  assert.match(workflow,/VincentTaskControllerHealth/);
  assert.match(workflow,/method":"initialize/);
  assert.match(workflow,/unauthenticated tool denial/);
});
test("GitHub fallback documents its separation from the D1 ledger",()=> {
  const fallback=fs.readFileSync(new URL("../../../docs/VINCENT_TASK_CONTROLLER_GITHUB_FALLBACK.md",import.meta.url),"utf8");
  assert.match(fallback,/does not silently sync with the D1 task ledger/);
  assert.match(fallback,/avoid assigning more than five active tasks across both queues combined/);
});

test("Auth0 validation binds issuer, subject, audience, client identity and token scopes",()=> {
  const source=fs.readFileSync(new URL("../src/index.js",import.meta.url),"utf8");
  assert.match(source,/p\.iss!==issuer \|\| p\.sub!==subject/);
  assert.match(source,/p\.aud===audience/);
  assert.match(source,/clients\[clientId\]/);
  assert.match(source,/agent\.token_scopes=tokenScopes/);
  assert.match(source,/env\.AUTH0_TASK_AUDIENCE \|\| env\.AUTH0_TASK_CLIENTS/);
  assert.match(source,/agent\.token_scopes\.includes\(scope\)/);
});
test("Auth0 protected-resource metadata advertises the separate Task Controller audience",()=> {
  const source=fs.readFileSync(new URL("../src/index.js",import.meta.url),"utf8");
  assert.match(source,/oauth-protected-resource/);
  assert.match(source,/resource:env\.AUTH0_TASK_AUDIENCE/);
  assert.match(source,/authorization_servers:\[env\.AUTH0_ISSUER\]/);
  assert.match(source,/Bearer resource_metadata=/);
});
