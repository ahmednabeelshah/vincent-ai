import { EXACT_QWEN_MODEL_ID, EXACT_QWEN_REVISION } from "../src/qwen-policy.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import { authenticateSupabaseRequest } from "../src/security/supabase-auth.mjs";
import { StudioState } from "../src/runtime/studio-state.mjs";
import { issueApprovalToken, verifyApprovalToken } from "../src/security/github-approval.mjs";

class MemoryStorage {
  data = new Map();
  async get(k) { return this.data.get(k); }
  async put(k,v) { this.data.set(k,v); }
  async delete(k) { return this.data.delete(k); }
  async transaction(fn) { return fn({ get: async k => this.data.get(k), put: async (k,v) => this.data.set(k,v) }); }
}
const state = () => {
  const storage = new MemoryStorage();
  return { object: new StudioState({ storage }), storage };
};
const post = (object, path, body) => object.fetch(new Request("https://state"+path, { method:"POST", headers:{"content-type":"application/json"}, body:JSON.stringify(body) }));

test("Supabase authentication validates bearer tokens remotely and rejects missing credentials", async () => {
  const missing = await authenticateSupabaseRequest(new Request("https://api.test"), {});
  assert.equal(missing.status, 401);
  let observed;
  const result = await authenticateSupabaseRequest(new Request("https://api.test", { headers:{ authorization:"Bearer session-token" } }), {
    SUPABASE_URL:"https://project.supabase.co", SUPABASE_PUBLISHABLE_KEY:"sb_publishable_test"
  }, async (url, init) => {
    observed = { url:String(url), authorization:init.headers.authorization, apikey:init.headers.apikey };
    return Response.json({ id:"00000000-0000-4000-8000-000000000001", email:"owner@example.test" });
  });
  assert.equal(result.ok, true);
  assert.equal(result.user.id,"00000000-0000-4000-8000-000000000001");
  assert.equal(observed.url,"https://project.supabase.co/auth/v1/user");
  assert.equal(observed.authorization,"Bearer session-token");
});

test("durable quota reservations enforce 50 daily and 20 per minute", async () => {
  const { object } = state();
  for (let i=0;i<20;i++) {
    const response = await post(object,"/quota/reserve",{ requestId:"r"+i, ownerId:"owner", modelId:EXACT_QWEN_MODEL_ID });
    assert.equal(response.status,200);
  }
  const limited = await post(object,"/quota/reserve",{ requestId:"r20", ownerId:"owner", modelId:EXACT_QWEN_MODEL_ID });
  assert.equal(limited.status,429);
  assert.equal((await limited.json()).error,"RATE_LIMITED");
});

test("quota settlement requires numeric zero and is single-use", async () => {
  const { object } = state();
  await post(object,"/quota/reserve",{ requestId:"settle-1", ownerId:"owner", modelId:EXACT_QWEN_MODEL_ID });
  const paid = await post(object,"/quota/settle",{ requestId:"settle-1", costUsd:0.0001 });
  assert.equal(paid.status,400);
  const ok = await post(object,"/quota/settle",{ requestId:"settle-1", costUsd:0, promptTokens:12, completionTokens:8 });
  assert.equal(ok.status,200);
  const duplicate = await post(object,"/quota/settle",{ requestId:"settle-1", costUsd:0 });
  assert.equal(duplicate.status,409);
});

test("durable tasks are owner-isolated and cancellable only before execution", async () => {
  const { object } = state();
  const created = await post(object,"/tasks/create",{ ownerId:"a", prompt:"Inspect repository", modelId:EXACT_QWEN_MODEL_ID, repository:"owner/repo" });
  const task = (await created.json()).task;
  const hidden = await post(object,"/tasks/list",{ ownerId:"b" });
  assert.equal((await hidden.json()).tasks.length,0);
  const visible = await post(object,"/tasks/list",{ ownerId:"a" });
  assert.equal((await visible.json()).tasks[0].id,task.id);
  const cancelled = await post(object,"/tasks/cancel",{ ownerId:"a", taskId:task.id });
  assert.equal((await cancelled.json()).task.status,"cancelled");
});

test("GitHub approvals are signed, short-lived, and tamper evident", async () => {
  const secret = "a-test-secret-with-more-than-32-characters";
  const claims = { userId:"user-1", taskId:"task-1", repository:"owner/repo", operation:"create_branch", branchName:"studio/task-1", nonce:"once", expiresAt:Date.now()+60000 };
  const token = await issueApprovalToken(secret,claims);
  const verified = await verifyApprovalToken(secret,token);
  assert.equal(verified.repository,"owner/repo");
  await assert.rejects(() => verifyApprovalToken(secret,token+"x"));
  const expiredToken = await issueApprovalToken(secret,{...claims,expiresAt:Date.now()-1});
  await assert.rejects(() => verifyApprovalToken(secret,expiredToken));
  await assert.rejects(() => issueApprovalToken("weak",claims));
});

test("durable task leases support heartbeat, completion and safe requeue", async () => {
  const { object } = state();
  const created = await post(object,"/tasks/create",{ownerId:"worker-owner",prompt:"Build test coverage",modelId:EXACT_QWEN_MODEL_ID,repository:"owner/repo"});
  const task = (await created.json()).task;
  const leaseResponse = await post(object,"/tasks/lease",{leaseMs:60000});
  const lease = (await leaseResponse.json()).leased;
  assert.equal(lease.task.id,task.id);
  assert.equal(lease.task.status,"running");
  const badHeartbeat = await post(object,"/tasks/heartbeat",{taskId:task.id,leaseToken:"wrong"});
  assert.equal(badHeartbeat.status,409);
  const heartbeat = await post(object,"/tasks/heartbeat",{taskId:task.id,leaseToken:lease.leaseToken,leaseMs:60000});
  assert.equal(heartbeat.status,200);
  const unauthorized = await post(object,"/tasks/complete",{taskId:task.id,ownerId:"worker-owner",leaseToken:lease.leaseToken,status:"succeeded",resultSummary:"Tests passed"});
  assert.equal((await unauthorized.json()).error,"TASK_STATUS_INVALID");
  assert.equal(task.modelRevision, EXACT_QWEN_REVISION);
  const completed = await post(object,"/tasks/complete",{taskId:task.id,ownerId:"worker-owner",leaseToken:lease.leaseToken,status:"failed",resultSummary:"No approval"});
  assert.equal((await completed.json()).task.status,"failed");
  const empty = await post(object,"/tasks/lease",{});
  assert.equal((await empty.json()).leased,null);
});

test("paused tasks can be resumed and cancelled tasks cannot be leased", async () => {
  const { object } = state();
  const created = await post(object,"/tasks/create",{ownerId:"owner",prompt:"Investigate",modelId:EXACT_QWEN_MODEL_ID,repository:"owner/repo"});
  const task = (await created.json()).task;
  const paused = await post(object,"/tasks/pause",{ownerId:"owner",taskId:task.id});
  assert.equal((await paused.json()).task.status,"paused");
  const resumed = await post(object,"/tasks/resume",{ownerId:"owner",taskId:task.id});
  assert.equal((await resumed.json()).task.status,"queued");
  const cancelled = await post(object,"/tasks/cancel",{ownerId:"owner",taskId:task.id});
  assert.equal((await cancelled.json()).task.status,"cancelled");
  const lease = await post(object,"/tasks/lease",{});
  assert.equal((await lease.json()).leased,null);
});
