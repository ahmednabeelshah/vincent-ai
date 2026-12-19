import { CLAIM_SQL, canVerify, scopeFor } from "./contracts.js";
const VERSION = "1.0.0";
const MAX_ACTIVE = 5;
const DEFAULT_PROTOCOL = "2025-11-25";
const now = () => new Date().toISOString();
const uuid = () => crypto.randomUUID();
const json = (body, status = 200, headers = {}) => new Response(JSON.stringify(body), {status, headers: {"content-type":"application/json; charset=utf-8","cache-control":"no-store",...headers}});
const text = (value) => ({content:[{type:"text",text:JSON.stringify(value)}]});
const fail = (message) => ({isError:true,content:[{type:"text",text:message}]});
const tools = [
 {name:"vincent_instructions",description:"Return the complete operating instructions for the authenticated Vincent agent. Run this first; one short command retrieves the full instructions.",inputSchema:{type:"object",properties:{},additionalProperties:false}},
 {name:"task_assign",description:"Coordinator only: create a task with idempotency/deduplication and optional dependencies. Dependencies unlock only after independent verification.",inputSchema:{type:"object",properties:{title:{type:"string",minLength:1,maxLength:240},description:{type:"string",maxLength:12000},assigned_to:{type:"string",enum:["claude","gemini","chatgpt_free","muse"]},priority:{type:"integer",minimum:1,maximum:5},dedupe_key:{type:"string",minLength:8,maxLength:160},dependencies:{type:"array",items:{type:"string"},maxItems:20}},required:["title","dedupe_key"],additionalProperties:false}},
 {name:"task_list",description:"List tasks visible to the authenticated agent, including state, assignment and dependency status.",inputSchema:{type:"object",properties:{status:{type:"string",enum:["blocked","queued","claimed","completed","verified","rejected"]},limit:{type:"integer",minimum:1,maximum:100}},additionalProperties:false}},
 {name:"task_get",description:"Retrieve a task, its dependencies, events and automatic handoff history.",inputSchema:{type:"object",properties:{task_id:{type:"string",minLength:36,maxLength:36}},required:["task_id"],additionalProperties:false}},
 {name:"task_claim",description:"Atomically claim an eligible task. Enforces assignment, verified dependencies, duplicate prevention and a global five-active-task limit. Returns a claim_token required for progress/completion.",inputSchema:{type:"object",properties:{task_id:{type:"string",minLength:36,maxLength:36}},required:["task_id"],additionalProperties:false}},
 {name:"task_progress",description:"Append a progress update for a task claimed by this agent.",inputSchema:{type:"object",properties:{task_id:{type:"string"},progress:{type:"string",minLength:1,maxLength:4000}},required:["task_id","progress"],additionalProperties:false}},
 {name:"task_complete",description:"Complete a claimed task and create an automatic handoff record for independent verification.",inputSchema:{type:"object",properties:{task_id:{type:"string"},claim_token:{type:"string"},summary:{type:"string",minLength:1,maxLength:8000}},required:["task_id","claim_token","summary"],additionalProperties:false}},
 {name:"task_verify",description:"Independently verify or reject a completed task. The verifier cannot be the agent that completed it. Successful verification unlocks dependent tasks.",inputSchema:{type:"object",properties:{task_id:{type:"string"},decision:{type:"string",enum:["verified","rejected"]},summary:{type:"string",minLength:1,maxLength:8000}},required:["task_id","decision","summary"],additionalProperties:false}}
];
const has = (agent, scope) => JSON.parse(agent.scopes_json).includes(scope) && (!Array.isArray(agent.token_scopes) || agent.token_scopes.includes(scope));
const hashToken = async (token) => Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(token))),b=>b.toString(16).padStart(2,"0")).join("");
const b64url = (value) => {
 if (typeof value !== "string" || !/^[A-Za-z0-9_-]+$/.test(value) || value.length % 4 === 1) throw new Error("invalid base64url");
 const raw = atob(value.replace(/-/g,"+").replace(/_/g,"/"));
 return Uint8Array.from(raw,c=>c.charCodeAt(0));
};
const jwtPart = (value) => {
 const parsed = JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(b64url(value)));
 if (!validObject(parsed)) throw new Error("invalid JWT part");
 return parsed;
};
let jwksCache = null;
async function authenticateAuth0(header, db, env) {
 try {
  const issuer=env.AUTH0_ISSUER, subject=env.AUTH0_ALLOWED_SUB, audience=env.AUTH0_TASK_AUDIENCE;
  if (typeof issuer!=="string" || !issuer.endsWith("/") || typeof subject!=="string" || !subject || typeof audience!=="string" || !audience) return null;
  let clients;
  try { clients=JSON.parse(env.AUTH0_TASK_CLIENTS || "null"); } catch { return null; }
  if (!validObject(clients) || Object.keys(clients).length<1 || Object.keys(clients).length>20) return null;
  const match=/^Bearer ([A-Za-z0-9_.-]{1,16000})$/.exec(header || "");
  if (!match) return null;
  const parts=match[1].split(".");
  if (parts.length!==3) return null;
  const [encodedHeader,encodedPayload,encodedSignature]=parts;
  const h=jwtPart(encodedHeader), p=jwtPart(encodedPayload), nowSeconds=Math.floor(Date.now()/1000);
  if (h.alg!=="RS256" || typeof h.kid!=="string" || !h.kid || h.kid.length>256 ||
      h.crit!==undefined || h.b64!==undefined || h.jku!==undefined || h.jwk!==undefined || h.x5u!==undefined) return null;
  if (p.iss!==issuer || p.sub!==subject) return null;
  const clientId=p.azp ?? p.client_id;
  if (typeof clientId!=="string" || typeof clients[clientId]!=="string" ||
      (p.azp!==undefined && p.client_id!==undefined && p.azp!==p.client_id)) return null;
  if (!(p.aud===audience || Array.isArray(p.aud) && p.aud.every(x=>typeof x==="string") && p.aud.includes(audience))) return null;
  if (!Number.isSafeInteger(p.exp) || p.exp<=nowSeconds || !Number.isSafeInteger(p.iat) ||
      p.iat>nowSeconds || p.iat>=p.exp || (p.nbf!==undefined && (!Number.isSafeInteger(p.nbf) || p.nbf>nowSeconds))) return null;
  if (typeof p.scope!=="string" || p.scope.length>4096) return null;
  const tokenScopes=[...new Set(p.scope.split(/\s+/).filter(Boolean))];
  if (tokenScopes.length>64) return null;
  const select=keys=>keys.filter(k=>k.kid===h.kid && k.kty==="RSA" && (k.alg===undefined || k.alg==="RS256") && (k.use===undefined || k.use==="sig"));
  if (!jwksCache || jwksCache.issuer!==issuer || jwksCache.until<=Date.now() || select(jwksCache.keys).length!==1) {
   const response=await fetch(issuer+".well-known/jwks.json",{redirect:"error",signal:AbortSignal.timeout(5000)});
   if (!response.ok) { await response.body?.cancel(); return null; }
   const raw=await response.text();
   if (raw.length>65536) return null;
   const jwks=JSON.parse(raw);
   if (!Array.isArray(jwks.keys) || jwks.keys.length>64) return null;
   jwksCache={issuer,until:Date.now()+300000,keys:jwks.keys};
  }
  const keys=select(jwksCache.keys);
  if (keys.length!==1 || b64url(keys[0].n).length<256) return null;
  const key=await crypto.subtle.importKey("jwk",{kty:"RSA",n:keys[0].n,e:keys[0].e,alg:"RS256",ext:true},{name:"RSASSA-PKCS1-v1_5",hash:"SHA-256"},false,["verify"]);
  const verified=await crypto.subtle.verify("RSASSA-PKCS1-v1_5",key,b64url(encodedSignature),new TextEncoder().encode(encodedHeader+"."+encodedPayload));
  if (!verified) return null;
  const agentId=clients[clientId];
  const agent=await db.prepare("SELECT agent_id,display_name,role,scopes_json,instructions FROM agents WHERE agent_id=? AND enabled=1").bind(agentId).first();
  if (!agent) return null;
  agent.token_scopes=tokenScopes;
  return agent;
 } catch { return null; }
}
const parseBody = async (request) => {
 const raw = await request.text();
 if (raw.length > 65536) throw new Error("Request too large");
 return JSON.parse(raw);
};
const validObject = (v) => v && typeof v === "object" && !Array.isArray(v);
async function authenticate(request, db, env) {
 const header=request.headers.get("authorization") || "";
 // Once Auth0 is configured, it is the only accepted authentication mode.
 if (env.AUTH0_TASK_AUDIENCE || env.AUTH0_TASK_CLIENTS) return authenticateAuth0(header,db,env);
 const match=/^Bearer (vct_[a-f0-9]{64})$/.exec(header);
 if (!match) return null;
 const digest=await hashToken(match[1]);
 return db.prepare("SELECT agent_id,display_name,role,scopes_json,instructions FROM agents WHERE token_sha256=? AND enabled=1").bind(digest).first();
}
async function event(db, taskId, actor, type, detail = {}) {
 await db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) VALUES(?,?,?,?,?,?)").bind(uuid(),taskId,actor,type,JSON.stringify(detail),now()).run();
}
async function visibleTask(db, agent, taskId) {
 const task = await db.prepare("SELECT * FROM tasks WHERE id=?").bind(taskId).first();
 if (!task) return null;
 if (agent.role !== "coordinator" && task.assigned_to !== agent.agent_id && task.claimed_by !== agent.agent_id && task.created_by !== agent.agent_id && !(task.assigned_to === null && ["queued","blocked","rejected"].includes(task.status))) return null;
 return task;
}
async function callTool(name, args, agent, db) {
 if (!validObject(args)) return fail("Invalid tool arguments.");
 const scope = scopeFor[name];
 if (!scope || !has(agent,scope)) return fail("Permission denied for this tool.");
 if (name === "vincent_instructions") {
  return text({agent_id:agent.agent_id,display_name:agent.display_name,role:agent.role,instructions:agent.instructions,operating_rules:{claim_limit:MAX_ACTIVE,independent_verification:true,dependencies_require_verified:true,automatic_handoffs:true}});
 }
 if (name === "task_assign") {
  if (agent.role !== "coordinator") return fail("Coordinator identity required.");
  const {title,dedupe_key,description="",assigned_to=null,priority=3,dependencies=[]}=args;
  if (typeof title!=="string" || !title.trim() || title.length>240 || typeof dedupe_key!=="string" || dedupe_key.length<8 || dedupe_key.length>160 || typeof description!=="string" || description.length>12000 || !Number.isInteger(priority) || priority<1 || priority>5 || !Array.isArray(dependencies) || dependencies.length>20 || new Set(dependencies).size!==dependencies.length) return fail("Invalid task fields.");
  if (assigned_to !== null) {
   const target=await db.prepare("SELECT agent_id FROM agents WHERE agent_id=? AND role='worker' AND enabled=1").bind(assigned_to).first();
   if (!target) return fail("Unknown or disabled worker agent.");
  }
  if (dependencies.some(x=>typeof x!=="string" || x.length!==36)) return fail("Invalid dependency IDs.");
  if (dependencies.length) {
   const marks=dependencies.map(()=>"?").join(",");
   const rows=await db.prepare("SELECT id,status FROM tasks WHERE id IN ("+marks+")").bind(...dependencies).all();
   if ((rows.results||[]).length!==dependencies.length) return fail("A dependency does not exist.");
  }
  const deps=dependencies.length?await db.prepare("SELECT COUNT(*) AS n FROM tasks WHERE id IN ("+dependencies.map(()=>"?").join(",")+") AND status='verified'").bind(...dependencies).first():{n:0};
  const taskId=uuid(), stamp=now(), status=dependencies.length && deps.n!==dependencies.length?"blocked":"queued";
  const batch=[db.prepare("INSERT INTO tasks(id,title,description,created_by,assigned_to,status,priority,dedupe_key,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(dedupe_key) DO NOTHING").bind(taskId,title.trim(),description,agent.agent_id,assigned_to,status,priority,dedupe_key,stamp,stamp)];
  for (const dep of dependencies) batch.push(db.prepare("INSERT INTO task_dependencies(task_id,depends_on_task_id) SELECT ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND created_by=? AND created_at=?)").bind(taskId,dep,taskId,agent.agent_id,stamp));
  batch.push(db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) SELECT ?,?,?,?, ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND created_by=? AND created_at=?)").bind(uuid(),taskId,agent.agent_id,"assigned",JSON.stringify({assigned_to,dependencies}),stamp,taskId,agent.agent_id,stamp));
  batch.push(db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) SELECT ?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND created_by=? AND created_at=?)").bind(uuid(),taskId,agent.agent_id,assigned_to,"assignment","Task assigned; dependencies="+dependencies.length,stamp,taskId,agent.agent_id,stamp));
  await db.batch(batch);
  const created=await db.prepare("SELECT * FROM tasks WHERE id=?").bind(taskId).first();
  if (!created) {
   const existing=await db.prepare("SELECT * FROM tasks WHERE dedupe_key=?").bind(dedupe_key).first();
   return text({duplicate:true,task:existing});
  }
  return text({duplicate:false,task:created});
 }
 if (name === "task_list") {
  const limit=Number.isInteger(args.limit)?Math.min(100,Math.max(1,args.limit)):50;
  const status=args.status;
  let sql="SELECT id,title,assigned_to,status,priority,created_by,updated_at FROM tasks";
  const params=[];
  if (agent.role!=="coordinator") { sql+=" WHERE (assigned_to=? OR claimed_by=? OR (assigned_to IS NULL AND status IN ('queued','blocked')) OR created_by=?)";params.push(agent.agent_id,agent.agent_id,agent.agent_id); }
  if (status) {sql+=(params.length?" AND ":" WHERE ")+"status=?";params.push(status);}
  sql+=" ORDER BY priority ASC,created_at ASC LIMIT ?";
  params.push(limit);
  const rows=await db.prepare(sql).bind(...params).all();
  return text({tasks:rows.results||[]});
 }
 if (name === "task_get") {
  if (typeof args.task_id!=="string" || args.task_id.length!==36) return fail("Invalid task ID.");
  const task=await visibleTask(db,agent,args.task_id);
  if (!task) return fail("Task not found or not visible to this agent.");
  const [deps,events,handoffs]=await Promise.all([
   db.prepare("SELECT d.depends_on_task_id AS task_id,t.title,t.status FROM task_dependencies d JOIN tasks t ON t.id=d.depends_on_task_id WHERE d.task_id=?").bind(task.id).all(),
   db.prepare("SELECT actor_id,event_type,detail_json,created_at FROM task_events WHERE task_id=? ORDER BY created_at,event_id").bind(task.id).all(),
   db.prepare("SELECT from_agent,to_agent,handoff_type,summary,created_at FROM handoffs WHERE task_id=? ORDER BY created_at,handoff_id").bind(task.id).all()
  ]);
  return text({task,dependencies:deps.results||[],events:events.results||[],handoffs:handoffs.results||[]});
 }
 if (name === "task_claim") {
  if (typeof args.task_id!=="string" || args.task_id.length!==36) return fail("Invalid task ID.");
  const taskId=args.task_id;
  const token=uuid(),stamp=now();
  const batch=[
   db.prepare(CLAIM_SQL),
   db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) SELECT ?,?,?,?, ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND claimed_by=? AND claim_token=?)").bind(uuid(),taskId,agent.agent_id,"claimed",JSON.stringify({claim_limit:MAX_ACTIVE}),stamp,taskId,agent.agent_id,token),
   db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) SELECT ?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND claimed_by=? AND claim_token=?)").bind(uuid(),taskId,agent.agent_id,agent.agent_id,"claim","Task atomically claimed",stamp,taskId,agent.agent_id,token)
  ];
  const results=await db.batch(batch);
  const claimed=results?.[0]?.results?.[0];
  if (!claimed) return fail("Claim refused: task unavailable, assigned elsewhere, dependencies incomplete, already claimed, or five-task capacity reached.");
  return text({task:claimed,claim_token:token});
 }
 if (name === "task_progress") {
  if (typeof args.task_id!=="string" || typeof args.progress!=="string" || !args.progress.trim() || args.progress.length>4000) return fail("Invalid progress update.");
  const stamp=now();
  const results=await db.batch([
   db.prepare("UPDATE tasks SET progress=?,updated_at=? WHERE id=? AND status='claimed' AND claimed_by=? RETURNING id,status,progress,updated_at").bind(args.progress,stamp,args.task_id,agent.agent_id),
   db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) SELECT ?,?,?,?, ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status='claimed' AND claimed_by=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,"progress",JSON.stringify({progress:args.progress}),stamp,args.task_id,agent.agent_id,stamp),
   db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) SELECT ?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status='claimed' AND claimed_by=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,"coordinator","progress",args.progress.slice(0,1000),stamp,args.task_id,agent.agent_id,stamp)
  ]);
  const updated=results?.[0]?.results?.[0];
  if (!updated) return fail("Task is not currently claimed by this agent.");
  return text({task:updated,handoff_created:true});
 }
 if (name === "task_complete") {
  if (typeof args.task_id!=="string" || typeof args.claim_token!=="string" || typeof args.summary!=="string" || !args.summary.trim() || args.summary.length>8000) return fail("Invalid completion payload.");
  const stamp=now();
  const batch=[
   db.prepare("UPDATE tasks SET status='completed',progress=?,updated_at=? WHERE id=? AND status='claimed' AND claimed_by=? AND claim_token=? RETURNING id,status,claimed_by,updated_at").bind(args.summary,stamp,args.task_id,agent.agent_id,args.claim_token),
   db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) SELECT ?,?,?,?, ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status='completed' AND claimed_by=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,"completed",JSON.stringify({summary:args.summary}),stamp,args.task_id,agent.agent_id,stamp),
   db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) SELECT ?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status='completed' AND claimed_by=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,"coordinator","verification_requested",args.summary.slice(0,1000),stamp,args.task_id,agent.agent_id,stamp)
  ];
  const results=await db.batch(batch);
  const completed=results?.[0]?.results?.[0];
  if (!completed) return fail("Completion refused: claim ownership or claim token is invalid.");
  return text({task:completed,verification:"pending",handoff_created:true});
 }
 if (name === "task_verify") {
  if (typeof args.task_id!=="string" || !["verified","rejected"].includes(args.decision) || typeof args.summary!=="string" || !args.summary.trim() || args.summary.length>8000) return fail("Invalid verification payload.");
  const stamp=now();
  const completed=await db.prepare("SELECT id,claimed_by,created_by FROM tasks WHERE id=? AND status='completed'").bind(args.task_id).first();
  if (!completed) return fail("Only completed tasks can be verified.");
  if (!canVerify(completed.claimed_by,agent.agent_id)) return fail("Independent verification required: the completing agent cannot verify this task.");
  const batch=[
   db.prepare("UPDATE tasks SET status=?,progress=?,updated_at=? WHERE id=? AND status='completed' AND claimed_by<>? RETURNING id,status,claimed_by,updated_at").bind(args.decision,args.summary,stamp,args.task_id,agent.agent_id),
   db.prepare("INSERT INTO task_events(event_id,task_id,actor_id,event_type,detail_json,created_at) SELECT ?,?,?,?, ?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,"verification",JSON.stringify({decision:args.decision,summary:args.summary}),stamp,args.task_id,args.decision,stamp),
   db.prepare("INSERT INTO handoffs(handoff_id,task_id,from_agent,to_agent,handoff_type,summary,created_at) SELECT ?,?,?,?,?,?,? WHERE EXISTS(SELECT 1 FROM tasks WHERE id=? AND status=? AND updated_at=?)").bind(uuid(),args.task_id,agent.agent_id,completed.claimed_by,"verification_result",args.summary.slice(0,1000),stamp,args.task_id,args.decision,stamp),
   db.prepare("UPDATE tasks SET status='queued',updated_at=? WHERE status='blocked' AND NOT EXISTS(SELECT 1 FROM task_dependencies d JOIN tasks p ON p.id=d.depends_on_task_id WHERE d.task_id=tasks.id AND p.status<>'verified')")
  ];
  const results=await db.batch(batch);
  const verified=results?.[0]?.results?.[0];
  if (!verified) return fail("Verification race: task state changed; retrieve it again.");
  return text({task:verified,dependencies_unlocked:args.decision==="verified"});
 }
 return fail("Unknown tool.");
}
export default {
 async fetch(request, env) {
  const url=new URL(request.url);
  if (url.pathname==="/health" && request.method==="GET") return json({service:"vincent-task-controller",version:VERSION,status:env.DB?"ready":"database_binding_missing",mcp_endpoint:"/mcp"});
  if (url.pathname==="/.well-known/oauth-protected-resource" && request.method==="GET") {
   if (!env.AUTH0_TASK_AUDIENCE || !env.AUTH0_ISSUER) return json({error:"oauth_not_configured"},404);
   return json({resource:env.AUTH0_TASK_AUDIENCE,authorization_servers:[env.AUTH0_ISSUER],scopes_supported:["instructions:read","tasks:read","tasks:claim","tasks:progress","tasks:complete","tasks:verify","tasks:assign","agents:read"],bearer_methods_supported:["header"]});
  }
  if (url.pathname!=="/mcp") return json({error:"not_found"},404);
  if (request.method!=="POST") return json({error:"method_not_allowed",allow:"POST"},405,{allow:"POST"});
  if (!env.DB) return json({error:"database_unavailable"},503);
  let message;
  try { message=await parseBody(request); } catch { return json({jsonrpc:"2.0",id:null,error:{code:-32700,message:"Parse error"}},400); }
  if (!validObject(message) || message.jsonrpc!=="2.0" || typeof message.method!=="string") return json({jsonrpc:"2.0",id:message?.id??null,error:{code:-32600,message:"Invalid Request"}},400);
  const id=message.id;
  // MCP initialization is intentionally unauthenticated so remote clients can
  // complete protocol negotiation; every tool/resource operation remains authenticated.
  if (message.method==="initialize" && Object.hasOwn(message,"id")) return json({jsonrpc:"2.0",id,result:{protocolVersion:DEFAULT_PROTOCOL,capabilities:{tools:{listChanged:false}},serverInfo:{name:"vincent-task-controller",version:VERSION}}});
  let agent;
  try { agent=await authenticate(request,env.DB,env); } catch { return json({error:"authentication_unavailable"},503); }
  if (!agent) { const metadata=new URL("/.well-known/oauth-protected-resource",url.origin).toString(); const challenge=env.AUTH0_TASK_AUDIENCE?`Bearer resource_metadata="${metadata}"`:"Bearer"; return json({error:"unauthorized"},401,{"www-authenticate":challenge}); }
  if (!Object.hasOwn(message,"id")) return new Response(null,{status:202,headers:{"cache-control":"no-store"}});
  if (message.method==="ping") return json({jsonrpc:"2.0",id,result:{}});
  if (message.method==="tools/list") return json({jsonrpc:"2.0",id,result:{tools:tools.filter(t=>has(agent,scopeFor[t.name]))}});
  if (message.method==="tools/call") {
   const name=message.params?.name,args=message.params?.arguments??{};
   if (typeof name!=="string") return json({jsonrpc:"2.0",id,error:{code:-32602,message:"Invalid tool name"}});
   const output=await callTool(name,args,agent,env.DB);
   return json({jsonrpc:"2.0",id,result:output});
  }
  return json({jsonrpc:"2.0",id,error:{code:-32601,message:"Method not found"}});
 }
};
