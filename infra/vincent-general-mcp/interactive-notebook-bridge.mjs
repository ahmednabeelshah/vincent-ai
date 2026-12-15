import {readConfig,authenticateNotebook} from './interactive-notebook-monitor.mjs';
const WORKLOAD="v9b-r1-frozen-features";
const ID=x=>typeof x==="string"&&/^[a-f0-9]{32}$/.test(x);
const HEX=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const exact=(x,k)=>!!x&&typeof x==="object"&&!Array.isArray(x)&&Object.keys(x).sort().join(",")===k.slice().sort().join(",");
const terminal=new Set(["COMPLETE","FAILED","CANCELED","EXPIRED"]);
const phases=new Set(["load","features","evaluation"]);
export function bridgeConfig(env){const c=readConfig(env);return c?.bridge_enabled===true&&c.workload_id===WORKLOAD&&c.free_only_confirmed===true?c:null;}
export function validSummary(x){return exact(x,["result_sha256","seconds","historical_prompts_checked","peers","blocks","registered","external_admitted","parent_feature_parity","optimizer_steps","quality_acceptance"])&&HEX(x.result_sha256)&&Number.isFinite(x.seconds)&&x.seconds>=0&&x.seconds<=900&&Number.isSafeInteger(x.historical_prompts_checked)&&x.historical_prompts_checked>0&&x.historical_prompts_checked<=10000000&&x.peers===27&&x.blocks===56&&x.registered===29&&x.external_admitted===0&&x.parent_feature_parity===true&&x.optimizer_steps===0&&x.quality_acceptance===false;}
export function validMessage(x){if(!x||!ID(x.session_id)||!ID(x.runner_id))return false;if(x.action==="poll")return exact(x,["action","session_id","runner_id"]);if(x.action==="heartbeat")return exact(x,["action","session_id","runner_id","request_id","phase"])&&ID(x.request_id)&&phases.has(x.phase);if(x.action==="finish")return ID(x.request_id)&&(["FAILED","CANCELED"].includes(x.state)?exact(x,["action","session_id","runner_id","request_id","state"]):x.state==="COMPLETE"&&exact(x,["action","session_id","runner_id","request_id","state","summary"])&&validSummary(x.summary));return false;}
export function view(r,now){if(!r)return {status:"AWAITING_NOTEBOOK"};const {runner_id,...safe}=r;return {...safe,status:!terminal.has(r.state)&&now-r.last_seen>120000?"STALE_UNKNOWN":r.state,source:"authenticated_notebook_self_report"};}
export function transition(old,m,now){
 const deny=(status=409)=>({status,reply:{accepted:false}});
 const save=(r,reply={accepted:true,status:r.state})=>({status:200,record:r,reply});
 if(m.action==="queue"){
 if(!ID(m.session_id)||!ID(m.request_id)||!old||old.session_id!==m.session_id)return deny();
 if(old.request_id===m.request_id)return {status:200,reply:{accepted:true,...view(old,now),idempotent:true}};
 if(old.state!=="READY"||now-old.last_seen>120000||m.expires_ms-now<1500000)return deny();
 const r={...old,state:"QUEUED",request_id:m.request_id,queued_ms:now};return save(r,{accepted:true,...view(r,now)});
 }
 if(!validMessage(m))return deny(400);
 if(!old||old.session_id!==m.session_id){
 if(m.action!=="poll"||(old&&!terminal.has(old.state)&&!(old.state==="READY"&&now-old.last_seen>120000)))return deny();
 return save({session_id:m.session_id,runner_id:m.runner_id,state:"READY",last_seen:now,workload_id:WORKLOAD});
 }
 if(old.runner_id!==m.runner_id)return deny();
 if(m.action==="poll"){
 if(old.state==="QUEUED"){if(now-old.queued_ms>120000)return save({...old,state:"EXPIRED",last_seen:now});return save({...old,state:"CLAIMED",claimed_ms:now,last_seen:now,phase:"load"},{accepted:true,status:"CLAIMED",dispatch:{request_id:old.request_id,workload_id:WORKLOAD}});}
 if(old.state==="READY"){if(now-old.last_seen<30000)return deny(429);return save({...old,last_seen:now});}
 return {status:200,reply:{accepted:true,status:old.state}};
 }
 if(old.request_id!==m.request_id)return deny();
 if(m.action==="finish"&&terminal.has(old.state)&&m.state===old.state&&JSON.stringify(m.summary??null)===JSON.stringify(old.summary??null))return {status:200,reply:{accepted:true,status:old.state,idempotent:true}};
 if(old.state!=="CLAIMED")return deny();
 if(m.action==="heartbeat"){if(now-old.last_seen<30000)return deny(429);return save({...old,last_seen:now,phase:m.phase});}
 if(m.action==="finish")return save({...old,state:m.state,last_seen:now,finished_ms:now,...(m.summary?{summary:m.summary}:{})});
 return deny();
}
const object=env=>env.VINCENT_GPU_JOURNAL.getByName("vincent-interactive-notebook-bridge-v1");
export async function bridgeStatus(env){const c=bridgeConfig(env);if(!c)return {status:"NOT_REGISTERED",workload_id:WORKLOAD};try{const r=await object(env).readBridgeRecord();return r&&r.session_id===c.session_id?view(r,Date.now()):{status:"AWAITING_NOTEBOOK",workload_id:WORKLOAD};}catch{return {status:"UNAVAILABLE"};}}
export async function dispatchNotebook(env,a){if(!exact(a,["request_id"])||!ID(a.request_id))return {status:"INVALID_REQUEST"};const c=bridgeConfig(env);if(!c)return {status:"NOT_REGISTERED"};try{const r=await object(env).stepBridge({action:"queue",session_id:c.session_id,request_id:a.request_id,expires_ms:c.expires_ms});return r.status===200?r.reply:{status:"HOLD_NOT_READY_OR_ALREADY_USED"};}catch{return {status:"HOLD_RECONCILE"};}}
export async function handleBridge(req,env){
 const json=(status,payload)=>new Response(JSON.stringify(payload),{status,headers:{"content-type":"application/json","cache-control":"no-store"}});
 if(req.method!=="POST")return json(405,{error:"method"});
 const c=bridgeConfig(env);if(!c)return json(503,{error:"not_registered"});
 if(!await authenticateNotebook(req,c))return json(401,{error:"unauthorized"});
 if(!/^application\/json(?:\s*;|$)/i.test(req.headers.get("content-type")||""))return json(415,{error:"json_required"});
 const len=Number(req.headers.get("content-length"));if(!Number.isInteger(len)||len<1||len>4096)return json(413,{error:"size"});
 const reader=req.body?.getReader();if(!reader)return json(400,{error:"body"});
 let n=0,parts=[];try{while(true){const r=await reader.read();if(r.done)break;n+=r.value.length;if(n>4096)return json(413,{error:"size"});parts.push(r.value);}}finally{await reader.cancel().catch(()=>{});}
 let m;try{const b=new Uint8Array(n);let off=0;for(const p of parts){b.set(p,off);off+=p.length;}m=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(b));}catch{return json(400,{error:"json"});}
 if(!validMessage(m)||m.session_id!==c.session_id)return json(400,{error:"schema"});
 try{const r=await object(env).stepBridge(m);return json(r.status,r.reply);}catch{return json(503,{error:"unavailable"});}
}
export const dispatchDefinition={"name":"vincent_general_notebook_dispatch","description":"Dispatch only the pinned V9B frozen-feature diagnostic to a registered already-running interactive A10G notebook. No Jobs creation or compute activation. Requires execute scope and fresh owner registration.","inputSchema":{"type":"object","properties":{"request_id":{"type":"string","pattern":"^[a-f0-9]{32}$"}},"required":["request_id"],"additionalProperties":false},"annotations":{"readOnlyHint":false,"destructiveHint":false,"idempotentHint":true,"openWorldHint":true}};
