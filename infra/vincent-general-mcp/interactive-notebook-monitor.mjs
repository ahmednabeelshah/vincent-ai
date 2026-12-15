export function validReport(x){
return !!x&&typeof x==="object"&&!Array.isArray(x)&&Object.keys(x).sort().join(",")==="completed,phase,seq,session_id,state,total"&&/^[a-f0-9]{32}$/.test(x.session_id)&&Number.isSafeInteger(x.seq)&&x.seq>=1&&x.seq<=720&&["RUNNING","COMPLETE","FAILED","CANCELED","PAUSED"].includes(x.state)&&["preflight","load","features","ablation","evaluation","final"].includes(x.phase)&&Number.isSafeInteger(x.completed)&&Number.isSafeInteger(x.total)&&x.completed>=0&&x.total>=x.completed&&x.total<=1000000;
}

export function readConfig(env){
try{const x=JSON.parse(env.VINCENT_NOTEBOOK_MONITOR_CONFIG||"null");return x&&/^[a-f0-9]{32}$/.test(x.session_id)&&/^[a-f0-9]{64}$/.test(x.token_sha256)&&Number.isSafeInteger(x.expires_ms)&&x.expires_ms>Date.now()&&x.expires_ms<=Date.now()+86400000?x:null;}catch{return null;}
}

export function nextReport(old,x,now){
if(!validReport(x))return {status:400};
if(old&&old.session_id===x.session_id){
if(x.seq===old.seq&&Object.keys(x).every(k=>x[k]===old[k]))return {status:200,record:old,duplicate:true};
if(old.state!=="RUNNING"||x.seq<=old.seq)return {status:409};
if(x.state==="RUNNING"&&now-old.received_ms<30000)return {status:429};
}else if(x.seq!==1||x.state!=="RUNNING")return {status:409};
return {status:200,record:{...x,received_ms:now}};
}

export function observed(old,session,now){
if(!old||old.session_id!==session)return {status:"AWAITING_FIRST_HEARTBEAT",session_id:session};
return {...old,status:old.state==="RUNNING"&&now-old.received_ms>120000?"STALE_UNKNOWN":old.state,source:"notebook_self_report"};
}

export async function authenticateNotebook(req,cfg){
const h=req.headers.get("authorization")||"",m=/^Bearer ([a-f0-9]{64})$/.exec(h);if(!m||!cfg)return false;
const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(m[1])));
const wanted=Uint8Array.from(cfg.token_sha256.match(/../g),x=>parseInt(x,16));return crypto.subtle.timingSafeEqual(digest,wanted);
}

export async function handleNotebookTelemetry(req,env){
const json=(status,payload)=>new Response(JSON.stringify(payload),{status,headers:{"content-type":"application/json","cache-control":"no-store"}});
if(req.method!=="POST")return json(405,{error:"method"});
const cfg=readConfig(env);if(!cfg)return json(503,{error:"not_registered"});
if(!await authenticateNotebook(req,cfg))return json(401,{error:"unauthorized"});
const len=Number(req.headers.get("content-length"));if(!Number.isInteger(len)||len<1||len>2048)return json(413,{error:"size"});
const reader=req.body?.getReader();if(!reader)return json(400,{error:"body"});
let n=0,parts=[];try{while(true){const r=await reader.read();if(r.done)break;n+=r.value.length;if(n>2048)return json(413,{error:"size"});parts.push(r.value);}}finally{await reader.cancel().catch(()=>{});}
let x;try{const buf=new Uint8Array(n);let off=0;for(const p of parts){buf.set(p,off);off+=p.length;}x=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(buf));}catch{return json(400,{error:"json"});}
if(!validReport(x)||x.session_id!==cfg.session_id)return json(400,{error:"schema"});
const out=await env.VINCENT_GPU_JOURNAL.getByName("vincent-interactive-notebook-v1").writeNotebookReport(x);
return json(out.status,{accepted:out.status===200});
}

export async function readNotebookTelemetry(env){
const cfg=readConfig(env);if(!cfg)return {status:"NOT_REGISTERED"};
try{return observed(await env.VINCENT_GPU_JOURNAL.getByName("vincent-interactive-notebook-v1").readNotebookReport(),cfg.session_id,Date.now());}catch{return {status:"UNAVAILABLE"};}
}
