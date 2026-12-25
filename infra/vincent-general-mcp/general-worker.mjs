import {cpuResearchContract,cpuResearchPolicy,executeCPUResearch} from './cpu-research-runtime.mjs';
import {definition as standaloneDefinition} from './standalone.mjs';
import {researchContract,researchPolicy,executeResearch,reconcileResearch,normalizeResearchEnvelope} from './research-runtime.mjs';
import {bridgeStatus,dispatchDefinition,dispatchNotebook} from './interactive-notebook-bridge.mjs';
import {readNotebookTelemetry} from './interactive-notebook-monitor.mjs';
import {submitPreflight,submitPreflightDefinition} from './general-preflight-submit.mjs';
import {fileReviewDefinition,reviewFileRequest} from './file-review-tool.mjs';
import {CHECKPOINT_READ_TOOL,checkpointReadDefinition,checkpointReadTool} from './checkpoint-read-only.mjs';
import {REGISTER_RUN_TOOL,registerRunDefinition,parseAuthorizedCommits,makeGitHubReviewedCommitVerifier,authorizeRunForMonitoring,registerAuthorizedRun} from './run-registration.mjs';
import {CHECKPOINT_SCOPE,makeCheckpointExport} from './checkpoint-export.mjs';
// Model-independent read-only MCP. Shared hardened OAuth verifier; no GPU mutation surface.
const SCOPE='vincent:read', EXEC='vincent:execute';
const PROTOCOLS=['2025-11-25','2025-06-18','2025-03-26','2024-11-05'];
const ORIGINS=new Set(['https://chatgpt.com','https://chat.openai.com','https://claude.ai']);
const enc=new TextEncoder();
const json=(v,status=200,headers={})=>new Response(JSON.stringify(v),{status,headers:{'Content-Type':'application/json','Cache-Control':'no-store',...headers}});
const empty=status=>new Response(null,{status,headers:{'Cache-Control':'no-store'}});
const bad=()=>{throw Error('Invalid request');};
function config(env){
  const resource=env.MCP_PUBLIC_URL,issuer=env.AUTH0_ISSUER,subject=env.AUTH0_ALLOWED_SUB;
  const ids=[env.AUTH0_CLIENT_ID,env.AUTH0_CLAUDE_CLIENT_ID].filter(Boolean);
  // Optional distinct public client; malformed or duplicate values never expand access.
  const candidate=env.AUTH0_OPENCODE_CLIENT_ID;
  const openCodeID=typeof candidate==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(candidate)&&!ids.includes(candidate)?candidate:null;
  if(!/^https:\/\/[a-z0-9.-]+\/mcp$/.test(resource||'')||
     !/^https:\/\/[a-z0-9.-]+\/$/.test(issuer||'')||
     typeof subject!=='string'||!subject||subject.length>512||
     !ids.length||ids.some(x=>typeof x!=='string'||!/^[A-Za-z0-9_-]{1,128}$/.test(x)))return null;
  return {resource,issuer,subject,ids:openCodeID?[...ids,openCodeID]:ids,openCodeID};
}
async function readBounded(body,max){
  const reader=body?.getReader();if(!reader)bad();
  let n=0;const chunks=[];
  try{for(;;){const {done,value}=await reader.read();if(done)break;n+=value.byteLength;if(n>max)bad();chunks.push(value);}
    const out=new Uint8Array(n);let off=0;for(const c of chunks){out.set(c,off);off+=c.byteLength;}
    return new TextDecoder('utf-8',{fatal:true}).decode(out);
  }finally{await reader.cancel().catch(()=>{});}
}
function b64url(s){
  if(typeof s!=='string'||!/^[A-Za-z0-9_-]+$/.test(s)||s.length%4===1)bad();
  const raw=atob(s.replace(/-/g,'+').replace(/_/g,'/'));
  const b=Uint8Array.from(raw,c=>c.charCodeAt(0));
  if(btoa(raw).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'')!==s)bad();
  return b;
}
function parse(s){const v=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(b64url(s)));if(!v||Array.isArray(v)||typeof v!=='object')bad();return v;}
// Invoke the Workers global with its original receiver; bare aliases can throw Illegal invocation.
const runtimeFetch=(input,init)=>globalThis.fetch(input,init);
export function makeAuthenticator(fetcher=runtimeFetch,now=Date.now){
  let cache;
  // Log only fixed, non-sensitive diagnostic codes; never log credentials or claims.
  const rejected=code=>{console.warn('VINCENT_AUTH_REJECT:'+code);return false;};
  return async function authenticate(header,cfg,scope=SCOPE){
    let stage='HEADER';
    try{
      if(typeof header!=='string')return rejected('HEADER_MISSING');
      if(header.length>16000||!/^Bearer [A-Za-z0-9_.-]+$/.test(header))return rejected('HEADER_FORMAT');
      const parts=header.slice(7).split('.');if(parts.length!==3)return rejected('JWT_FORMAT');
      stage='JWT_PARSE';
      const [a,b,c]=parts,h=parse(a),p=parse(b),t=Math.floor(now()/1000);
      stage='CLAIMS';
      if(h.alg!=='RS256'||typeof h.kid!=='string'||!h.kid||h.kid.length>256||h.crit!==undefined||
         h.b64!==undefined||h.jku!==undefined||h.jwk!==undefined||h.x5u!==undefined)return rejected('JWT_HEADER');
      if(p.iss!==cfg.issuer)return rejected('ISSUER');
      if(p.sub!==cfg.subject)return rejected('SUBJECT');
      if(!cfg.ids.includes(p.azp??p.client_id)||
         (p.azp!==undefined&&p.client_id!==undefined&&p.azp!==p.client_id))return rejected('CLIENT');
      if(cfg.openCodeID&&(p.azp??p.client_id)===cfg.openCodeID&&scope!==SCOPE)return rejected('OPENCODE_SCOPE');
      if(!(p.aud===cfg.resource||Array.isArray(p.aud)&&p.aud.every(x=>typeof x==='string')&&p.aud.includes(cfg.resource)))return rejected('AUDIENCE');
      if(!Number.isSafeInteger(p.exp)||p.exp<=t||!Number.isSafeInteger(p.iat)||p.iat>t||p.iat>=p.exp||
         (p.nbf!==undefined&&(!Number.isSafeInteger(p.nbf)||p.nbf>t)))return rejected('TIME');
      if(typeof p.scope!=='string'||!p.scope.split(/\s+/).includes(scope))return rejected('SCOPE');
      const select=ks=>ks.filter(k=>k.kid===h.kid&&k.kty==='RSA'&&(k.alg===undefined||k.alg==='RS256')&&(k.use===undefined||k.use==='sig'));
      if(!cache||cache.issuer!==cfg.issuer||cache.until<=now()||select(cache.keys).length!==1){
        stage='JWKS_FETCH';
        const r=await fetcher(cfg.issuer+'.well-known/jwks.json',{redirect:'error',signal:AbortSignal.timeout(5000)});
        if(!r.ok){await r.body?.cancel();return rejected('JWKS_HTTP');}
        stage='JWKS_PARSE';
        const x=JSON.parse(await readBounded(r.body,64*1024));
        if(!Array.isArray(x.keys)||x.keys.length>64)return rejected('JWKS_FORMAT');
        cache={issuer:cfg.issuer,until:now()+300000,keys:x.keys};
      }
      stage='JWKS_SELECT';
      const ks=select(cache.keys);if(ks.length!==1||b64url(ks[0].n).length<256)return rejected('JWKS_KEY');
      stage='KEY_IMPORT';
      const key=await crypto.subtle.importKey('jwk',{kty:'RSA',n:ks[0].n,e:ks[0].e,alg:'RS256',ext:true}, {name:'RSASSA-PKCS1-v1_5',hash:'SHA-256'},false,['verify']);
      stage='SIGNATURE_VERIFY';
      const verified=await crypto.subtle.verify('RSASSA-PKCS1-v1_5',key,b64url(c),enc.encode(a+'.'+b));
      return verified||rejected('SIGNATURE');
    }catch{return rejected('EXCEPTION_'+stage);}
  };
}


// Advertise delegated consent independently of whether binary export is enabled.
export const DISCOVERY_SCOPES=Object.freeze([SCOPE,EXEC,'vincent:checkpoint:read']);
// Report only verified scope facts and age; never return a token, subject or claims.
export async function checkpointCallerStatus(header,cfg,authenticate,decode=parse,now=Date.now){
 const out={scope_verified:false,token_age_seconds:null,checkpoint_scope_in_token:false,checkpoint_permission_in_token:false};
 try{
  if(!await authenticate(header,cfg,SCOPE))return out;
  const p=decode(header.slice(7).split('.')[1]),age=Math.floor(now()/1000)-p.iat;
  if(!Number.isSafeInteger(p.iat)||!Number.isSafeInteger(age)||age<0)return out;
  const inScope=typeof p.scope==='string'&&p.scope.split(/\s+/).includes('vincent:checkpoint:read');
  const inPermissions=Array.isArray(p.permissions)&&p.permissions.includes('vincent:checkpoint:read');
  return {scope_verified:inScope&&await authenticate(header,cfg,'vincent:checkpoint:read'),token_age_seconds:age,checkpoint_scope_in_token:inScope,checkpoint_permission_in_token:inPermissions};
 }catch{return out;}
}

const RESOURCE='https://vincent-general-mcp.shahnabeel9210.workers.dev/mcp';
const HOST='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
const ID=n=>Number.isSafeInteger(n)&&n>0;
const exact=(a,ks)=>a&&typeof a==='object'&&!Array.isArray(a)&&Object.keys(a).sort().join(',')===ks.slice().sort().join(',');
const tokenOK=x=>typeof x==='string'&&x.length>0&&x.length<=16384&&!/\s/.test(x);
export function registeredRuns(env){
  if(!env.VINCENT_GENERAL_MONITOR_RUN_IDS)return [];
  try{
    const raw=env.VINCENT_GENERAL_MONITOR_RUN_IDS;
    if(typeof raw!=='string'||raw.length>8192)return [];
    const a=JSON.parse(raw);
    if(!Array.isArray(a)||a.length>256||!a.every(ID)||new Set(a).size!==a.length)return [];
    return a;
  }catch{return [];}
}
const credentialsConfigured=env=>/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(env.VINCENT_GENERAL_READ_CLIENT_ID||'')&&tokenOK(env.VINCENT_GENERAL_READ_CLIENT_SECRET)&&env.VINCENT_GENERAL_READ_CLIENT_SECRET.length<=2048;
export function makeReadAPI(env,fetcher=runtimeFetch){
 return {async getRun(id){
  if(!ID(id)||!registeredRuns(env).includes(id)||!credentialsConfigured(env))throw Error('Monitoring not authorized');
  const tokenResponse=await fetcher(HOST+'/oidc/v1/token',{method:'POST',headers:{Authorization:'Basic '+btoa(env.VINCENT_GENERAL_READ_CLIENT_ID+':'+env.VINCENT_GENERAL_READ_CLIENT_SECRET),'Content-Type':'application/x-www-form-urlencoded'},body:'grant_type=client_credentials&scope=jobs',redirect:'error',signal:AbortSignal.timeout(8000)});
  if(!tokenResponse.ok){await tokenResponse.body?.cancel();throw Error('Databricks authentication failed');}
  const t=JSON.parse(await readBounded(tokenResponse.body,65536));
  if(!tokenOK(t.access_token)||String(t.token_type).toLowerCase()!=='bearer'||!Number.isFinite(t.expires_in)||t.expires_in<=0||t.expires_in>86400||(t.scope!==undefined&&t.scope!=='jobs'))throw Error('Databricks authentication failed');
  const response=await fetcher(HOST+'/api/2.2/jobs/runs/get?'+new URLSearchParams({run_id:String(id)}),{method:'GET',headers:{Authorization:'Bearer '+t.access_token,Accept:'application/json'},redirect:'error',signal:AbortSignal.timeout(15000)});
  if(!response.ok){await response.body?.cancel();throw Error('Databricks monitoring unavailable');}
  return JSON.parse(await readBounded(response.body,1024*1024));
 }};
}
const lifecycle=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','TERMINATED','SKIPPED','INTERNAL_ERROR','BLOCKED','WAITING_FOR_RETRY']);
const outcome=new Set(['SUCCESS','FAILED','TIMEDOUT','CANCELED','MAXIMUM_CONCURRENT_RUNS_REACHED','EXCLUDED','SUCCESS_WITH_FAILURES','UPSTREAM_FAILED','UPSTREAM_CANCELED','DISABLED']);
const state=s=>({life_cycle_state:lifecycle.has(s?.life_cycle_state)?s.life_cycle_state:'UNKNOWN',result_state:outcome.has(s?.result_state)?s.result_state:null});
export function sanitizeRun(r,id){
 if(!ID(id)||r?.run_id!==id)throw Error('Run identity mismatch');
 const tasks=Array.isArray(r.tasks)?r.tasks:[];
 return {run_id:id,state:state(r.state),tasks:tasks.slice(0,100).map(t=>({run_id:ID(t?.run_id)?t.run_id:null,state:state(t?.state)})),tasks_truncated:tasks.length>100||r.has_more===true||!!r.next_page_token};
}
// Discoverable authorization-only tool; never reads checkpoint bytes or starts compute.
const CHECKPOINT_CONSENT_TOOL='vincent_general_checkpoint_authorize';
const checkpointSecuritySchemes=[{type:'oauth2',scopes:[...DISCOVERY_SCOPES]}];
export const checkpointConsentDefinition={name:CHECKPOINT_CONSENT_TOOL,description:'Request the dedicated owner-delegated checkpoint read permission while retaining existing read and execute scopes. Authorization diagnostic only; no file read or compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true},securitySchemes:checkpointSecuritySchemes,_meta:{securitySchemes:checkpointSecuritySchemes}};
export async function checkpointConsent(header,cfg,authenticate,args={}){
 if(!args||Array.isArray(args)||typeof args!=='object'||Object.keys(args).length!==0)return {isError:true,content:[{type:'text',text:'Invalid arguments'}]};
 if(!await authenticate(header,cfg,SCOPE))return {isError:true,content:[{type:'text',text:'Authentication required'}]};
 if(!await authenticate(header,cfg,'vincent:checkpoint:read')||!await authenticate(header,cfg,EXEC)){
  const metadata=new URL('/.well-known/oauth-protected-resource/mcp',cfg.resource).href;
  const challenge='Bearer resource_metadata="'+metadata+'", scope="'+DISCOVERY_SCOPES.join(' ')+'", error="insufficient_scope", error_description="Authorize checkpoint read while retaining existing read and execute permissions"';
  return {isError:true,content:[{type:'text',text:'Additional delegated authorization is required. No checkpoint data accessed.'}],_meta:{'mcp/www_authenticate':[challenge]}};
 }
 return {content:[{type:'text',text:JSON.stringify({scope_verified:true,execute_scope_preserved:true,file_access_attempted:false})}]};
}

const defs=[
 {name:'vincent_general_capabilities',description:'Read model-independent connector capabilities and monitoring configuration. No credentials or compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
 {name:'vincent_general_registered_runs',description:'List administrator-registered run IDs. No compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
 {name:'vincent_general_run_status',description:'Read status, elapsed time and bounded final quality reports of an administrator-registered secondary workspace run. No compute.',inputSchema:{type:'object',properties:{run_id:{type:'integer',minimum:1,maximum:Number.MAX_SAFE_INTEGER}},required:['run_id'],additionalProperties:false},annotations:{readOnlyHint:true}}
];
const error=(id,code,message)=>json({jsonrpc:'2.0',id,error:{code,message}});
const result=(id,r)=>json({jsonrpc:'2.0',id,result:r});
const content=x=>({content:[{type:'text',text:JSON.stringify(x)}]});
import {verifyPreflight} from './general-preflight-registration.mjs';
import {statusDefinition} from './general-native-runtime.mjs';
import {reviewedDefinitions} from './reviewed-gpu-workload-runtime.mjs';
const preflightDefinition={name:'vincent_general_verify_preflight',description:'Verify protected GPU preflight registration and historical bounded storage evidence without starting compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}};
export function createWorker({authenticate=makeAuthenticator(),apiFactory=makeReadAPI,runtimeFactory=null,connectionProbe=null,standingFactory=null,nativeFactory=null,monitor=null,monitorReady=null,standaloneFactory=null,researchFactory=null,reviewedFactory=null,verifyCommit=null}={}){
 return {async fetch(req,env){
  const u=new URL(req.url),cfg=config(env);
  const valid=!!cfg&&cfg.resource===RESOURCE&&u.origin===new URL(RESOURCE).origin;
  if(u.pathname==='/health'&&req.method==='GET')return json({service:'vincent-general-mcp',auth_configured:valid,monitoring_configured:valid&&(monitorReady?monitorReady(env):credentialsConfigured(env)&&registeredRuns(env).length>0),execution_enabled:!!nativeFactory&&env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'},valid?200:503);
  if(u.pathname.startsWith('/v1/checkpoint-export/')){
   if(!valid||u.search||u.hash||req.headers.get('Origin'))return empty(403);
   if(!await authenticate(req.headers.get('Authorization'),cfg,CHECKPOINT_SCOPE))return empty(401);
   const x=makeCheckpointExport(env);let name;
   try{name=decodeURIComponent(u.pathname.slice('/v1/checkpoint-export/'.length));}catch{return empty(400);}
   const out=await x.read(name,req.method,req.headers.get('Range'),req.headers.get('If-Unmodified-Since'));
   return new Response(out.body,{status:out.status,headers:out.headers});
  }
  if(!['/mcp','/.well-known/oauth-protected-resource','/.well-known/oauth-protected-resource/mcp'].includes(u.pathname))return json({error:'Not found'},404);
  if(!valid)return json({error:'OAuth configuration required'},503);
  if(u.pathname!=='/mcp'){
   if(req.method!=='GET')return empty(405);
   return json({resource:cfg.resource,authorization_servers:[cfg.issuer],scopes_supported:DISCOVERY_SCOPES,bearer_methods_supported:['header']});
  }
  const origin=req.headers.get('Origin');
  if(origin&&!ORIGINS.has(origin))return json({error:'Origin denied'},403);
  if(!await authenticate(req.headers.get('Authorization'),cfg,SCOPE))return json({error:'Authentication required'},401,{'WWW-Authenticate':'Bearer resource_metadata="'+new URL('/.well-known/oauth-protected-resource/mcp',cfg.resource).href+'", scope="'+DISCOVERY_SCOPES.join(' ')+'"'});
  if(req.method!=='POST')return json({error:'Stateless POST only'},405,{'Allow':'POST'});
  if(!/^application\/json(?:\s*;|$)/i.test(req.headers.get('Content-Type')||''))return json({error:'JSON required'},415);
  if(Number(req.headers.get('Content-Length')||0)>16384)return json({error:'Request too large'},413);
  let m;try{m=JSON.parse(await readBounded(req.body,16384));}catch{return error(null,-32700,'Invalid JSON');}
  if(!m||Array.isArray(m)||m.jsonrpc!=='2.0'||typeof m.method!=='string')return error(null,-32600,'Invalid Request');
  if(!Object.hasOwn(m,'id'))return m.method==='notifications/initialized'||m.method==='notifications/cancelled'?empty(202):error(null,-32600,'Invalid notification');
  const rid=m.id;if(!(typeof rid==='string'||Number.isSafeInteger(rid)))return error(null,-32600,'Invalid Request');
  if(m.method==='initialize'){
   if(typeof m.params?.protocolVersion!=='string')return error(rid,-32602,'Invalid params');
   return result(rid,{protocolVersion:PROTOCOLS.includes(m.params.protocolVersion)?m.params.protocolVersion:PROTOCOLS[0],capabilities:{tools:{}},serverInfo:{name:'vincent-general-mcp',version:'0.2.0'}});
  }
  if(m.method==='ping')return result(rid,{});
  // An authenticated OpenCode principal cannot reach any existing execution or export path.
  let openCode=false;
  if(cfg.openCodeID){try{const p=parse(req.headers.get('Authorization').slice(7).split('.')[1]);openCode=(p.azp??p.client_id)===cfg.openCodeID;}catch{return error(rid,-32600,'Invalid token');}}
  if(openCode){
   const tools=connectionProbe?[{name:'vincent_general_connection_probe',description:'Verify scoped Databricks OAuth and registered run read access; no compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}}]:[];
   if(m.method==='tools/list')return result(rid,{tools});
   if(m.method!=='tools/call'||m.params?.name!=='vincent_general_connection_probe'||!connectionProbe||!exact(m.params?.arguments??{},[]))return error(rid,-32602,'OpenCode read-only tool or arguments denied');
   try{return result(rid,content(await connectionProbe(env)));}catch{return result(rid,{isError:true,content:[{type:'text',text:'Databricks connection probe failed'}]});}
  }
  const opts={verifyExecuteScope:async header=>authenticate(header,cfg,EXEC)};
  const standingMode=env.VINCENT_GENERAL_AUTHORIZATION_MODE==='owner-standing-v1';
  const runtime=standingMode?null:runtimeFactory?.(env,opts)??null;
  const standing=standingMode?standingFactory?.(env,opts)??null:null;
  const lifecycle=standing??runtime;
  const standaloneView=async()=>{
   if(!standaloneFactory)return null;
   try{return await standaloneFactory(env).status();}catch{return {status:'UNAVAILABLE'};}
  };
  const researchEnabled=!!researchFactory&&researchPolicy(env);
  const cpuResearchEnabled=!!researchFactory&&cpuResearchPolicy(env);
  const researchIds=async()=>{try{
   const ids=await researchFactory?.(env)?.registered();
   if(Array.isArray(ids)&&ids.every(ID))return ids;
  }catch{}return [];};
  const executionDefs=runtimeFactory?[
   {name:'vincent_general_approved_plans',description:'List administrator-approved immutable plans; no execution.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
   {name:'vincent_general_execute',description:'Submit an exact reviewed plan only with execute scope, signed authorization, verified evidence and shared GPU lease.',inputSchema:{type:'object',properties:{approval_id:{type:'string',pattern:'^[a-f0-9]{32}$'}},required:['approval_id'],additionalProperties:false},annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}},
   {name:'vincent_general_reconcile',description:'Reconcile a registered terminal run; no submission or cancellation.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:false,idempotentHint:true,openWorldHint:true}}
  ]:[];
  const probeDefs=connectionProbe?[{name:'vincent_general_connection_probe',description:'Verify scoped Databricks OAuth and read access to the previously authorized Qwen run; no compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}}]:[];
  const reviewDefs=env.VINCENT_GENERAL_SOURCE_REVIEW_POLICY?[fileReviewDefinition]:[];
  const standingDefs=standingFactory?[
   {name:'vincent_general_workloads',description:'List standing-authorized reviewed workloads and allowed chat-supplied parameters.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}},
   {name:'vincent_general_execute_job',description:'Use research-v1 with zero timeout and parameters action (prepare or submit), commit, path, ci_run, digest from review_file and optional prior_run_id. Use first 32 digest characters as request_id. Also supports standing workloads.',inputSchema:{type:'object',properties:{request_id:{type:'string',pattern:'^[a-f0-9]{32}$'},workload_id:{type:'string',maxLength:64},timeout_seconds:{type:'integer',anyOf:[{const:0},{minimum:600,maximum:43200}]},parameters:{type:'object',additionalProperties:{anyOf:[{type:'string'},{type:'number'}]},maxProperties:24}},required:['request_id','workload_id','timeout_seconds','parameters'],additionalProperties:false},annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}}
  ]:[];
  const checkpointAuthorized=env.VINCENT_CHECKPOINT_EXPORT_ENABLED==='true'&&await authenticate(req.headers.get('Authorization'),cfg,CHECKPOINT_SCOPE);
  const checkpointDefs=checkpointAuthorized?[{name:'vincent_general_checkpoint_probe',description:'Check the independently scoped private V9B export configuration and optionally verify manifest metadata. No compute, file content or credentials returned.',inputSchema:{type:'object',properties:{probe:{type:'boolean'}},additionalProperties:false},annotations:{readOnlyHint:true}}]:[];
  if(m.method==='tools/list')return result(rid,{tools:[...defs,checkpointConsentDefinition,checkpointReadDefinition,registerRunDefinition,...checkpointDefs,...executionDefs,...probeDefs,...standingDefs,...reviewDefs,...(reviewedFactory?reviewedDefinitions:[]),preflightDefinition,submitPreflightDefinition,statusDefinition,dispatchDefinition,...(standaloneFactory?[standaloneDefinition]:[])]});
  if(m.method!=='tools/call')return error(rid,-32601,'Method not found');
  const n=m.params?.name,a=m.params?.arguments??{};
  if(n===CHECKPOINT_CONSENT_TOOL)return result(rid,await checkpointConsent(req.headers.get('Authorization'),cfg,authenticate,a));
  if(n===CHECKPOINT_READ_TOOL)return result(rid,await checkpointReadTool(req.headers.get('Authorization'),cfg,authenticate,env,a));
  if(n==='vincent_general_checkpoint_probe'){
   if(!checkpointAuthorized||!a||Array.isArray(a)||typeof a!=='object'||Object.keys(a).some(k=>k!=='probe')||(Object.hasOwn(a,'probe')&&typeof a.probe!=='boolean'))return result(rid,content({status:'DENIED'}));
   const x=makeCheckpointExport(env),info=x.status();
   if(a.probe===true&&info.ready){
    const h=await x.read('native_sampled_recovery_v9b/provenance_manifest.json','HEAD');
    info.live_oauth_verified=h.status===200;info.live_file_read_verified=h.status===200;info.metadata_status=h.status;
   }
   return result(rid,content(info));
  }
  // Clients with cached tool discovery can use the previous generic envelope.
  // Dispatch here before any Jobs runtime is invoked.
  const compat=n==='vincent_general_execute_job'&&a.workload_id==='standalone-v1';
  if(standaloneFactory&&(n===standaloneDefinition.name||compat)){
   try{
    const input=compat?a.parameters:a;
    if(compat&&(!exact(a,['workload_id','request_id','timeout_seconds','parameters'])||
      a.timeout_seconds!==0||typeof a.request_id!=='string'||!/^[a-f0-9]{32}$/.test(a.request_id)||
      (input?.action!=='status'&&a.request_id!==(input?.session_id??input?.digest?.slice(0,32)))))
       return error(rid,-32602,'Invalid standalone envelope');
    if(input?.action!=='status'&&!await opts.verifyExecuteScope(req.headers.get('Authorization')))
      return result(rid,content({status:'DENIED'}));
    return result(rid,content(await standaloneFactory(env).command(input)));
   }catch{return result(rid,content({status:'HOLD_STANDALONE'}));}
  }
  if(n===dispatchDefinition.name){if(!await opts.verifyExecuteScope(req.headers.get('Authorization')))return result(rid,content({status:'DENIED'}));return result(rid,content(await dispatchNotebook(env,a)));}
  if(reviewedFactory&&reviewedDefinitions.some(d=>d.name===n)){
   try{
    if(n==='vincent_general_reviewed_gpu_workloads'){
     if(!exact(a,[]))return error(rid,-32602,'Invalid arguments');
     return result(rid,content(reviewedFactory(env).list()));
    }
    if(!await opts.verifyExecuteScope(req.headers.get('Authorization')))return result(rid,content({status:'DENIED'}));
    const reviewed=reviewedFactory(env);
    return result(rid,content(n==='vincent_general_reviewed_gpu_submit'?await reviewed.submit(a,true):await reviewed.status(a,true)));
   }catch{return result(rid,content({status:'HOLD_REVIEWED_WORKLOAD'}));}
  }
  if(n===submitPreflightDefinition.name){
   try{const native=nativeFactory?.(env);if(!native)return result(rid,content({status:'HOLD_CONFIGURATION'}));
    return result(rid,content(await native.submit(a,req.headers.get('Authorization'),opts.verifyExecuteScope)));}
   catch{return result(rid,content({status:'HOLD_EXECUTION'}));}
  }
  if(n===statusDefinition.name){
   if(!exact(a,['run_id'])||!ID(a.run_id)||!await opts.verifyExecuteScope(req.headers.get('Authorization')))return result(rid,content({status:'DENIED'}));
   try{return result(rid,content(await nativeFactory(env).status(a.run_id)));}catch{return result(rid,content({status:'HOLD_STATUS'}));}
  }
  if(n===preflightDefinition.name){
   if(!exact(a,[]))return error(rid,-32602,'Invalid arguments');
   try{return result(rid,content(await verifyPreflight(env)));}
   catch{return result(rid,content({status:'HOLD_PROVIDER_READBACK'}));}
  }
  if(n===REGISTER_RUN_TOOL){
   if(!exact(a,['run_id'])||!ID(a.run_id))return error(rid,-32602,'Invalid arguments');
   const rf=researchFactory?researchFactory(env):null;
   if(!rf?.api?.getRun||!rf?.journal?.registerExternalRun)return result(rid,{isError:true,content:[{type:'text',text:'PERSISTENCE_REQUIRED'}]});
   const commits=parseAuthorizedCommits(env);
   const verifier=verifyCommit??makeGitHubReviewedCommitVerifier({token:env.VINCENT_GITHUB_READ_TOKEN});
   return result(rid,await registerAuthorizedRun({
    args:a,authHeader:req.headers.get('Authorization'),authenticate,cfg,execScope:EXEC,
    registeredEnvIds:registeredRuns(env),journalIds:await researchIds(),
    getRun:id=>rf.api.getRun(id),
    getJob:rf.api.getJob?(id=>rf.api.getJob(id)):null,
    authorizedCommits:commits,
    verifyCommit:commits.size>0?null:verifier,
    persist:(id,meta)=>rf.journal.registerExternalRun(id,meta)
   }));
  }
  if(![...defs,...executionDefs,...probeDefs,...standingDefs,...reviewDefs].some(d=>d.name===n)||!exact(a,n==='vincent_general_review_file'?['commit','path','dependencies']:n==='vincent_general_run_status'?['run_id']:n==='vincent_general_execute'?['approval_id']:n==='vincent_general_execute_job'?['request_id','workload_id','timeout_seconds','parameters']:[]))return error(rid,-32602,'Invalid tool or arguments');
  if(n==='vincent_general_review_file'){
   try{return result(rid,content(await reviewFileRequest(env,a)));}
   catch(e){const m=String(e?.message??'');const safe=/^GitHub HTTP [1-5][0-9]{2}$/.test(m)||['GitHub network request failed','GitHub object unavailable','GitHub request bound exceeded','GitHub object exceeds size limit','GitHub source denied','Commit mismatch','Incomplete Git tree','Missing path','Non-directory path','Non-regular or oversized file','Blob response mismatch','Blob integrity mismatch','Source outside authorized immutable repository scope','File review unavailable','File review policy invalid'].includes(m);return result(rid,{isError:true,content:[{type:'text',text:'File review rejected: '+(safe?m:'SOURCE_REVIEW_FAILED')}]});}
  }
  if(n==='vincent_general_connection_probe'){
   try{return result(rid,content(await connectionProbe(env)));}catch{return result(rid,{isError:true,content:[{type:'text',text:'Databricks connection probe failed; verify OAuth and job visibility'}]});}
  }
  if(n==='vincent_general_capabilities')return result(rid,content({model_independent:true,checkpoint_caller:await checkpointCallerStatus(req.headers.get('Authorization'),cfg,authenticate),standalone:await standaloneView(),research_jobs:researchEnabled?researchContract:null,cpu_research_jobs:cpuResearchEnabled?cpuResearchContract:null,workspace:'secondary',interactive_notebook:await readNotebookTelemetry(env),notebook_bridge:await bridgeStatus(env),owner_zero_timeout_supported:true,zero_timeout_policy_configured:!!env.VINCENT_GENERAL_ZERO_TIMEOUT_POLICY,execute_scope_verified:await authenticate(req.headers.get('Authorization'),cfg,EXEC),monitoring_configured:(monitorReady?monitorReady(env):credentialsConfigured(env)&&registeredRuns(env).length>0),execution_enabled:!!lifecycle||!!nativeFactory&&env.VINCENT_GENERAL_EXECUTION_ENABLED==='true',native_preflight_enabled:!!nativeFactory&&env.VINCENT_GENERAL_EXECUTION_ENABLED==='true',...(standingFactory?{authorization_mode:standingMode?'owner-standing-v1':'signed-plan',standing_policy_configured:!!standing}:{})}));
  if(n==='vincent_general_workloads')return result(rid,content({workloads:[...(standing?standing.listWorkloads():[]),...(researchEnabled?[researchContract]:[]),...(cpuResearchEnabled?[cpuResearchContract]:[])]}));
  if(n==='vincent_general_execute_job'){
   if(a.workload_id==='research-cpu-v1'){
    if(!cpuResearchEnabled||!await authenticate(req.headers.get('Authorization'),cfg,EXEC))return result(rid,content({status:'DENIED'}));
    try{return result(rid,content(await executeCPUResearch(env,a,researchFactory(env))));}
    catch{return result(rid,content({status:'HOLD_RECONCILE'}));}
   }
   if(a.workload_id==='research-v1'){
    if(!researchEnabled||!await authenticate(req.headers.get('Authorization'),cfg,EXEC))return result(rid,content({status:'DENIED'}));
    try{
     const ids=[...registeredRuns(env),...await researchIds()];
     return result(rid,content(await executeResearch(env,normalizeResearchEnvelope(a),{...researchFactory(env),ids})));
    }catch{return result(rid,content({status:'HOLD_RECONCILE'}));}
   }
   if(!standing||!await authenticate(req.headers.get('Authorization'),cfg,EXEC))return result(rid,{isError:true,content:[{type:'text',text:'Standing execution not authorized or not provisioned'}]});
   try{return result(rid,content(await standing.executeJob(a,req.headers.get('Authorization'))));}
   catch{return result(rid,{isError:true,content:[{type:'text',text:'Execution held; reconcile before retry'}]});}
  }
  if(n==='vincent_general_approved_plans')return result(rid,content({plans:runtime?await runtime.listApproved():[]}));
  if(n==='vincent_general_reconcile'&&researchFactory&&await authenticate(req.headers.get('Authorization'),cfg,EXEC)){
   let phase='RESEARCH_FACTORY';
   try{
    const {api,journal,arm}=researchFactory(env);
    phase="RESEARCH_RECONCILE";
    const outcome=await reconcileResearch(api,journal,await researchIds());
    phase='ARM';
    if(outcome.status==='TRACKING')return result(rid,content({...outcome,monitoring:await arm(outcome.run_id)}));
    if(outcome.status!=='NO_RESEARCH_LEASE')return result(rid,content(outcome));
   }catch(e){return result(rid,content({status:'HOLD_RECONCILE',phase,
    alarm_error:/alarm/i.test(e.message),rpc_error:/rpc|serializ|stub/i.test(e.message),http_status:e.httpStatus??null}));}
  }
  if(n==='vincent_general_execute'||n==='vincent_general_reconcile'){
   if(!(n==='vincent_general_execute'?runtime:lifecycle)||!await authenticate(req.headers.get('Authorization'),cfg,EXEC))return result(rid,{isError:true,content:[{type:'text',text:'Execution not authorized or not provisioned'}]});
   try{return result(rid,content(n==='vincent_general_execute'?await runtime.execute({approval_id:a.approval_id,authorization:req.headers.get('Authorization')}):await lifecycle.reconcile(req.headers.get('Authorization'))));}
   catch{return result(rid,{isError:true,content:[{type:'text',text:'Execution held; reconcile before retry'}]});}
  }
  if(n==='vincent_general_registered_runs')return result(rid,content({run_ids:[...new Set([...registeredRuns(env),...await researchIds()])]}));
  if(monitor&&ID(a.run_id)&&!registeredRuns(env).includes(a.run_id)&&(await researchIds()).includes(a.run_id)){
   try{
    const scoped=Object.create(env);
    scoped.VINCENT_GENERAL_MONITOR_RUN_IDS=JSON.stringify([a.run_id]);
    const status=await monitor(scoped,a.run_id);
    try{status.automatic_monitor=await researchFactory(env).poll(a.run_id);}catch{status.automatic_monitor=null;}
    try{status.settings=await researchFactory(env).api.researchStatus(a.run_id);}
    catch{status.settings_unavailable=true;}
    return result(rid,content({...status,registration:'research-journal'}));
   }catch{return result(rid,content({status:'HOLD_MONITOR'}));}
  }
  if(monitor&&ID(a.run_id)&&registeredRuns(env).includes(a.run_id)){
   try{return result(rid,content(await monitor(env,a.run_id)));}catch{return result(rid,{isError:true,content:[{type:'text',text:'Databricks monitoring unavailable; verify CAN VIEW access to this run'}]});}
  }
  if(ID(a.run_id)&&lifecycle){try{return result(rid,content(sanitizeRun(await lifecycle.getRegisteredRun(a.run_id),a.run_id)));}catch{}}
  if(ID(a.run_id)&&researchFactory){
   const rf=researchFactory(env);
   if(rf?.api?.getRun&&rf?.journal?.registerExternalRun){
    const commits=parseAuthorizedCommits(env);
    const verifier=verifyCommit??makeGitHubReviewedCommitVerifier({token:env.VINCENT_GITHUB_READ_TOKEN});
    let authz=null;
    try{
     authz=await authorizeRunForMonitoring(a.run_id,{
      registeredEnvIds:registeredRuns(env),journalIds:await researchIds(),
      getRun:id=>rf.api.getRun(id),
      getJob:rf.api.getJob?(id=>rf.api.getJob(id)):null,
      authorizedCommits:commits,
      verifyCommit:commits.size>0?null:verifier
     });
    }catch{authz=null;}
    if(authz?.authorized&&authz.source==='verified-external-cpu'&&authz.run){
     let persisted={ok:false};
     try{persisted=await rf.journal.registerExternalRun(a.run_id,authz.metadata);}catch{persisted={ok:false};}
     if(!persisted?.ok)return result(rid,{isError:true,content:[{type:'text',text:'PERSISTENCE_FAILED'}]});
     if(monitor){
      try{
       const scoped=Object.create(env);
       scoped.VINCENT_GENERAL_MONITOR_RUN_IDS=JSON.stringify([a.run_id]);
       return result(rid,content({...await monitor(scoped,a.run_id),registration:'verified-external-cpu',persisted:true}));
      }catch{}
     }
     return result(rid,content({...sanitizeRun(authz.run,a.run_id),registration:'verified-external-cpu',persisted:true}));
    }
   }
  }
  if(!ID(a.run_id)||!registeredRuns(env).includes(a.run_id)||!credentialsConfigured(env))return result(rid,{isError:true,content:[{type:'text',text:'Monitoring not authorized'}]});
  try{return result(rid,content(sanitizeRun(await apiFactory(env).getRun(a.run_id),a.run_id)));}
  catch{return result(rid,{isError:true,content:[{type:'text',text:'Databricks monitoring unavailable'}]});}
 }};
}
export default createWorker();
