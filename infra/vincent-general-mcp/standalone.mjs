// Separate interactive mode. No provider execution endpoint or executable payload.
import {digestHex} from './file-admission.mjs';
import {createGitHubSource} from './github-source.mjs';
import {reviewedProfile,researchPolicy} from './research-runtime.mjs';
import {authenticateNotebook} from './interactive-notebook-monitor.mjs';

const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const exact=(x,fields)=>x&&typeof x==='object'&&!Array.isArray(x)&&Object.keys(x).length===fields.length&&fields.every(k=>Object.hasOwn(x,k));
const sha=x=>digestHex('SHA-256',x);
const terminal=new Set(['FAILED','COMPLETE']);
const key='standalone-v1';
const denied={status:'DENIED'};
const hold={status:'HOLD_SHARED_LEASE'};
const repo='ahmednabeelshah/vincent-ai';
export const contract={mode:key,workspace:'secondary',accelerator:'GPU_1xA10',environment:'databricks_ai_v6',
  startup:'MANUAL_NOTEBOOK_REQUIRED',autonomous_start:false,paid_compute:false,
  prerequisites:'Reserve before attaching GPU. Run reviewed notebook once. Relay requires permitted HTTPS egress.',
  release:'Terminate session before confirm_stopped. Expiry and silence never release the lease.',
  actions:['prepare','reserve','submit','status','confirm_stopped'],source:'authenticated_notebook_self_report'};
export const definition={name:'vincent_general_standalone',description:'Reserve a shared lease, pair and dispatch a reviewed local GPU program in an already opened Databricks notebook. Manual GPU attachment required. Never enter tokens. Confirm stopped only after terminating the interactive session.',
  inputSchema:{type:'object',properties:{action:{type:'string',enum:contract.actions},session_id:{type:'string',pattern:'^[a-f0-9]{32}$'},
   pairing_sha256:{type:'string',pattern:'^[a-f0-9]{64}$'},commit:{type:'string',pattern:'^[a-f0-9]{40}$'},path:{type:'string',maxLength:240},
   digest:{type:'string',pattern:'^[a-f0-9]{64}$'},ci_run:{type:'integer',minimum:1}},required:['action'],additionalProperties:false},
  annotations:{readOnlyHint:false,destructiveHint:true,idempotentHint:true,openWorldHint:true}};

function project(s,now){
 if(!s)return {status:'NOT_PAIRED'};
 const {token_sha256,approval_sha256,...out}=s;
 const stale=s.state==='CLAIMED'&&now-s.last_seen>120000;
 const expired=['RESERVED','QUEUED'].includes(s.state)&&s.expires_ms<=now;
 return {...out,status:stale?'STALE_UNKNOWN':expired?'EXPIRED_HELD':s.state,provider_verified:false};
}
export function standaloneStore(storage){
 const atomic=fn=>storage.transaction(async tx=>{
   const before=await tx.get(key);
   const {after,reply}=fn(before,Date.now());
   if(after)await tx.put(key,after);
   return reply;
 });
 return {
  read:async()=>await storage.get(key)??null,
  step:m=>atomic((s,now)=>{
   const reject={reply:denied},save=after=>({after,reply:project(after,now)});
   if(m.action==='reserve'){
    if(s&&s.state!=='CLOSED')return {reply:hold};
    return save({...m.record,state:'RESERVED',created_ms:now,expires_ms:now+1800000});
   }
   if(!s||s.session_id!==m.session_id)return reject;
   if(m.action==='submit'){
    if(s.state==='QUEUED'&&now<s.expires_ms&&s.token_sha256===m.pairing_sha256)return {reply:project(s,now)};
    if(s.state!=='RESERVED'||now>=s.expires_ms||!hex(m.pairing_sha256,64))return reject;
    return save({...s,state:'QUEUED',token_sha256:m.pairing_sha256,expires_ms:Math.min(s.expires_ms,now+600000)});
   }
   if(m.action==='confirm_stopped'){
    if(s.state==='CLOSED')return {reply:project(s,now)};
    // Invalidate all claims atomically before releasing the cross-mode lock.
    if(s.state==='CLAIMED'&&now-s.last_seen<=120000)return {reply:{status:'HOLD_ACTIVE_NOTEBOOK'}};
    return save({...s,state:'CLOSING',outcome:s.outcome??'STOP_CONFIRMED',token_sha256:null});
   }
   if(m.action==='closed'&&s.state==='CLOSING')return save({...s,state:'CLOSED',closed_ms:now});
   if(!hex(s.token_sha256,64)||m.fingerprint!==s.token_sha256)return reject;
   if(m.action==='claim'){
    if(s.state!=='QUEUED'||s.program_sha256!==m.program_sha256||now>=s.expires_ms||
       m.device!=='A10G'||m.torch!=='2.11.0'||m.cuda!=='13.0')return reject;
    const after={...s,state:'CLAIMED',started_ms:now,last_seen:now,seq:0,device:m.device,torch:m.torch,cuda:m.cuda};
    return {after,reply:{status:'CLAIMED',session_id:s.session_id,program_sha256:s.program_sha256}};
   }
   if(s.state!=='CLAIMED')return reject;
   if(m.action==='heartbeat'&&now-s.started_ms<=930000&&Number.isSafeInteger(m.seq)&&m.seq>s.seq&&m.seq<=25&&now-s.last_seen>=30000)
     return save({...s,seq:m.seq,last_seen:now});
   if(m.action!=='finish'||!terminal.has(m.outcome)||!Number.isSafeInteger(m.elapsed_ms)||m.elapsed_ms<0)return reject;
   if(m.outcome==='COMPLETE'&&(!hex(m.result_sha256,64)||m.elapsed_ms>900000||now-s.started_ms>930000))return reject;
   return save({...s,state:m.outcome,outcome:m.outcome,last_seen:now,finished_ms:now,elapsed_ms:m.elapsed_ms,
      result_sha256:m.outcome==='COMPLETE'?m.result_sha256:null,token_sha256:null});
  })
 };
}
export async function inspectProgram(env,p){
 const profile=await reviewedProfile(env,p);
 const read=createGitHubSource({repositories:[repo],token:env.VINCENT_GITHUB_READ_TOKEN});
 const {bytes}=await read({repository:repo,commit:p.commit,path:p.path});
 if(await sha(bytes)!==profile.source_sha256)throw Error('integrity');
 const src=new TextDecoder('utf-8',{fatal:true}).decode(bytes);
 const match=src.match(/^PROGRAM = r"""([\s\S]*?)"""$/m);
 if(!src.startsWith('# Databricks notebook source\n# Vincent standalone v1.')||!match||
    (src.match(/^PROGRAM = /gm)||[]).length!==1||match[1].length>65536)throw Error('entry');
 return {program_sha256:await sha(match[1]),source_sha256:profile.source_sha256};
}
export function makeStandalone({local,shared,enabled,verify}){
 const locked=async s=>{
   const c=await shared.generalCoordinationStatus();
   return c?.status==='RESERVED'&&c.approval_id===s.session_id&&c.approval_sha256===s.approval_sha256;
 };
 const idle=async()=> (await local.current()).status==='IDLE'&&(await shared.coordinationStatus()).status==='IDLE';
 async function status(){
   const r=await local.readStandalone();
   return {...contract,...project(r,Date.now()),enabled:enabled(),shared_lease:await idle()?'IDLE':'BUSY_OR_UNRESOLVED'};
 }
 async function command(p){
   if(p?.action==='status'&&exact(p,['action']))return status();
   if(!enabled())return denied;
   if(['prepare','reserve'].includes(p?.action)){
    if(!exact(p,['action','digest','commit','path','ci_run'])||!hex(p.commit,40)||!hex(p.digest,64)||
       !Number.isSafeInteger(p.ci_run)||p.ci_run<1||typeof p.path!=='string'||p.path.length>240||
       !p.path.endsWith('.py')||!p.path.split('/').every(x=>/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(x)))return denied;
    const proof=await verify(p);
    if(!hex(proof?.source_sha256,64)||!hex(proof?.program_sha256,64))return denied;
    const old=await local.readStandalone();
    if(old&&old.state!=='CLOSED')return old.digest===p.digest?project(old,Date.now()):hold;
    if(!await idle())return {...hold,source_verified:true,compute_started:false};
    if(p.action==='prepare')return {status:'READY_TO_RESERVE',...contract,...proof,compute_started:false};
    // Claim the same source identity and same secondary mutex as other Vincent launches.
    // No provider submission is recorded. Only the notebook session has a lifecycle.
    const approval_sha256=await sha('vincent-research-v1:'+proof.source_sha256);
    const session_id=approval_sha256.slice(0,32);
    const a=await shared.reserveGeneral({approval_id:session_id,approval_sha256,expires:Math.floor(Date.now()/1000)+1800,verified:true});
    if(a?.status!=='RESERVED')return {status:'HOLD_RESERVATION'};
    if((await local.current()).status!=='IDLE'){
      await shared.transitionGeneral({approval_id:session_id,action:'abandon'});
      return hold;
    }
    return local.stepStandalone({action:'reserve',record:{...proof,commit:p.commit,digest:p.digest,session_id,approval_sha256}});
   }
   if(!hex(p?.session_id,32))return denied;
   const s=await local.readStandalone();
   if(!s||s.session_id!==p.session_id)return denied;
   if(p.action==='submit'&&exact(p,['action','session_id','pairing_sha256'])&&hex(p.pairing_sha256,64)){
    if(!await locked(s)||(await local.current()).status!=='IDLE')return hold;
    return local.stepStandalone(p);
   }
   if(p.action==='confirm_stopped'&&exact(p,['action','session_id'])){
    if(s.state==='CLOSED')return project(s,Date.now());
    const closing=await local.stepStandalone(p);
    if(closing.status!=='CLOSING')return closing;
    if(await locked(s)){
     const end=await shared.transitionGeneral({approval_id:s.session_id,action:'abandon'});
     if(end?.status!=='ABANDONED')return hold;
    }else if(s.state!=='CLOSING'||!await idle())return hold;
    return local.stepStandalone({action:'closed',session_id:s.session_id});
   }
   return denied;
 }
 async function receive(req){
   const json=(status,body)=>new Response(JSON.stringify(body),{status,headers:{'content-type':'application/json','cache-control':'no-store'}});
   if(req.method!=='POST')return json(405,denied);
   if(!enabled()||!/^application\/json(?:;|$)/i.test(req.headers.get('content-type')||''))return json(403,denied);
   const size=Number(req.headers.get('content-length'));
   if(!Number.isSafeInteger(size)||size<1||size>1024)return json(413,denied);
   const s=await local.readStandalone();
   if(!hex(s?.token_sha256,64)||!await authenticateNotebook(req,s))return json(401,denied);
   const reader=req.body?.getReader();
   if(!reader)return json(400,denied);
   const bytes=new Uint8Array(size);
   let pos=0;
   try{
    for(;;){
     const {done,value}=await reader.read();
     if(done)break;
     if(pos+value.length>size)return json(413,denied);
     bytes.set(value,pos);pos+=value.length;
    }
   }finally{await reader.cancel().catch(()=>{});}
   if(pos!==size)return json(400,denied);
   const p=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
   const valid=p?.action==='claim'?exact(p,['action','program_sha256','device','torch','cuda']):
    p?.session_id===s.session_id&&(p.action==='heartbeat'?exact(p,['action','session_id','seq']):
    p.action==='finish'&&exact(p,['action','session_id','outcome','elapsed_ms',...(p.outcome==='COMPLETE'?['result_sha256']:[])]));
   if(!valid||!await locked(s)||(await local.current()).status!=='IDLE')return json(409,denied);
   const r=await local.stepStandalone({...p,session_id:s.session_id,fingerprint:s.token_sha256});
   return r.status==='DENIED'?json(409,denied):json(200,r.status==='CLAIMED'&&p.action==='claim'?r:{status:r.status});
 }
 return {command,status,receive};
}
export function standalone(env){
 const local=env.VINCENT_GPU_JOURNAL.getByName('vincent-secondary-gpu');
 const shared=env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary');
 return makeStandalone({local,shared,enabled:()=>researchPolicy(env)&&!env.VINCENT_NOTEBOOK_MONITOR_CONFIG,
    verify:p=>inspectProgram(env,p)});
}
