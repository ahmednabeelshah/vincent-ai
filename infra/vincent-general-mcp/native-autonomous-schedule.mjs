// Internal-only scheduled extension. Uses the preexisting authenticated
// CPU executor and shared lifecycle journal. No HTTP route or new token scope.
import {githubReadHeaders} from './github-source.mjs';
import {quotaDelay} from './continuous-operations.mjs';
const KEY='native-autonomous-v1';
const FEEDBACK='native-autonomous-public-receipt-v1';
const PUBLIC_STATES=new Set(['AUTONOMOUS_POLICY_HOLD','QUOTA_HOLD','NO_QUALIFIED_REVIEWED_TRANSLATION','PROVIDER_ADMISSION_HOLD','ALREADY_CLAIMED','SUBMISSION_UNCERTAIN','SUBMITTED','RUNNING_OR_UNKNOWN','TERMINAL','AWAITING_FIRST_TICK','SCHEDULER_ERROR']);
const DAY=86400000;
const REPO='ahmednabeelshah/vincent-ai';
const STATE='research_state/public_evolution.json';
const REF='research/vincent-public-evolution-state';
const OPS=['rank','rate','widen','deepen','activation','features','curriculum'];
const realId=x=>Number.isSafeInteger(x)&&x>0;
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[0-9a-f]+$/.test(x);
const safe=(x,n)=>Number.isFinite(x)&&Math.abs(x)<=n;
const initial=()=>({version:1,attempts:[],pending:null,done:{},holdUntil:0,last:null});
const sha=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(x))),b=>b.toString(16).padStart(2,'0')).join('');
export function qualifying(state){
 if(state?.schema!==3||state.scope!=='PUBLIC_SYNTHETIC_ONLY'||!Number.isSafeInteger(state.total)||state.total<0||!state.stats||Object.values(state.stats).reduce((a,b)=>a+b.n,0)!==state.total)throw Error('evidence shape');
 return OPS.flatMap(op=>{
  const a=state.stats[op];if(!a)return [];
  if(!realId(a.n)||!Number.isSafeInteger(a.mechanism_wins??0)||(a.mechanism_wins??0)<0||(a.mechanism_wins??0)>a.n||!safe(a.mechanism_dev_sum??0,a.n)||!safe(a.mechanism_test_sum??0,a.n))throw Error('evidence counts');
  if(a.n<5||(a.mechanism_wins??0)<3||(a.mechanism_dev_sum??0)/a.n<.025||(a.mechanism_test_sum??0)/a.n<.025)return [];
  return [{mechanism:op,replicated_wins:a.mechanism_wins,trials:a.n,dev_gain:a.mechanism_dev_sum/a.n,test_gain:a.mechanism_test_sum/a.n}];
 }).sort((a,b)=>b.dev_gain-a.dev_gain||a.mechanism.localeCompare(b.mechanism));
}
// The owner installs this through the protected administrator control plane
// after validating live private storage/ACLs, free-only policy and exact CI.
// Never construct this binding from public issue content or caller parameters.
export function ownerPolicy(raw,now){
 try{
  if(typeof raw!=='string'||raw.length>16384)return null;
  const p=JSON.parse(raw);
  const continuous=p.schema==='vincent-native-autonomous-v2'&&p.expires===undefined;
  if((!continuous&&p.schema!=='vincent-native-autonomous-v1')||p.enabled!==true||p.paid_compute!==false||p.accelerator!=='CPU'||
   !['owner_reviewed','private_acl_verified','durable_checkpoint_verified','single_writer_verified','inventory_scope_attested'].every(k=>p[k]===true)||
   !Number.isSafeInteger(p.not_before)||p.not_before>now||(!continuous&&(!Number.isSafeInteger(p.expires)||now>=p.expires||p.expires-p.not_before>30*DAY))||
   !p.translations||Array.isArray(p.translations)||Object.keys(p.translations).length<1||Object.keys(p.translations).length>OPS.length)return null;
  for(const [op,a] of Object.entries(p.translations)){
   if(!OPS.includes(op)||!hex(a.commit,40)||!hex(a.digest,64)||!realId(a.ci_run)||!/^notebooks\/research\/cpu_[A-Za-z0-9_-]+\.py$/.test(a.path)||a.storage_admission_verified!==true)return null;
  }
  // The owner may explicitly queue reviewed read-only diagnostics independently
  // of proxy qualification. Never derive these entries from public evidence.
  if(p.explorations!==undefined){
   if(!Array.isArray(p.explorations))return null;
   const seen=new Set(Object.values(p.translations).map(a=>a.digest));
   for(const a of p.explorations){
    if(!a||a.kind!=='read_only_diagnostic'||a.owner_reviewed!==true||a.promotion_allowed!==false||
       !hex(a.commit,40)||!hex(a.digest,64)||!realId(a.ci_run)||!/^notebooks\/research\/cpu_[A-Za-z0-9_-]+\.py$/.test(a.path)||
       a.storage_admission_verified!==true||seen.has(a.digest))return null;
    seen.add(a.digest);
   }
  }
  // Adopt only the exact already-submitted, owner-attested translation. This
  // records its existing run; it never calls submit again.
  if(p.adopted!==undefined){
   const a=p.adopted,t=p.translations[a?.mechanism];
   if(!a||!t||!realId(a.run_id)||!realId(a.started_ms)||a.started_ms<p.not_before||a.started_ms>now||
      a.commit!==t.commit||a.digest!==t.digest||a.owner_reviewed!==true)return null;
  }
  return p;
 }catch{return null;}
}
async function readBounded(r,max){
 if(!r.ok)throw Error('public evidence HTTP '+r.status);
 const reader=r.body.getReader(),chunks=[];let n=0;
 try{for(;;){const q=await reader.read();if(q.done)break;n+=q.value.length;if(n>max)throw Error('bound');chunks.push(q.value);}
  const all=new Uint8Array(n);let off=0;for(const c of chunks){all.set(c,off);off+=c.length;}
  return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(all));
 }finally{await reader.cancel().catch(()=>{});}
}
export async function readPublic(fetcher=(...args)=>globalThis.fetch(...args),token){
 const url='https://api.github.com/repos/'+REPO+'/contents/'+STATE+'?ref='+encodeURIComponent(REF);
 const o=await readBounded(await fetcher(url,{headers:{...githubReadHeaders(token,'vincent-native-autonomous/1'),'Cache-Control':'no-cache','X-GitHub-Api-Version':'2022-11-28'},redirect:'error',signal:AbortSignal.timeout(10000)}),1500000);
 const raw=Uint8Array.from(atob(o.content.replace(/\s/g,'')),c=>c.charCodeAt(0));
 if(raw.length!==o.size||raw.length>1000000)throw Error('state size');
 const header=new TextEncoder().encode('blob '+raw.length+'\0'),joined=new Uint8Array(header.length+raw.length);
 joined.set(header);joined.set(raw,header.length);
 const pin=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-1',joined)),b=>b.toString(16).padStart(2,'0')).join('');
 if(pin!==o.sha)throw Error('state pin');
 return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
}
function envelope(a,action){return {request_id:a.digest.slice(0,32),workload_id:'research-cpu-v1',timeout_seconds:0,parameters:{action,commit:a.commit,path:a.path,ci_run:a.ci_run,digest:a.digest}};}
export function sanitizeTerminal(r,runId){
 const allowed=['SUCCESS','FAILED','CANCELED','TIMEDOUT','SKIPPED','INTERNAL_ERROR'];
 if(r?.run_id!==runId||r.terminal!==true||!allowed.includes(r.result))return null;
 const q=r.metrics??{},out={run_id:runId,result:r.result,actual_model:q.actual_model===true,
  full_parameters:q.full_parameters===617426443?617426443:null,
  checkpoint_committed:q.checkpoint_committed===true,parent_unchanged:q.parent_unchanged===true,
  eligible_research:false,provider_quota_denied:r.provider_quota_denied===true};
 for(const k of ['optimizer_steps','correct','tested','pair_both','pairs'])if(Number.isSafeInteger(q[k])&&q[k]>=0)out[k]=q[k];
 if(r.result==='SUCCESS'&&out.actual_model&&out.full_parameters===617426443&&out.checkpoint_committed&&out.parent_unchanged&&q.candidate_eligible===true&&out.optimizer_steps>0&&out.tested>0&&out.correct<=out.tested&&out.pairs>0&&out.pair_both<=out.pairs)out.eligible_research=true;
 return out;
}
export function nativeAutonomous(storage,{processCPU,lookup,publicRead=readPublic,clock=Date.now,publish=async()=>{},arm=async()=>false,quotaProbe=async()=>({available:false})}){
 const read=async()=>(await storage.get(KEY))??initial();
 const armSafe=async id=>{try{await arm(id);}catch{/* Never release a lease on monitor error. */}};
 async function report(result){
   // Only bounded internal state and numerical evidence are made readable.
   // Raw job output, private weights, policy, credentials and source are excluded.
   const record={schema:1,observed_at_ms:clock(),state:PUBLIC_STATES.has(result.state)?result.state:'SCHEDULER_ERROR'};
   if(OPS.includes(result.mechanism))record.mechanism=result.mechanism;
   await storage.put(FEEDBACK,record);
   try{await publish(result);}catch{}return result;
 }
 async function publicFeedback(){
   const last=(await storage.get(FEEDBACK))??{schema:1,observed_at_ms:null,state:'AWAITING_FIRST_TICK'};
   const s=await read(),r=Object.values(s.done).at(-1);
   const out={schema:1,observed_at_ms:realId(last.observed_at_ms)?last.observed_at_ms:null,state:PUBLIC_STATES.has(last.state)?last.state:'SCHEDULER_ERROR',
    attempts_24h:s.attempts.filter(t=>t>clock()-DAY).length,native_parameters:617426443,paid_compute:false};
   if(OPS.includes(last.mechanism))out.mechanism=last.mechanism;
   if(r&&r.state==='TERMINAL'&&realId(r.run_id)){
     const terminal={};
     for(const k of ['run_id','optimizer_steps','correct','tested','pair_both','pairs','full_parameters'])if(Number.isSafeInteger(r[k])&&r[k]>=0)terminal[k]=r[k];
     for(const k of ['actual_model','checkpoint_committed','parent_unchanged','eligible_research'])terminal[k]=r[k]===true;
     if(['SUCCESS','FAILED','CANCELED','TIMEDOUT','SKIPPED','INTERNAL_ERROR'].includes(r.result))terminal.result=r.result;
     if(OPS.includes(r.mechanism))terminal.mechanism=r.mechanism;
     out.last_terminal=terminal;
   }
   return out;
 }
 return {
  publicFeedback,
  reportError:()=>report({state:'SCHEDULER_ERROR'}),
  async status(){const s=await read();return {attempts_24h:s.attempts.filter(t=>t>clock()-DAY).length,pending:s.pending?{mechanism:s.pending.mechanism,run_id:s.pending.run_id}:null,last:s.last,hold_until:s.holdUntil};},
  async tick(rawPolicy){
   const now=clock(),s=await read(),p=ownerPolicy(rawPolicy,now);
   if(s.pending){
    // Reconcile previous submissions even if the permission expires. An unknown
    // or lost receipt is a permanent hold until the protected journal resolves it.
    if(!s.pending.run_id)return report({state:'SUBMISSION_UNCERTAIN',mechanism:s.pending.mechanism});
    await armSafe(s.pending.run_id);
    const result=sanitizeTerminal(await lookup(s.pending.run_id,s.pending),s.pending.run_id);
    if(!result)return report({state:'RUNNING_OR_UNKNOWN',run_id:s.pending.run_id,mechanism:s.pending.mechanism});
    if(s.pending.mechanism==='exploratory_diagnostic')result.eligible_research=false;
    const receipt={state:'TERMINAL',mechanism:s.pending.mechanism,...result};
    await storage.transaction(async tx=>{const q=await tx.get(KEY);if(q?.pending?.id!==s.pending.id)return;q.done[s.pending.id]=receipt;q.pending=null;q.last=receipt;if(result.provider_quota_denied){q.quotaBlocked=true;q.quotaChecks=0;q.holdUntil=quotaDelay(now);}await tx.put(KEY,q);});
    return report(result.provider_quota_denied?{state:'QUOTA_HOLD'}:receipt);
   }
   if(!p)return report({state:'AUTONOMOUS_POLICY_HOLD'});
   if(s.holdUntil>now)return report({state:'QUOTA_HOLD'});
   if(s.quotaBlocked){
    // A read-only readiness check is not evidence of available compute quota.
    // Only a trusted provider quota response may clear this hold.
    let proof;try{proof=await quotaProbe();}catch{}
    const available=proof?.available===true&&proof?.provider_verified===true;
    await storage.transaction(async tx=>{const q=await tx.get(KEY);if(!q?.quotaBlocked||q.pending)return;if(available){q.quotaBlocked=false;q.holdUntil=0;q.quotaChecks=0;}else{q.quotaChecks=(q.quotaChecks??0)+1;q.holdUntil=quotaDelay(now,q.quotaChecks,proof?.reset_at_ms);}await tx.put(KEY,q);});
    return report({state:available?'PROVIDER_ADMISSION_HOLD':'QUOTA_HOLD'});
   }
   // Reconcile the exact manually started predecessor before any new job.
   if(p.adopted){
    const a=p.adopted,i=await sha(a.mechanism+':'+a.digest);
    if(!s.done[i]){
     const claimed=await storage.transaction(async tx=>{
      const q=(await tx.get(KEY))??initial();
      if(q.pending||q.done[i])return false;
      q.attempts=q.attempts.filter(t=>t>now-DAY);
      if(a.started_ms>now-DAY)q.attempts.push(a.started_ms);
      q.pending={id:i,mechanism:a.mechanism,commit:a.commit,digest:a.digest,run_id:a.run_id};
      await tx.put(KEY,q);return true;
     });
     if(!claimed)return report({state:'ALREADY_CLAIMED'});
     await armSafe(a.run_id);
     return report({state:'RUNNING_OR_UNKNOWN',run_id:a.run_id,mechanism:a.mechanism});
    }
   }
   let choice,id;
   // A protected, explicitly reviewed read-only diagnostic is a scientific
   // investigation, not a qualifying learning mechanism or promotion.
   for(const a of p.explorations??[]){
    const i=await sha('exploratory_diagnostic:'+a.digest);
    if(!s.done[i]){choice={q:{mechanism:'exploratory_diagnostic'},a};id=i;break;}
   }
   if(!choice){
    let candidates;
    try{candidates=qualifying(await publicRead());}catch(e){
     console.warn('Native public evidence unavailable',/^public evidence HTTP [0-9]{3}$/.test(e?.message)?e.message:'state/transport validation');
     return report({state:'SCHEDULER_ERROR'});
    }
    for(const q of candidates){const a=p.translations[q.mechanism];if(!a)continue;
     const i=await sha(q.mechanism+':'+a.digest);
     if(!s.done[i]){choice={q,a};id=i;break;}}
   }
   if(!choice)return report({state:'NO_QUALIFIED_REVIEWED_TRANSLATION'});
   const prepared=await processCPU(envelope(choice.a,'prepare'));
   if(prepared?.status!=='READY'||prepared.accelerator!=='CPU'||prepared.paid_compute!==false||prepared.commit!==choice.a.commit||prepared.digest!==choice.a.digest)return report({state:'PROVIDER_ADMISSION_HOLD'});
   const claimed=await storage.transaction(async tx=>{
    const q=(await tx.get(KEY))??initial();
    q.attempts=q.attempts.filter(t=>t>now-DAY);
    if(q.pending||q.done[id]||q.holdUntil>now)return false;
    q.attempts.push(now);q.pending={id,mechanism:choice.q.mechanism,commit:choice.a.commit,digest:choice.a.digest,run_id:null};
    await tx.put(KEY,q);return true;
   });
   if(!claimed)return report({state:'ALREADY_CLAIMED'});
   const submitted=await processCPU(envelope(choice.a,'submit'));
   if(submitted?.status==='SUBMITTED'&&realId(submitted.run_id)&&submitted.registered===true&&submitted.settings_verified===true&&submitted.accelerator==='CPU'&&submitted.paid_compute===false){
    const receipt={state:'SUBMITTED',run_id:submitted.run_id,mechanism:choice.q.mechanism};
    await storage.transaction(async tx=>{const q=await tx.get(KEY);if(q?.pending?.id!==id)return;q.pending.run_id=submitted.run_id;q.last=receipt;await tx.put(KEY,q);});
    await armSafe(submitted.run_id);
    return report(receipt);
   }
   // Any uncertain failure stays reserved; never infer an idle provider from
   // timeout, HTTP failure or a missing run ID. No blind retries.
   return report({state:'SUBMISSION_UNCERTAIN',mechanism:choice.q.mechanism});
  }
 };
}
