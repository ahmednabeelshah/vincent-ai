// Protected scheduler support. No provider credentials or raw errors leave this module.
const DAY=86400000, HOUR=3600000, KEY='vincent-v5-notices-v1';
const STATES=new Set(['AUTONOMOUS_POLICY_HOLD','QUOTA_HOLD','NO_QUALIFIED_REVIEWED_TRANSLATION','PROVIDER_ADMISSION_HOLD','ALREADY_CLAIMED','SUBMISSION_UNCERTAIN','SUBMITTED','RUNNING_OR_UNKNOWN','TERMINAL','AWAITING_FIRST_TICK','SCHEDULER_ERROR']);
const URGENT=new Set(['AUTONOMOUS_POLICY_HOLD','QUOTA_HOLD','SUBMISSION_UNCERTAIN','SCHEDULER_ERROR','PROVIDER_ADMISSION_HOLD']);
const id=x=>Number.isSafeInteger(x)&&x>0;
export function providerQuotaDenied(run){
 // Only authenticated terminal provider responses; never treat HTTP 429, auth, or generic failure as compute quota.
 if(!['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(run?.state?.life_cycle_state))return false;
 if(run?.state?.result_state==='SUCCESS')return false;
 const messages=[run?.state?.state_message,...(Array.isArray(run?.tasks)?run.tasks.map(t=>t?.state?.state_message):[])];
 return messages.some(m=>typeof m==='string'&&/gpu-quota-denied|\bquota (?:exceeded|exhausted)\b|\b(?:daily|monthly|free edition) (?:compute )?quota\b/i.test(m));
}
export function quotaDelay(now,previous=0,resetAt=null){
 // Provider reset timestamp, when authenticated, is authoritative. Otherwise
 // back off without claiming a reset or making a new compute request.
 return Math.max(now+HOUR,Number.isSafeInteger(resetAt)&&resetAt>now?resetAt:now+Math.min(DAY,HOUR*2**Math.min(5,Math.max(0,previous))));
}
export function notice(feedback,now){
 const state=STATES.has(feedback?.state)?feedback.state:'SCHEDULER_ERROR';
 const last=feedback?.last_terminal??{};
 const result=['SUCCESS','FAILED','CANCELED','TIMEDOUT','SKIPPED','INTERNAL_ERROR'].includes(last.result)?last.result:'unavailable';
 const day=new Date(now+19800000).toISOString().slice(0,10);
 const report=['Vincent AI — '+day+' IST','Controller: '+state,'Free compute only; original checkpoint protected.'];
 if(id(last.run_id))report.push('Last terminal run: '+last.run_id+' ('+result+')');
 if(Number.isSafeInteger(last.optimizer_steps)&&last.optimizer_steps>=0)report.push('Optimizer steps: '+last.optimizer_steps);
 if(Number.isSafeInteger(last.correct)&&id(last.tested)&&last.correct>=0&&last.correct<=last.tested)report.push('Reported accuracy: '+last.correct+'/'+last.tested+' (not independently qualified)');
 report.push('Checkpoint promotion is independently reviewed.');
 if(state==='QUOTA_HOLD')report.push('Waiting for provider quota evidence; no blind compute retry.');
 if(state==='SCHEDULER_ERROR'||state==='PROVIDER_ADMISSION_HOLD')report.push('Check protected connection and admission if persistent.');
 if(state==='SUBMISSION_UNCERTAIN')report.push('Reconcile existing job; do not resubmit.');
 return {day,state,urgent:URGENT.has(state),text:report.join('\n')};
}
export async function telegramNotice(storage,env,feedback,{now=Date.now(),fetcher=globalThis.fetch}={}){
 const token=env.VINCENT_TELEGRAM_BOT_TOKEN,chat=env.VINCENT_TELEGRAM_CHAT_ID;
 if(typeof token!=='string'||!/^\d+:[A-Za-z0-9_-]{20,}$/.test(token)||typeof chat!=='string'||!/^\d{1,20}$/.test(chat))return 'NOT_CONFIGURED';
 const n=notice(feedback,now);
 // Reserve before sending, so overlapping ticks cannot double send. No automatic
 // re-send after ambiguous outcome; next daily report remains eligible.
 const claim=await storage.transaction(async tx=>{
  const old=await tx.get(KEY)??{};
  const daily=old.day!==n.day,urgent=n.urgent&&old.state!==n.state;
  const recovery=URGENT.has(old.state)&&!n.urgent;
  if(!daily&&!urgent&&!recovery){if(old.state!==n.state)await tx.put(KEY,{...old,state:n.state});return false;}
  await tx.put(KEY,{day:n.day,state:n.state,attempted_at:now,status:'PENDING'});return true;
 });
 if(!claim)return 'UNCHANGED';
 let outcome='DELIVERY_UNKNOWN';
 try{
  const r=await fetcher('https://api.telegram.org/bot'+token+'/sendMessage',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({chat_id:chat,text:n.text}),redirect:'error',signal:AbortSignal.timeout(10000)});
  const body=await r.json();outcome=r.ok&&body?.ok===true?'SENT':'REJECTED';
 }catch{/* Never expose token-bearing URL, body, or provider exception. */}
 await storage.transaction(async tx=>{const old=await tx.get(KEY);if(old?.attempted_at===now)await tx.put(KEY,{...old,status:outcome});});
 return outcome;
}
