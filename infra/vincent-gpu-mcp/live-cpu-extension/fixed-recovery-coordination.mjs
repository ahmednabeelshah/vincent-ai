import {activeInventory} from './cpu-acquisition.mjs';
const terminal=s=>['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(s);
const positive=n=>Number.isSafeInteger(n)&&n>0;
// Existing reviewed fixed workflows retain all checks. Only their submit transport
// is wrapped. This prevents those historical launch paths racing General.
export function coordinatedFixedApi(api,registry,expectedName){
 if(!api||!registry||typeof expectedName!=='string')throw Error('Fixed coordinator missing');
 return {...api,async submit(body){
  if(body?.run_name!==expectedName||!/^[a-f0-9]{64}$/.test(body.idempotency_token??'')||!Number.isSafeInteger(body.timeout_seconds)||body.timeout_seconds<1||body.timeout_seconds>43200)throw Error('Fixed run identity mismatch');
  const key=body.idempotency_token;
  const current=await registry.evaluationState(key);
  if(current.kind==='existing'){
   const old=await registry.lookup(current.run_id),r=await api.getRun(current.run_id);
   if(old?.id!==key||old.grant?.kind!=='coordinated-fixed-recovery'||old.grant?.name!==expectedName||r?.run_id!==current.run_id||r.run_name!==expectedName)throw Error('Fixed run ownership mismatch');
   return {run_id:current.run_id};
  }
  if(current.kind!=='available'||(await activeInventory(api)).length)throw Error('Shared launch hold');
  const c=await registry.claim({id:key,grant:{kind:'coordinated-fixed-recovery',name:expectedName}});
  if(c.kind!=='claimed')throw Error('Shared launch hold');
  if((await activeInventory(api)).length)throw Error('Shared launch reconciliation required');
  const r=await api.submit(body);
  if(!positive(r?.run_id))throw Error('Ambiguous fixed submission');
  await registry.record(key,r.run_id);
  return r;
 }};
}
export async function finishFixed(api,registry,runId,expectedName){
 const p=await registry.lookup(runId);
 // Historical runs may predate the registry. Never alter them.
 if(!p||p.grant?.kind!=='coordinated-fixed-recovery'||p.grant.name!==expectedName)return false;
 const r=await api.getRun(runId);
 if(r?.run_id!==runId||r.run_name!==expectedName||!terminal(r.state?.life_cycle_state)||!Array.isArray(r.tasks)||!r.tasks.length||r.has_more===true||r.next_page_token||!r.tasks.every(t=>terminal(t.state?.life_cycle_state)))return false;
 await registry.finish(p.id,runId);return true;
}
