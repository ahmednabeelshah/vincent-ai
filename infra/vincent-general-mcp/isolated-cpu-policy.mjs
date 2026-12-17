// Candidate policy only: no provider transport, deployment or authorization.
// Invoke from ONE existing atomic durable journal transaction after verified
// source/CI/owner/free-only checks. Never accept admission fields from callers.
export const CPU_CAP=2;
export const PROVIDER_TASK_CAP=5;
const HEX=/^[0-9a-f]{64}$/;
const SHA=/^[0-9a-f]{40}$/;
const ACTIVE=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const TERMINAL=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
const PINNED=Object.freeze({
  A:Object.freeze({commit:'7fd82109bb5a5be00e2d42c4ce451724f33314fa',path:'notebooks/research/cpu_r7_actual_mastery.py',notebook:'fd8f824cccb99df7c7d6dacbf73b0d3d7db57fd9d15d7ed8f75f16c9914e3d3b'}),
  B:Object.freeze({commit:'c6ab406aad3f1a3a02a78cff2e633c464e0eaecc',path:'notebooks/research/cpu_vincent_b_isolated.py',notebook:'a23ecf1079a21a7428f26056ec90239f327e9288fa7ea1802a6b851aa0556e32'})
});
const fail=(reason)=>({ok:false,reason});
const validID=(x)=>Number.isSafeInteger(x)&&x>0;
export function planIsolatedCPU(state,verified,inventory){
  // "verified" is constructed by trusted Worker from its immutable review
  // and pinned capability registry, not the MCP request.
  if(!state||!verified||!inventory||!Array.isArray(state.slots)||
     !Array.isArray(state.usedNotebookHashes)||!Array.isArray(inventory.runs))return fail('MALFORMED');
  if(state.legacyIdle!==true||state.legacyMigrationVerified!==true||
     state.gpuIdle!==true||state.unknownSubmission!==false)return fail('EXCLUSIVE_OR_UNRESOLVED');
  if(inventory.completeForRunner!==true)return fail('INVENTORY_UNVERIFIED');
  if(!Object.hasOwn(PINNED,verified.lineage))return fail('UNKNOWN_LINEAGE');
  const p=PINNED[verified.lineage];
  if(verified.commit!==p.commit||verified.path!==p.path||verified.notebook!==p.notebook||
     !SHA.test(verified.commit)||!HEX.test(verified.notebook))return fail('SOURCE_IDENTITY');
  if(verified.cpuOnly!==true||verified.freeOnly!==true||verified.ownerScope!==true||
     verified.sourceAndCIVerified!==true||verified.readOnlyParent!==true||
     verified.jobLocalScratch!==true||verified.persistentWrites!==false||
     verified.tasks!==1)return fail('WORKLOAD_CONFLICT');
  if(state.usedNotebookHashes.includes(verified.notebook))return fail('DUPLICATE_SOURCE');
  if(state.slots.some(s=>!Object.hasOwn(PINNED,s.lineage)||!['RESERVED','TRACKING'].includes(s.status)||
      s.notebook!==PINNED[s.lineage].notebook||
      s.status==='TRACKING'&&!validID(s.runId)))return fail('UNKNOWN_SLOT');
  if(new Set(state.slots.map(s=>s.lineage)).size!==state.slots.length||
     new Set(state.slots.map(s=>s.notebook)).size!==state.slots.length)return fail('SLOT_COLLISION');
  if(state.slots.some(s=>s.lineage===verified.lineage||s.notebook===verified.notebook))return fail('LINEAGE_BUSY');
  if(state.slots.some(s=>s.status==='RESERVED'))return fail('SUBMISSION_IN_PROGRESS');
  if(state.slots.length>=CPU_CAP)return fail('CPU_CAPACITY');
  const seen=new Set();
  for(const r of inventory.runs){
    if(!validID(r.runId)||seen.has(r.runId)||!ACTIVE.has(r.state)||r.tasks!==1)return fail('UNKNOWN_ACTIVE_RUN');
    seen.add(r.runId);
    if(!state.slots.some(s=>s.status==='TRACKING'&&s.runId===r.runId))return fail('UNKNOWN_ACTIVE_RUN');
  }
  if(state.slots.some(s=>s.status==='TRACKING'&&!seen.has(s.runId)))return fail('RECONCILIATION_REQUIRED');
  // One task per pinned job; pending reservations consume slots too.
  // Scope-limited inventory cannot establish global provider capacity; provider
  // still arbitrates admission and any refusal is authoritative, never retried.
  if(state.slots.length+1>PROVIDER_TASK_CAP)return fail('PROVIDER_TASK_CAP');
  return {ok:true,reservation:{lineage:verified.lineage,notebook:verified.notebook,status:'RESERVED'},requiresProviderAdmission:true};
}
export function reserveIsolatedCPU(state,verified,inventory){
  const decision=planIsolatedCPU(state,verified,inventory);
  if(!decision.ok)return decision;
  // Pure transition: persistence and serialization are the responsibility of
  // the production durable journal, not this module or a separate lane object.
  return {...decision,next:{...state,slots:[...state.slots,decision.reservation],
    usedNotebookHashes:[...state.usedNotebookHashes,verified.notebook]}};
}
export function registerIsolatedCPU(state,lineage,observed){
  if(!state||!Array.isArray(state.slots)||!observed||observed.providerReadVerified!==true||
     observed.settingsVerified!==true||!validID(observed.runId)||!ACTIVE.has(observed.state))return fail('REGISTRATION_UNVERIFIED');
  const s=state.slots.find(s=>s.lineage===lineage&&s.status==='RESERVED'&&s.notebook===observed.notebook);
  if(!s||state.slots.some(x=>x.runId===observed.runId))return fail('RUN_IDENTITY');
  return {ok:true,next:{...state,slots:state.slots.map(x=>x===s?{...s,status:'TRACKING',runId:observed.runId}:x)}};
}
export function terminalIsolatedCPU(state,lineage,observed){
  if(!state||!Array.isArray(state.slots)||!observed||observed.providerReadVerified!==true||
     !validID(observed.runId)||!TERMINAL.has(observed.state))return fail('TERMINAL_UNVERIFIED');
  const s=state.slots.find(s=>s.lineage===lineage&&s.status==='TRACKING'&&s.runId===observed.runId);
  if(!s)return fail('RUN_IDENTITY');
  return {ok:true,next:{...state,slots:state.slots.filter(x=>x!==s)}};
}
export const pinnedWorkloads=PINNED;
