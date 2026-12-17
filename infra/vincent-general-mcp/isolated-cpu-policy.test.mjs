import test from 'node:test';
import assert from 'node:assert/strict';
import {pinnedWorkloads as p,reserveIsolatedCPU as reserve,registerIsolatedCPU as register,terminalIsolatedCPU as terminal} from './isolated-cpu-policy.mjs';
const state=()=>({legacyIdle:true,legacyMigrationVerified:true,gpuIdle:true,unknownSubmission:false,slots:[],usedNotebookHashes:[]});
const v=(lineage)=>({lineage,...p[lineage],cpuOnly:true,freeOnly:true,ownerScope:true,sourceAndCIVerified:true,readOnlyParent:true,jobLocalScratch:true,persistentWrites:false,tasks:1});
const inv=(...runs)=>({completeForRunner:true,runs});
const active=(runId)=>({runId,state:'RUNNING',tasks:1});
const obs=(lineage,runId)=>({...active(runId),notebook:p[lineage].notebook,settingsVerified:true,providerReadVerified:true});
function aRunning(){
  const a=reserve(state(),v('A'),inv());assert.equal(a.ok,true);
  const t=register(a.next,'A',obs('A',101));assert.equal(t.ok,true);return t.next;
}
test('two tracked lineages allowed; B completion preserves A and both dedupe histories',()=>{
  const a=aRunning();const b=reserve(a,v('B'),inv(active(101)));assert.equal(b.ok,true);
  const both=register(b.next,'B',obs('B',102));assert.equal(both.ok,true);assert.equal(both.next.slots.length,2);
  const done=terminal(both.next,'B',{runId:102,state:'TERMINATED',providerReadVerified:true});
  assert.equal(done.ok,true);assert.equal(done.next.slots[0].runId,101);assert.equal(done.next.usedNotebookHashes.length,2);
  assert.equal(reserve(done.next,v('B'),inv(active(101))).reason,'DUPLICATE_SOURCE');
});
test('reverse ordering works',()=>{
  const b=reserve(state(),v('B'),inv());const r=register(b.next,'B',obs('B',102));
  assert.equal(reserve(r.next,v('A'),inv(active(102))).ok,true);
});
test('unregistered or uncertain submission serializes provider submission',()=>{
  const a=reserve(state(),v('A'),inv());assert.equal(reserve(a.next,v('B'),inv()).reason,'SUBMISSION_IN_PROGRESS');
  assert.equal(reserve({...aRunning(),unknownSubmission:true},v('B'),inv(active(101))).ok,false);
});
test('legacy or GPU conflict blocks; no bypass of unresolved current lease',()=>{
  for(const key of ['legacyIdle','legacyMigrationVerified','gpuIdle'])
    assert.equal(reserve({...state(),[key]:false},v('B'),inv()).reason,'EXCLUSIVE_OR_UNRESOLVED');
});
test('unknown or missing active provider run blocks',()=>{
  assert.equal(reserve(aRunning(),v('B'),inv(active(101),active(999))).reason,'UNKNOWN_ACTIVE_RUN');
  assert.equal(reserve(aRunning(),v('B'),inv()).reason,'RECONCILIATION_REQUIRED');
  assert.equal(reserve(aRunning(),v('B'),{...inv(active(101)),completeForRunner:false}).reason,'INVENTORY_UNVERIFIED');
});
test('workload scope and exact source must be trusted',()=>{
  for(const key of ['cpuOnly','freeOnly','ownerScope','sourceAndCIVerified','readOnlyParent','jobLocalScratch'])
    assert.equal(reserve(state(),{...v('A'),[key]:false},inv()).ok,false);
  assert.equal(reserve(state(),{...v('A'),persistentWrites:true},inv()).ok,false);
  assert.equal(reserve(state(),{...v('A'),tasks:2},inv()).ok,false);
  assert.equal(reserve(state(),{...v('A'),commit:'a'.repeat(40)},inv()).reason,'SOURCE_IDENTITY');
});
test('no duplicate notebook or repeated lineage',()=>{
  assert.equal(reserve(aRunning(),v('A'),inv(active(101))).reason,'DUPLICATE_SOURCE');
  const a=aRunning();assert.equal(reserve({...a,usedNotebookHashes:[]},v('A'),inv(active(101))).reason,'LINEAGE_BUSY');
});
test('registration and terminal identity cannot be spoofed by wrong run or stale state',()=>{
  const a=reserve(state(),v('A'),inv());
  assert.equal(register(a.next,'A',{...obs('A',101),settingsVerified:false}).ok,false);
  assert.equal(register(a.next,'A',{...obs('B',101)}).ok,false);
  const r=aRunning();assert.equal(terminal(r,'A',{runId:102,state:'TERMINATED',providerReadVerified:true}).ok,false);
  assert.equal(terminal(r,'A',{runId:101,state:'RUNNING',providerReadVerified:true}).ok,false);
  assert.equal(terminal(r,'A',{runId:101,state:'TERMINATED',providerReadVerified:false}).ok,false);
});
