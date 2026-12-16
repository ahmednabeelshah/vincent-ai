import {test} from 'node:test';
import assert from 'node:assert/strict';
import {nativeGateEnabled,NATIVE_GATE_KEYS,NATIVE_GATE_BINDING} from './native-gate-config.mjs';
import {nativeProfile} from './general-native-a10-contract.mjs';
const pack=flags=>({version:1,flags});
const flags=Object.fromEntries(NATIVE_GATE_KEYS.map((k,i)=>[k,i%2?'false':'true']));
const env=()=>({[NATIVE_GATE_BINDING]:pack({...flags})});
test('all 20 switches preserve both enabled and disabled legacy behavior in JSON, text and dual modes',()=>{
 for(const flip of [false,true]){
  const f=Object.fromEntries(Object.entries(flags).map(([k,v])=>[k,flip?(v==='true'?'false':'true'):v]));
  for(const k of NATIVE_GATE_KEYS)for(const e of [f,{[NATIVE_GATE_BINDING]:pack(f)},{[NATIVE_GATE_BINDING]:JSON.stringify(pack(f))},{...f,[NATIVE_GATE_BINDING]:pack(f)}])assert.equal(nativeGateEnabled(e,k),f[k]==='true');
 }
});
test('all native profile consumers use reviewed keys or independent preflight gate',()=>{
 for(const kind of ['a10','v10cpu','v10eval2recover','v10eval2retry','v10eval2','v10eval1','v10continue2','v10first','v10smoke','v10inventory','stage','pilot','arith','structured','digit','composition','allpeer','allpeer2','v7quality','v9brecovery','v10functional','v9retention','v8progressive']){
  const k=nativeProfile(kind).gate;assert(NATIVE_GATE_KEYS.includes(k)||k==='VINCENT_GENERAL_A10_PREFLIGHT_ENABLED');assert.equal(nativeGateEnabled({...env(),VINCENT_GENERAL_A10_PREFLIGHT_ENABLED:'true'},k),k==='VINCENT_GENERAL_A10_PREFLIGHT_ENABLED'||flags[k]==='true');
 }
});
test('malformed, missing, unknown, nonstring, conflicting and wrong-version configurations fail closed',()=>{
 const k=NATIVE_GATE_KEYS[0];const bad=[null,[],{},'invalid','x'.repeat(5121),{version:2,flags},{version:1,flags:{...flags,unknown:'true'}},{version:1,flags:{...flags,[k]:true}},{version:1,flags:Object.fromEntries(Object.entries(flags).slice(1))}];
 for(const b of bad)assert.equal(nativeGateEnabled({...flags,[NATIVE_GATE_BINDING]:b},k),false);
 assert.equal(nativeGateEnabled({...env(),[NATIVE_GATE_KEYS[1]]:'true'},k),false);
 assert.equal(nativeGateEnabled({},k),false);
 assert.equal(nativeGateEnabled({[k]:true},k),false);
});
test('nonconsolidated gate behavior is unchanged and credentials are not interpreted',()=>{
 const k='VINCENT_GENERAL_A10_PREFLIGHT_ENABLED';for(const v of ['true','false',true,undefined])assert.equal(nativeGateEnabled({[k]:v,[NATIVE_GATE_BINDING]:null},k),v==='true');
});
