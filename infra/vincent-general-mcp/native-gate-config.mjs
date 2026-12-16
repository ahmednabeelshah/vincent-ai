// Consolidate only the existing native gate switches; never credentials or policies.
export const NATIVE_GATE_KEYS=Object.freeze(['ALL_PEER','ALL_PEER_RETRY','ARITH','COMP','DIGIT','PILOT','STAGE','STRUCT','V10_CONTINUE2','V10_EVAL1','V10_EVAL2','V10_EVAL2_RETRY','V10_FIRST','V10_FUNCTIONAL','V10_INVENTORY','V10_SMOKE','V7_QUALITY','V8_PROGRESSIVE','V9B_RECOVERY','V9_RETENTION'].map(k=>'VINCENT_GENERAL_NATIVE_'+k+'_ENABLED'));
export const NATIVE_GATE_BINDING='VINCENT_GENERAL_NATIVE_GATES_V1';
const keySet=new Set(NATIVE_GATE_KEYS);
export function nativeGateEnabled(env,key){
 if(!keySet.has(key))return env[key]==='true';
 const raw=env[NATIVE_GATE_BINDING];
 if(raw===undefined)return env[key]==='true';
 // Native JSON binding; accept an equivalent bounded text value for migration tests.
 try{
  const p=typeof raw==='string'&&raw.length<=5120?JSON.parse(raw):raw;
  if(!p||typeof p!=='object'||Array.isArray(p)||Object.keys(p).sort().join(',')!=='flags,version'||p.version!==1)return false;
  const f=p.flags;
  if(!f||typeof f!=='object'||Array.isArray(f)||Object.keys(f).length!==NATIVE_GATE_KEYS.length)return false;
  for(const k of NATIVE_GATE_KEYS){
   if(!Object.hasOwn(f,k)||(f[k]!=='true'&&f[k]!=='false'))return false;
   if(env[k]!==undefined&&env[k]!==f[k])return false;
  }
  return f[key]==='true';
 }catch{return false;}
}
