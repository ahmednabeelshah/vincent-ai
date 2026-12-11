// Offline schema review only. This module neither issues nor accepts live authorization.
// Do not wire into a submit path: trusted administrator provenance, SHA-256 verification,
// complete live inventory, ACL/budget verification and durable lease are separately required.
// The four-hour cap is a proposed review bound, not an approved runtime or execution grant.
export const PIN = Object.freeze({
  "account": "secondary",
  "model": "gpt-oss-20b",
  "stage": "validate",
  "platform": "a10g",
  "profile": "gptoss_a10g_quality",
  "commit": "2d655bd8f8f577d6ce64ed271ed3da45726df239",
  "notebook_blob": "fdb43ca6c72dea09a0c17034fd89f062a6602813",
  "config_blob": "0ceae3d98ebc367d63d201e5a15f073c80e46be5",
  "max_gpu": 1,
  "paid_resources": false,
  "max_retries": 0,
  "fallback": false
});
export function reviewGrant(raw,now){
  const reject=reason=>Object.freeze({valid:false,reason,executable:false});
  if(!Number.isSafeInteger(now)||now<0)return reject("INVALID_CLOCK");
  if(typeof raw!=="string"||raw.length>4096)return reject("INVALID_DOCUMENT");
  let g;try{g=JSON.parse(raw)}catch{return reject("INVALID_DOCUMENT")}
  if(!g||typeof g!=="object"||Array.isArray(g))return reject("INVALID_DOCUMENT");
  const keys=[...Object.keys(PIN),"not_before","expires","timeout_seconds"];
  if(Object.keys(g).sort().join("|")!==keys.sort().join("|"))return reject("UNEXPECTED_FIELDS");
  for(const [k,v] of Object.entries(PIN))if(g[k]!==v)return reject("PIN_MISMATCH");
  if(!Number.isSafeInteger(g.not_before)||!Number.isSafeInteger(g.expires)||
     g.not_before<0||g.expires<=g.not_before||g.expires-g.not_before>86400||
     now<g.not_before||now>=g.expires)return reject("INVALID_WINDOW");
  if(!Number.isSafeInteger(g.timeout_seconds)||g.timeout_seconds<600||
     g.timeout_seconds>14400||g.timeout_seconds>g.expires-now)return reject("INVALID_TIMEOUT");
  return Object.freeze({valid:true,reason:"SCHEMA_ONLY",executable:false});
}
