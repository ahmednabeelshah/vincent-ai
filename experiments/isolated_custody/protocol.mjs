const enc=new TextEncoder();
const hex=b=>Array.from(new Uint8Array(b),x=>x.toString(16).padStart(2,"0")).join("");
const unhex=s=>{if(typeof s!=="string"||!/^(?:[0-9a-f]{2})+$/.test(s))throw Error("INVALID_HEX");return Uint8Array.from(s.match(/../g),x=>parseInt(x,16));};
const hash=s=>typeof s==="string"&&/^[0-9a-f]{64}$/.test(s);
const integer=(x,min=0)=>Number.isSafeInteger(x)&&x>=min;
const exact=(o,keys)=>o!==null&&typeof o==="object"&&!Array.isArray(o)&&Object.keys(o).sort().join("|")===keys.slice().sort().join("|");
export function canonical(v){
 if(v===null||typeof v==="boolean"||typeof v==="string")return JSON.stringify(v);
 if(typeof v==="number"&&Number.isSafeInteger(v))return String(v);
 if(Array.isArray(v))return "["+v.map(canonical).join(",")+"]";
 if(v&&typeof v==="object")return "{"+Object.keys(v).sort().map(k=>JSON.stringify(k)+":"+canonical(v[k])).join(",")+"}";
 throw Error("INVALID_CANONICAL");
}
const common=["schema","namespace","action","nonce","issued_at","expires_at"];
const fields={acquire:["run","capacity_bytes","expected_fence","expected_revision","expected_root"],commit:["run","fence","expected_revision","expected_root","manifest","used_bytes"],revoke:["run","fence"],recover:["target_nonce"]};
export function validate(b,now){
 if(!b||!Object.hasOwn(fields,b.action)||!exact(b,[...common,...fields[b.action]])||b.schema!=="vincent-fence-request-v1"||b.namespace!=="native-v9b"||!hash(b.nonce)||!integer(b.issued_at,1)||!integer(b.expires_at,1)||b.issued_at>now||b.expires_at<=now||b.expires_at-b.issued_at>3600)throw Error("INVALID_REQUEST");
 if(b.action==="recover"){if(!hash(b.target_nonce))throw Error("INVALID_TARGET");return;}
 if(typeof b.run!=="string"||!/^[1-9][0-9]{0,19}$/.test(b.run))throw Error("INVALID_RUN");
 if(b.action==="acquire"&&(!integer(b.capacity_bytes,1)||!integer(b.expected_fence)||!integer(b.expected_revision)))throw Error("INVALID_CAPACITY_OR_FENCE");
 if(b.action!=="acquire"&&!integer(b.fence,1))throw Error("INVALID_FENCE");
 if(["acquire","commit"].includes(b.action)&&b.expected_root!==null&&!hash(b.expected_root))throw Error("INVALID_ROOT");
 if(b.action==="commit"&&(!integer(b.expected_revision)||!hash(b.manifest)||!integer(b.used_bytes,1)))throw Error("INVALID_MANIFEST");
}
export async function authenticate(e,env,now=Math.floor(Date.now()/1000)){
 if(!exact(e,["body","signatures"]))throw Error("INVALID_ENVELOPE");
 validate(e.body,now);
 const roles=e.body.action==="acquire"||e.body.action==="commit"?["provider","owner","evaluator"]:["provider"];
 if(!exact(e.signatures,roles))throw Error("SIGNATURE_ROLES");
 const pins={provider:env.PROVIDER_PUBLIC_KEY,owner:env.OWNER_PUBLIC_KEY,evaluator:env.EVALUATOR_PUBLIC_KEY};
 if(!Object.values(pins).every(hash)||new Set(Object.values(pins)).size!==3)throw Error("INDEPENDENT_PINS_REQUIRED");
 const bytes=enc.encode("vincent-fence-request-v1\0"+canonical(e.body));
 for(const role of roles){
  const sig=unhex(e.signatures[role]);if(sig.length!==64)throw Error("INVALID_SIGNATURE");
  const key=await crypto.subtle.importKey("raw",unhex(pins[role]),"Ed25519",false,["verify"]);
  if(!await crypto.subtle.verify("Ed25519",key,sig,bytes))throw Error("SIGNATURE_FAILED");
 }
 // No default key or self-generated trust. Import admin-provisioned receipt PKCS8.
 if(!hash(env.RECEIPT_PUBLIC_KEY)||Object.values(pins).includes(env.RECEIPT_PUBLIC_KEY))throw Error("RECEIPT_KEY_REQUIRED");
 const signer=await crypto.subtle.importKey("pkcs8",unhex(env.RECEIPT_PRIVATE_PKCS8),"Ed25519",false,["sign"]);
 const verify=await crypto.subtle.importKey("raw",unhex(env.RECEIPT_PUBLIC_KEY),"Ed25519",false,["verify"]);
 const probe=enc.encode("vincent-fence-key-check-v1");
 if(!await crypto.subtle.verify("Ed25519",verify,await crypto.subtle.sign("Ed25519",signer,probe),probe))throw Error("RECEIPT_KEY_MISMATCH");
 return {body:e.body,signer};
}
export async function receiptSignature(receipt,key){
 return hex(await crypto.subtle.sign("Ed25519",key,enc.encode("vincent-fence-receipt-v1\0"+canonical(receipt))));
}
export function transition(old,b,now){
 validate(b,now);
 let s=old||{fence:0,revision:0,root:null,used_bytes:0,capacity_bytes:0,run:null,expires_at:0};
 if(b.action==="acquire"){
  if(s.run!==null&&s.expires_at>now)throw Error("LEASE_BUSY");
  if(b.expected_fence!==s.fence||b.expected_revision!==s.revision||b.expected_root!==s.root)throw Error("STALE_CAS");
  if(b.capacity_bytes<s.used_bytes)throw Error("CAPACITY_BELOW_USED");
  if(!integer(s.fence+1,1))throw Error("FENCE_EXHAUSTED");
  return {...s,fence:s.fence+1,capacity_bytes:b.capacity_bytes,run:b.run,expires_at:b.expires_at};
 }
 if(b.action==="recover")throw Error("READ_ONLY");
 if(s.run!==b.run||s.fence!==b.fence||s.expires_at<=now)throw Error("STALE_OR_EXPIRED_LEASE");
 if(b.action==="revoke"){
  if(!integer(s.fence+1,1))throw Error("FENCE_EXHAUSTED");
  return {...s,fence:s.fence+1,run:null,expires_at:0};
 }
 if(b.expected_revision!==s.revision||b.expected_root!==s.root)throw Error("STALE_CAS");
 if(b.used_bytes>s.capacity_bytes||b.used_bytes<s.used_bytes||b.manifest===s.root)throw Error("INVALID_RESERVATION_OR_ROOT");
 if(!integer(s.revision+1,1))throw Error("REVISION_EXHAUSTED");
 return {...s,revision:s.revision+1,root:b.manifest,used_bytes:b.used_bytes};
}
