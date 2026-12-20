import test from "node:test";
import assert from "node:assert/strict";
import {transition,authenticate,canonical,receiptSignature} from "./protocol.mjs";
const now=1000, h=x=>x.repeat(64), common={schema:"vincent-fence-request-v1",namespace:"native-v9b",nonce:h("a"),issued_at:now,expires_at:now+30};
const acquire={...common,action:"acquire",run:"100",capacity_bytes:4096,expected_fence:0,expected_revision:0,expected_root:null};
const commit={...common,nonce:h("b"),action:"commit",run:"100",fence:1,expected_revision:0,expected_root:null,manifest:h("c"),used_bytes:4096};
test("exclusive lease, CAS, stale replay, expiry, capacity, monotonic fence",()=>{
 let s=transition(null,acquire,now);assert.equal(s.fence,1);
 assert.throws(()=>transition(s,acquire,now),/LEASE_BUSY/);
 assert.throws(()=>transition(s,{...commit,used_bytes:4097},now),/INVALID_RESERVATION/);
 s=transition(s,commit,now);assert.equal(s.revision,1);
 assert.throws(()=>transition(s,commit,now),/STALE_CAS/);
 assert.throws(()=>transition(s,{...commit,expires_at:now+60},now+30),/STALE_OR_EXPIRED/);
 const rev=transition(s,{...common,action:"revoke",run:"100",fence:1},now);assert.equal(rev.fence,2);
 assert.throws(()=>transition(rev,commit,now),/STALE_OR_EXPIRED/);
 const next=transition(rev,{...acquire,run:"200",expected_fence:2,expected_revision:1,expected_root:h("c")},now);
 assert.equal(next.fence,3);assert.equal(next.root,h("c"));
});
test("fail closed missing authority, unexpected fields, repeated key pins",async()=>{
 await assert.rejects(authenticate({body:acquire,signatures:{provider:"00",owner:"00",evaluator:"00"}},{},now),/INDEPENDENT_PINS/);
 assert.throws(()=>transition(null,{...acquire,free_capacity_verified:true},now),/INVALID_REQUEST/);
});
test("independent disposable fixture keys; exact signature and tamper rejection",async()=>{
 const roles=["provider","owner","evaluator","receipt"],pairs={},env={};
 const hex=b=>Buffer.from(b).toString("hex"); const e=new TextEncoder();
 for(const role of roles){pairs[role]=await crypto.subtle.generateKey("Ed25519",true,["sign","verify"]);env[role.toUpperCase()+"_PUBLIC_KEY"]=hex(await crypto.subtle.exportKey("raw",pairs[role].publicKey));}
 env.RECEIPT_PRIVATE_PKCS8=hex(await crypto.subtle.exportKey("pkcs8",pairs.receipt.privateKey));
 const signatures={};for(const role of roles.slice(0,3))signatures[role]=hex(await crypto.subtle.sign("Ed25519",pairs[role].privateKey,e.encode("vincent-fence-request-v1\0"+canonical(acquire))));
 const {signer}=await authenticate({body:acquire,signatures},env,now);
 const receipt={state:transition(null,acquire,now)};const sig=await receiptSignature(receipt,signer);
 assert.equal(await crypto.subtle.verify("Ed25519",pairs.receipt.publicKey,Buffer.from(sig,"hex"),e.encode("vincent-fence-receipt-v1\0"+canonical(receipt))),true);
 await assert.rejects(authenticate({body:{...acquire,capacity_bytes:8192},signatures},env,now),/SIGNATURE_FAILED/);
});
