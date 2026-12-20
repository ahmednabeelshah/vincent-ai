import test from "node:test";
import assert from "node:assert/strict";
import {transition,authenticate,canonical,receiptSignature,verifyReceipt} from "./protocol.mjs";
import {fixture} from "./test-fixture.mjs";
const now=1000, h=x=>x.repeat(64), common={schema:"vincent-fence-request-v1",namespace:"native-v9b",authority_id:h("f"),nonce:h("a"),issued_at:now,expires_at:now+30};
const acquire={...common,action:"acquire",run:"100",capacity_bytes:4096,capacity_evidence:h("d"),expected_fence:0,expected_revision:0,expected_root:null};
const commit={...common,nonce:h("b"),action:"commit",run:"100",fence:1,expected_revision:0,expected_root:null,manifest:h("c"),checkpoint_evidence:h("e"),used_bytes:4096};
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
 await assert.rejects(authenticate({body:acquire,signatures:{provider:"00",owner:"00",evaluator:"00"}},{},now),/INDEPENDENT_ROOT_REQUIRED/);
 assert.throws(()=>transition(null,{...acquire,free_capacity_verified:true},now),/INVALID_REQUEST/);
});
test("independently pinned root certificate, role separation, signed receipt and tamper rejection",async()=>{
 const f=await fixture(now);
 const b=f.body("acquire",{run:"123",capacity_bytes:4096,capacity_evidence:h("d"),expected_fence:0,expected_revision:0,expected_root:null},now);
 const signed=await f.sign(b);
 const {signer}=await authenticate(signed,f.env,now);
 const receipt={schema:"vincent-fence-receipt-v1",request:b,state:transition(null,b,now),observed_at:now};
 const signature=await receiptSignature(receipt,signer);
 assert.deepEqual(await verifyReceipt({receipt,signature},f.cert,f.root,b,now),receipt);
 await assert.rejects(authenticate({...signed,body:{...b,capacity_bytes:8192}},f.env,now),/SIGNATURE_FAILED/);
 await assert.rejects(authenticate(signed,{...f.env,ROOT_PUBLIC_KEY:h("0")},now),/ROOT_SIGNATURE_FAILED/);
 await assert.rejects(authenticate(signed,{...f.env,AUTHORITY_CERTIFICATE:JSON.stringify({...f.cert,epoch:2})},now),/ROOT_SIGNATURE_FAILED/);
 await assert.rejects(verifyReceipt({receipt:{...receipt,state:{...receipt.state,fence:999}},signature},f.cert,f.root,b,now),/RECEIPT_SIGNATURE_FAILED/);
 await assert.rejects(verifyReceipt({receipt,signature},f.cert,f.root,{...b,nonce:h("0")},now),/INVALID_RECEIPT/);
});
