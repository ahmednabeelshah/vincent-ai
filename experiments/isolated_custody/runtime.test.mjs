import test from "node:test";
import assert from "node:assert/strict";
import {Miniflare} from "miniflare";
import {mkdtemp,rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {fileURLToPath} from "node:url";
import {spawnSync} from "node:child_process";
import {createHash} from "node:crypto";
import {canonical} from "./protocol.mjs";
import {fixture,hash,sec} from "./test-fixture.mjs";
import {verifyReceipt} from "./protocol.mjs";
test("workerd real SQLite transactions: concurrent CAS, lease, replay, recovery, revocation", {timeout:60000}, async()=>{
 const f=await fixture(),dir=await mkdtemp(join(tmpdir(),"custody-synthetic-"));
 const launch=()=>new Miniflare({modules:true,scriptPath:fileURLToPath(new URL("./runtime-driver.mjs",import.meta.url)),compatibilityDate:"2025-10-11",bindings:f.env,durableObjects:{CUSTODY:{className:"Custody",useSQLite:true}},durableObjectsPersist:dir});
 let mf=launch();
 const invoke=async b=>{
  const r=await mf.dispatchFetch("http://fixture.invalid",{method:"POST",body:JSON.stringify(await f.sign(b))});
  return {status:r.status,data:await r.json(),body:b};
 };
 const verify=async r=>{
  assert.equal(r.status,200,JSON.stringify(r.data));return verifyReceipt(r.data,f.cert,f.root,r.body);
 };
 const reject=async(b,pattern)=>{const r=await invoke(b);assert.equal(r.status,409);assert.match(r.data.error,pattern);};
 const acquire=(run,fence=0,revision=0,root=null,ttl=30)=>f.body("acquire",{run,capacity_evidence:hash("e"),capacity_bytes:5000,expected_fence:fence,expected_revision:revision,expected_root:root},sec(),ttl);
 try{
  const first=await Promise.all([invoke(acquire("100")),invoke(acquire("200"))]);
  assert.deepEqual(first.map(r=>r.status).sort(),[200,409]);
  const winner=first.find(r=>r.status===200),run=winner.body.run;
  assert.match(first.find(r=>r.status===409).data.error,/LEASE_BUSY/);
  assert.equal((await verify(winner)).state.fence,1);
  const inspect=f.body("inspect",{run,fence:1});assert.equal((await verify(await invoke(inspect))).state.run,run);
  await reject(winner.body,/REPLAY/);
  const commit=(m,revision,root,extra={})=>f.body("commit",{run,fence:1,expected_revision:revision,expected_root:root,manifest:hash(m),checkpoint_evidence:hash("f"),used_bytes:4096,...extra});
  await reject(commit("a",0,null,{used_bytes:5001}),/INVALID_RESERVATION/);
  const writes=await Promise.all([invoke(commit("a",0,null)),invoke(commit("b",0,null))]);
  assert.deepEqual(writes.map(r=>r.status).sort(),[200,409]);
  const accepted=writes.find(r=>r.status===200),root=accepted.body.manifest;
  assert.match(writes.find(r=>r.status===409).data.error,/STALE_CAS/);
  const out=await verify(accepted);
  assert.equal(out.state.revision,1);
  const second=await invoke(commit("c",1,root));await verify(second);
  await reject(commit(root[0],2,hash("c")),/IMMUTABLE_MANIFEST/);
  const revoke=f.body("revoke",{run,fence:1});assert.equal((await verify(await invoke(revoke))).state.fence,2);
  await reject(commit("d",2,hash("c")),/STALE_OR_EXPIRED_LEASE/);
  await reject(f.body("inspect",{run,fence:1}),/STALE_OR_EXPIRED_LEASE/);
  await reject(acquire(run,2,2,hash("c")),/DUPLICATE_RUN/);
  await mf.dispose();mf=launch();
  const recovered=await invoke(f.body("recover",{target_nonce:accepted.body.nonce}));
  assert.equal(recovered.status,200);
  assert.deepEqual(await verifyReceipt(recovered.data,f.cert,f.root,accepted.body),out);
  await reject(accepted.body,/REPLAY/);
  await reject(acquire("300",2,1,root),/STALE_CAS/);
  const lease=await invoke(acquire("300",2,2,hash("c"),2));
  assert.equal((await verify(lease)).state.fence,3);
  await new Promise(r=>setTimeout(r,2200));
  await reject(commit("d",2,hash("c"),{run:"300",fence:3}),/STALE_OR_EXPIRED_LEASE/);
  await reject(f.body("inspect",{run:"300",fence:3}),/STALE_OR_EXPIRED_LEASE/);
  assert.equal((await verify(await invoke(acquire("400",3,2,hash("c"))))).state.fence,4);
 }finally{await mf.dispose();await rm(dir,{force:true,recursive:true});}
});

test("Python independently verifies actual workerd fence challenge + provider-signed capacity claim", {timeout:30000}, async()=>{
 const f=await fixture(),t=sec();
 const mf=new Miniflare({modules:true,scriptPath:fileURLToPath(new URL("./runtime-driver.mjs",import.meta.url)),compatibilityDate:"2025-10-11",bindings:f.env,durableObjects:{CUSTODY:{className:"Custody",useSQLite:true}}});
 try {
  const claim={schema:"vincent-provider-custody-v1",purpose:"fixture",campaign:hash("a"),parent:hash("b"),commit:"c".repeat(40),review_digest:hash("d"),job_id:500,run_id:"501",fence:1,capacity_bytes:5000,issued_at:t,expires_at:t+30,table:"synthetic",volume:"synthetic",free_compute:true,private_acl_verified:true,free_capacity_verified:true,capacity_reserved:true,registered_run:true,exclusive_writer:true};
  const bytes=Buffer.from(canonical(claim));
  const capacity_evidence=createHash("sha256").update(bytes).digest("hex");
  const provider_signature=Buffer.from(await crypto.subtle.sign("Ed25519",f.pairs.provider.privateKey,bytes)).toString("hex");
  const invoke=async b=>{
    const resp=await mf.dispatchFetch("http://fixture.invalid",{method:"POST",body:JSON.stringify(await f.sign(b))});
    assert.equal(resp.status,200);return resp.json();
  };
  await invoke(f.body("acquire",{run:"501",capacity_evidence,capacity_bytes:5000,expected_fence:0,expected_revision:0,expected_root:null},t,30));
  const expected_request=f.body("inspect",{run:"501",fence:1},sec(),30);
  const result=await invoke(expected_request);
  const py=spawnSync(process.env.CUSTODY_PYTHON||"python3",[fileURLToPath(new URL("./verify_live_fixture.py",import.meta.url))],{
     input:JSON.stringify({result,certificate:f.cert,pinned_root:f.root,expected_request,provider_claim:claim,provider_signature,expected_claim:claim,now:sec()}),encoding:"utf8",timeout:20000
  });
  assert.equal(py.status,0,py.stderr||String(py.error));
  console.log(py.stdout.trim());
 }finally{await mf.dispose();}
});
