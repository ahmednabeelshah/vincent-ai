
import { readFile } from "node:fs/promises";
import { createHash, timingSafeEqual } from "node:crypto";
import assert from "node:assert/strict";
import { test } from "node:test";
import { responseFor, negotiate } from "./advisory-core.mjs";
import { makeHandler, readLatest, tokenMatches } from "./advisory-http.mjs";
const schema=JSON.parse(await readFile(new URL("../../docs/contracts/vincent.rupaiyya.advisory.v1.schema.json",import.meta.url),"utf8"));
const fixture=JSON.parse(await readFile(new URL("../../docs/contracts/examples/advisory_v1_real_20261209.json",import.meta.url),"utf8"));
async function runPolicyChecks({makeHandler,responseFor,negotiate,schema,fixture}){
 let passed=[];const same=(a,b,label)=>{if(a!==b)throw Error(label+": "+String(a)+" != "+String(b));};
 const token="test_only_".padEnd(43,"x"),now=fixture.meta.as_of_ms+60000;
 let reads=0,auths=0;
 const allow={limit:async()=>({success:true})},deny={limit:async()=>({success:false})},broken={limit:async()=>{throw Error("internal-only");}};
 const env={VINCENT_APP_TOKEN_SHA256:"a".repeat(64),ADVISORY_REPORT:{get(){}},AUTH_RATE:allow,FAIL_RATE:allow};
 const h=makeHandler({schema,responseFor,negotiate,now:()=>now,authenticate:async t=>{auths++;return t===token;},readReport:async()=>{reads++;return fixture;}});
 const auth={authorization:"Bearer "+token};
 function request(method="GET",headers={},query="",path="/v1/rupaiyya/advisory"){return {path,method,query,headers:{has:k=>Object.hasOwn(headers,k),get:k=>headers[k]??null}};}
 async function check(name,r,status,e=env,read=false){const before=reads;const x=await h(r,e);same(x.status,status,name);same(reads-before,read?1:0,name+" reads");passed.push(name);return x;}
 await check("health locked",request("GET",{},"","/health"),503,{});
 await check("health configured",request("GET",{},"","/health"),200);
 await check("unknown path",request("GET",auth,"","/nope"),404);
 await check("reject browser origin",request("GET",{...auth,origin:"null"}),403);
 await check("OPTIONS",request("OPTIONS"),204);
 for(const m of ["POST","PUT","PATCH","DELETE","TRACE"])await check("reject "+m,request(m,auth),405);
 await check("reject query",request("GET",auth,"?token=not-a-token"),400);
 await check("missing configuration",request("GET",auth),503,{});
 const before=auths;
 await check("missing auth",request(),401);
 await check("short auth",request("GET",{authorization:"Bearer bad"}),401);
 same(auths,before,"malformed auth never hashed");
 await check("wrong auth",request("GET",{authorization:"Bearer "+"z".repeat(43)}),401);
 await check("bad-token rate limit",request(),429,{...env,FAIL_RATE:deny});
 await check("valid-token rate limit",request("GET",auth),429,{...env,AUTH_RATE:deny});
 await check("limiter failure",request("GET",auth),503,{...env,AUTH_RATE:broken});
 await check("unsupported version",request("GET",{...auth,"x-vincent-contract":"v2"}),406);
 await check("invalid Accept",request("GET",{...auth,accept:"text/html"}),406);
 await check("invalid expiry",request("GET",auth),503,{...env,VINCENT_ADVISORY_EXPIRE_S:"NaN"});
 const ok=await check("authorized GET",request("GET",auth),200,env,true);
 same(ok.body.meta.stale,false,"fresh flag");
 same(ok.body.meta.served_at_ms,now,"server timestamp");
 await check("HEAD policy",request("HEAD",auth),200,env,true);
 await check("fresh ETag",request("GET",{...auth,"if-none-match":`W/"${fixture.meta.etag}"`}),304,env,true);
 const stale=responseFor(fixture,schema,fixture.meta.as_of_ms+900001,`W/"${fixture.meta.etag}"`);
 same(stale.status,200,"stale bypass 304");same(stale.body.meta.stale,true,"stale flag");passed.push("stale ETag");
 same(responseFor(fixture,schema,fixture.meta.as_of_ms+259200001).body.error.code,"report_expired","expiry");passed.push("expiry");
 same(responseFor(null,schema,now).body.error.code,"no_report_available","missing report");passed.push("missing report");
 const bad=JSON.parse(JSON.stringify(fixture));bad.meta.capabilities.place_orders=true;
 same(responseFor(bad,schema,now).body.error.code,"payload_invalid","capability");passed.push("reject trading capability");
 const leak=JSON.parse(JSON.stringify(fixture));leak.meta.source_rows.secret=1;
 same(responseFor(leak,schema,now).body.error.code,"payload_invalid","forbidden key");passed.push("reject forbidden key");
 return passed;
}
test("canonical report and HTTP policy",async()=>assert.equal((await runPolicyChecks({makeHandler,responseFor,negotiate,schema,fixture})).length,29));
test("SHA-256 token comparison with Node adapter for Workers timingSafeEqual",async()=>{
 const token="unit_test_only_".padEnd(43,"x"),hash=createHash("sha256").update(token).digest("hex");
 // Workers exposes timingSafeEqual on SubtleCrypto; Node exposes the same operation in node:crypto.
 Object.defineProperty(crypto.subtle,"timingSafeEqual",{configurable:true,value:(a,b)=>timingSafeEqual(Buffer.from(a),Buffer.from(b))});
 try {assert.equal(await tokenMatches(token,hash),true);assert.equal(await tokenMatches(token+"x",hash),false);}
 finally{delete crypto.subtle.timingSafeEqual;}
});
test("bounded stream and malformed JSON",async()=>{
 const kv=text=>({get:async(key,opts)=>{assert.equal(key,"latest.json");assert.equal(opts.type,"stream");return new ReadableStream({start(c){c.enqueue(new TextEncoder().encode(text));c.close();}});}});
 assert.deepEqual(await readLatest(kv('{"a":1}')),{a:1});
 await assert.rejects(()=>readLatest(kv('{"a":1}'),3));
 await assert.rejects(()=>readLatest(kv('not json')));
 assert.equal(await readLatest({get:async()=>null}),null);
});
