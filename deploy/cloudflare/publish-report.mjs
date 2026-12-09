// Dry-run by default. Publish only a freshly validated advisory payload to the isolated staging KV.
// Never pass Cloudflare API tokens on the command line. Keep the token in the operator's secret store.
import { open, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { responseFor } from "./advisory-core.mjs";
const MAX=262144;
const schema=JSON.parse(await readFile(new URL("../../docs/contracts/vincent.rupaiyya.advisory.v1.schema.json",import.meta.url),"utf8"));
const digest=bytes=>createHash("sha256").update(bytes).digest("hex");
const [path,flag,...extra]=process.argv.slice(2);
async function boundedFile(path){
 const f=await open(path,"r");
 try {
  const st=await f.stat();if(!st.isFile()||st.size>MAX)throw Error("size");
  const buf=Buffer.alloc(MAX+1);let n=0;
  while(n<buf.length){const r=await f.read(buf,n,buf.length-n,null);if(r.bytesRead===0)break;n+=r.bytesRead;}
  if(n>MAX)throw Error("size");return buf.subarray(0,n);
 }finally{await f.close();}
}
async function boundedResponse(response){
 if(!response.ok||!response.body)throw Error("Cloudflare request failed");
 const reader=response.body.getReader();let n=0;const chunks=[];
 try{while(true){const r=await reader.read();if(r.done)break;n+=r.value.byteLength;if(n>MAX)throw Error("response too large");chunks.push(Buffer.from(r.value));}}
 finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
 return Buffer.concat(chunks);
}
let writeAttempted=false;
try {
 if(!path||extra.length||!(flag===undefined||flag==="--apply"))throw Error("usage");
 const bytes=await boundedFile(path);
 const payload=JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));
 const now=Date.now(),checked=responseFor(payload,schema,now,null);
 if(checked.status!==200||checked.body.meta.stale||payload.meta.as_of_ms>now)throw Error("freshness or schema");
 if(flag!=="--apply"){console.log("Dry run: fresh advisory payload validated; no network operation.");}
 else {
  const {CLOUDFLARE_API_TOKEN:token,CLOUDFLARE_ACCOUNT_ID:account,VINCENT_STAGING_KV_ID:ns}=process.env;
  if(!token||!/^[a-f0-9]{32}$/i.test(account||"")||!/^[a-f0-9]{32}$/i.test(ns||""))throw Error("configuration");
  const root="https://api.cloudflare.com/client/v4/accounts/"+account+"/storage/kv/namespaces/"+ns;
  const opts={headers:{Authorization:"Bearer "+token},redirect:"error",signal:AbortSignal.timeout(15000)};
  const info=JSON.parse(await boundedResponse(await fetch(root,opts)));
  if(info.success!==true||info.result?.title!=="vincent-advisory-staging-reports"||info.result?.id!==ns)throw Error("wrong destination");
  const current=Date.now();const final=responseFor(payload,schema,current,null);
  if(final.status!==200||final.body.meta.stale||payload.meta.as_of_ms>current)throw Error("freshness changed");
  const key=root+"/values/latest.json";
  writeAttempted=true;
  const result=JSON.parse(await boundedResponse(await fetch(key,{...opts,signal:AbortSignal.timeout(15000),method:"PUT",headers:{...opts.headers,"Content-Type":"application/octet-stream"},body:bytes})));
  if(result.success!==true)throw Error("write not acknowledged");
  const readback=await boundedResponse(await fetch(key,{...opts,signal:AbortSignal.timeout(15000)}));
  if(digest(readback)!==digest(bytes))throw Error("readback mismatch");
  console.log("Staging advisory published and SHA-256 readback verified.");
 }
}catch{
 console.error(writeAttempted?"Publication attempted; verify staging KV before retrying.":"Publication refused; check input, freshness, credentials and staging namespace.");
 process.exitCode=1;
}
