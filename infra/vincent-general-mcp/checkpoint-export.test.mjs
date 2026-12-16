import {makeCheckpointExport} from './checkpoint-export.mjs';
import {test} from 'node:test';
async function runTests(factory,host,runner){
 const cp='native_sampled_recovery_v9b/',p=cp+'provenance_manifest.json',inputs='native_unification_inputs_v2/',hash='a'.repeat(64),lm='Wed, 16 Dec 2026 00:00:00 GMT';
 const names=[p,cp+'VINCent_COMPLETE.json',cp+'config.json',cp+'tokenizer.json',cp+'model.safetensors.index.json',cp+'model-00001-of-00001.safetensors',inputs+'corpus/reference-structured-clean.jsonl',inputs+'corpus/receipt.json',inputs+'validation/data/quant/corpus_v1/validation.jsonl',inputs+'validation/data/quant/real_v2/validation.jsonl'];
 const inv=Object.fromEntries(names.map(n=>[n,{size:4,sha256:hash}]));inv[p].sha256='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661';inv[names[5]].size=839101642;
 const env={VINCENT_CHECKPOINT_EXPORT_CLIENT_ID:runner,VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET:'fixture-only',VINCENT_CHECKPOINT_EXPORT_ENABLED:'true',VINCENT_CHECKPOINT_FREE_TRANSFER_VERIFIED:'true',VINCENT_CHECKPOINT_EXPORT_INVENTORY:JSON.stringify(inv)};
 const enc=s=>Uint8Array.from([...s].map(c=>c.charCodeAt(0))),decode=b=>String.fromCharCode(...b);
 function resp(status,headers,bytes){const data=typeof bytes==='string'?enc(bytes):bytes;return {status,ok:status>=200&&status<300,headers:{get:k=>headers[k]??null},body:data?{cancel:async()=>{},getReader(){let seen=false;return {async read(){if(seen)return{done:true};seen=true;return{done:false,value:data}},async cancel(){}}}}:null};}
 let calls=[],mode='ok';
 const fetcher=async(url,opts)=>{calls.push({url,opts});if(url.endsWith('/oidc/v1/token'))return resp(200,{},JSON.stringify({access_token:'fixture-token',token_type:'Bearer',expires_in:300,scope:mode==='scope'?'jobs':'files'}));if(opts.method==='HEAD')return resp(200,{'Last-Modified':lm,'Content-Length':'4'},null);return resp(206,{'Last-Modified':mode==='changed'?'Thu, 17 Dec 2026 00:00:00 GMT':lm,'Content-Length':'4','Content-Range':'bytes 0-3/4'},mode==='oversize'?new Uint8Array(5):new Uint8Array([1,2,3,4]));};
 const make=overrides=>factory({...env,...overrides},{host,runner,fetcher,basic:s=>s,decode,timeout:()=>null});
 const checks=[];function check(name,v){if(!v)throw Error('FAILED '+name);checks.push(name);}
 let x=make({});check('ready',x.status().ready);check('no network on status',calls.length===0);
 check('wrong principal blocked',(await make({VINCENT_CHECKPOINT_EXPORT_CLIENT_ID:'other'}).read(p,'HEAD')).status===503);
 check('no cost attestation blocked',(await make({VINCENT_CHECKPOINT_FREE_TRANSFER_VERIFIED:'false'}).read(p,'HEAD')).status===503);
 check('disabled blocked',(await make({VINCENT_CHECKPOINT_EXPORT_ENABLED:'false'}).read(p,'HEAD')).status===503);
 check('bad inventory blocked',(await make({VINCENT_CHECKPOINT_EXPORT_INVENTORY:'{}'}).read(p,'HEAD')).status===503);
 check('traversal blocked',(await x.read('../secret','HEAD')).status===404);
 check('write blocked',(await x.read(p,'PUT')).status===405);
 check('unbounded range blocked',(await x.read(p,'GET','bytes=0-9',lm)).status===416);
 check('missing version blocked',(await x.read(p,'GET','bytes=0-3',null)).status===400);
 check('all preflight failures offline',calls.length===0);
 const h=await x.read(p,'HEAD');check('HEAD verified',h.status===200&&h.headers['Content-Length']==='4');
 const d=await x.read(p,'GET','bytes=0-3',lm);check('raw binary verified',d.status===206&&d.body[3]===4&&d.headers['Cache-Control'].includes('no-store'));
 check('separate files scope',calls.filter(c=>c.url.endsWith('/oidc/v1/token')).every(c=>c.opts.body==='grant_type=client_credentials&scope=files'));
 check('no redirects',calls.every(c=>c.opts.redirect==='error'));
 mode='scope';check('wrong scope denied',(await x.read(p,'HEAD')).status===502);
 mode='changed';check('remote mutation denied',(await x.read(p,'GET','bytes=0-3',lm)).status===502);
 mode='oversize';check('oversized response denied',(await x.read(p,'GET','bytes=0-3',lm)).status===502);
 return checks;
}
test('private checkpoint export contract',async()=>{await runTests(makeCheckpointExport,'https://example.invalid','fixture-runner');});
