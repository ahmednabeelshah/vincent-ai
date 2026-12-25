// Read-only private V9B export; independent from Jobs credentials. No deployment here.
const PINNED_HOST="https://dbc-4f65fcb3-c7e8.cloud.databricks.com";
const PINNED_RUNNER="25bdd244-46f5-4d44-a661-d040d7624235";
export const CHECKPOINT_SCOPE='vincent:checkpoint:read';
export function makeCheckpointExport(env,{host=PINNED_HOST,runner=PINNED_RUNNER,fetcher=(...a)=>globalThis.fetch(...a),basic=s=>btoa(s),decode=b=>new TextDecoder('utf-8',{fatal:true}).decode(b),timeout=ms=>AbortSignal.timeout(ms)}={}){
 const prefix='/Volumes/workspace/default/vincent_checkpoints/';
 const cp='native_sampled_recovery_v9b/', inputs='native_unification_inputs_v2/';
 const manifest=cp+'provenance_manifest.json', pin='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661';
 const cap=4*1024*1024, fileCap=1024**3, totalCap=2*1024**3;
 const goodName=n=>typeof n==='string'&&(n.startsWith(cp)&&/^(?:provenance_manifest\.json|VINCent_COMPLETE\.json|config\.json|tokenizer\.json|model\.safetensors\.index\.json|model(?:-\d+(?:-of-\d+)?)?\.safetensors)$/.test(n.slice(cp.length))||[inputs+'corpus/reference-structured-clean.jsonl',inputs+'corpus/receipt.json',inputs+'validation/data/quant/corpus_v1/validation.jsonl',inputs+'validation/data/quant/real_v2/validation.jsonl'].includes(n));
 let inventory=null;
 try{
  const raw=env.VINCENT_CHECKPOINT_EXPORT_INVENTORY;
  if(typeof raw!=='string'||raw.length>65536)throw Error();
  const x=JSON.parse(raw), keys=Object.keys(x);
  if(!x||Array.isArray(x)||keys.length<10||keys.length>256||keys.some(n=>!goodName(n)))throw Error();
  const required=[manifest,cp+'VINCent_COMPLETE.json',cp+'config.json',cp+'tokenizer.json',cp+'model.safetensors.index.json',inputs+'corpus/reference-structured-clean.jsonl',inputs+'corpus/receipt.json',inputs+'validation/data/quant/corpus_v1/validation.jsonl',inputs+'validation/data/quant/real_v2/validation.jsonl'];
  if(required.some(n=>!Object.hasOwn(x,n))||!keys.some(n=>n.endsWith('.safetensors'))||x[manifest]?.sha256!==pin)throw Error();
  let total=0, checkpoint=0;
  for(const n of keys){const f=x[n];if(!f||Object.keys(f).sort().join(',')!=='sha256,size'||!Number.isSafeInteger(f.size)||f.size<=0||f.size>fileCap||!/^[a-f0-9]{64}$/.test(f.sha256))throw Error();total+=f.size;if(n.startsWith(cp)&&n!==cp+'VINCent_COMPLETE.json')checkpoint+=f.size;}
  if(total>totalCap||checkpoint!==839101658)throw Error();
  inventory=x;
 }catch{}
 const secret=env.VINCENT_CHECKPOINT_EXPORT_CLIENT_SECRET;
 const identity=env.VINCENT_CHECKPOINT_EXPORT_CLIENT_ID===runner;
 const configured=identity&&typeof secret==='string'&&secret.length>0&&secret.length<=2048&&!/\s/.test(secret);
 const enabled=env.VINCENT_CHECKPOINT_EXPORT_ENABLED==='true';
 const free=env.VINCENT_CHECKPOINT_FREE_TRANSFER_VERIFIED==='true';
 const ready=enabled&&free&&configured&&!!inventory;
 const status=()=>({enabled,free_transfer_attested:free,runner_client_id_matches:identity,credential_configured:configured,inventory_verified:!!inventory,ready,scope:'files',max_range_bytes:cap,live_oauth_verified:false,live_file_read_verified:false});
 const result=(status,headers={},body=null)=>({status,headers:{'Cache-Control':'private, no-store, max-age=0','X-Content-Type-Options':'nosniff',...headers},body});
 async function bounded(response,max){
  const reader=response.body?.getReader();if(!reader)throw Error('BODY');
  let size=0;const parts=[];
  try{for(;;){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>max)throw Error('BOUND');parts.push(value);}
   const out=new Uint8Array(size);let i=0;for(const p of parts){out.set(p,i);i+=p.byteLength;}return out;
  }finally{await reader.cancel().catch(()=>{});}
 }
 async function token(){
  const res=await fetcher(host+'/oidc/v1/token',{method:'POST',redirect:'error',signal:timeout(8000),headers:{Authorization:'Basic '+basic(runner+':'+secret),'Content-Type':'application/x-www-form-urlencoded'},body:'grant_type=client_credentials&scope=files'});
  if(!res.ok){await res.body?.cancel();throw Error('OAUTH');}
  const x=JSON.parse(decode(await bounded(res,65536)));
  if(typeof x.access_token!=='string'||x.access_token.length<1||x.access_token.length>16384||/\s/.test(x.access_token)||String(x.token_type).toLowerCase()!=='bearer'||!Number.isFinite(x.expires_in)||x.expires_in<=0||x.expires_in>86400||(x.scope!==undefined&&x.scope!=='files'))throw Error('OAUTH');
  return x.access_token;
 }
 async function read(name,method,range,modified){
  if(!ready)return result(503);
  if(!goodName(name)||!Object.hasOwn(inventory,name))return result(404);
  if(method!=='HEAD'&&method!=='GET')return result(405,{Allow:'HEAD, GET'});
  const f=inventory[name];let start,end;
  if(method==='GET'){
   const m=typeof range==='string'&&/^bytes=(0|[1-9]\d{0,9})-(0|[1-9]\d{0,9})$/.exec(range);
   if(!m||typeof modified!=='string'||modified.length>64||!Number.isFinite(Date.parse(modified)))return result(400);
   start=Number(m[1]);end=Number(m[2]);if(end<start||end>=f.size||end-start+1>cap)return result(416,{'Content-Range':'bytes */'+f.size});
  }else if(range||modified)return result(400);
  try{
   const url=host+'/api/2.0/fs/files'+(prefix+name).split('/').map(encodeURIComponent).join('/');
   const headers={Authorization:'Bearer '+await token(),'Accept-Encoding':'identity',...(method==='GET'?{Range:range,'If-Unmodified-Since':modified}:{})};
   const res=await fetcher(url,{method,headers,redirect:'error',signal:timeout(30000)});
   const expected=method==='HEAD'?f.size:end-start+1;
   const lm=res.headers.get('Last-Modified'),length=res.headers.get('Content-Length');
   if(res.status!==(method==='HEAD'?200:206)||!lm||!Number.isFinite(Date.parse(lm))||length!==String(expected)||(res.headers.get('Content-Encoding')||'identity')!=='identity'||(method==='GET'&&(lm!==modified||res.headers.get('Content-Range')!==`bytes ${start}-${end}/${f.size}`))){await res.body?.cancel();return result(502);}
   const outHeaders={'Content-Type':'application/octet-stream','Content-Length':String(expected),'Last-Modified':lm,'Accept-Ranges':'bytes','X-Checkpoint-SHA256':f.sha256};
   if(method==='HEAD'){await res.body?.cancel();return result(200,outHeaders);}
   const data=await bounded(res,expected);
   if(data.byteLength!==expected)return result(502);
   return result(206,{...outHeaders,'Content-Range':`bytes ${start}-${end}/${f.size}`},data);
  }catch{return result(502);}
 }
 return {status,read};
}
