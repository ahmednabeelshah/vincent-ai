// Primary-only, pinned V11 Round 2 bootstrap. Private workspace-to-workspace copy.
export const SOURCE_HOST='https://dbc-4f65fcb3-c7e8.cloud.databricks.com';
export const DEST_HOST='https://dbc-9c4a24bf-9a4b.cloud.databricks.com';
export const ROOT='/Volumes/workspace/default/vincent_checkpoints';
export const SOURCE=ROOT+'/native_sampled_functional_fusion_v10_bounded_v2/candidates/b1429e3187ba463e8fe1f7275258ea93';
export const PARENT=ROOT+'/v11-parent-v10-482adcf4';
export const MANIFEST='482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566';
export const TOTAL=839101659;
export const COMMIT='3a3d777cf3e4d546bae3426aa487c8c92c52e111';
export const PLAN_DIR=ROOT+'/reviewed-plans';
export const PLAN=PLAN_DIR+'/v11-round2-primary-20261215.json';
export const JOB='Vincent-Primary-V11-Round2-3a3d777';
export const REQUEST='59121511000000000000000000000001';
export const NOTEBOOK='notebooks/v11_round2/02_round2_primary_cuda.ipynb';
const hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const safeName=x=>typeof x==='string'&&/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(x)&&!x.includes('..');
const bytes=x=>new TextEncoder().encode(x);
export async function sha(x){return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',x)),b=>b.toString(16).padStart(2,'0')).join('');}
const canonical=x=>JSON.stringify(x,(k,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.entries(v).sort(([a],[b])=>a.localeCompare(b))):v);
export function manifestInventory(manifest,marker){
 if(!manifest||!marker||marker.status!=='PRIVATE_CHECKPOINT_READBACK_VERIFIED'||marker.manifest_sha256!==MANIFEST||marker.public_distribution!==false||marker.bytes!==TOTAL||!manifest.shard_sha256||typeof manifest.shard_sha256!=='object'||Array.isArray(manifest.shard_sha256))throw Error('Parent receipt mismatch');
 const files={...manifest.shard_sha256,'config.json':manifest.config_sha256,'model.safetensors.index.json':manifest.index_sha256,'tokenizer.json':manifest.tokenizer_file_sha256,'provenance_manifest.json':MANIFEST};
 if(Object.keys(files).length<5||Object.keys(files).length>64||Object.keys(files).some(n=>!safeName(n)||n==='VINCent_COMPLETE.json'||!hex(files[n]))||canonical(files)!==canonical(marker.files))throw Error('Parent inventory mismatch');
 return files;
}
export function planDocument(){
 return {schema:'vincent-v11-round2-reviewed-job-v1',source_commit:COMMIT,experiment_id:'primary-20261215',device:'cuda',gpu_name:'NVIDIA A10G',seed:20261215,per_domain:16,parent:{path:PARENT,manifest_sha256:MANIFEST},invocation_seconds:1500,reserve_seconds:120,journal_root:ROOT+'/round2-primary-20261215',settings:{max_context:256,max_new_tokens:16,group:4,learning_rate:0.0002,train_head:false},stages:[{method:'sft',replay:true,curriculum:true},{method:'rlvr',replay:true,curriculum:true},{method:'self_train',replay:true,curriculum:true}],teachers:[],adaptive:false,memory_cap_gib:20,work_cap:1000000000,max_attempts_per_stage:64,checkpoint_max_bytes:268435456,checkpoint_every:16,training_journal:{max_bytes:4294967296,max_attempts:64},evaluation_journal:{max_bytes:67108864,max_attempts:512}};
}
export function jobSettings(runner,digest){
 if(!/^[a-f0-9-]{36}$/i.test(runner??'')||!hex(digest))throw Error('Invalid runner or plan');
 return {name:JOB,run_as:{service_principal_name:runner},git_source:{git_url:'https://github.com/ahmednabeelshah/vincent-ai',git_provider:'gitHub',git_commit:COMMIT},timeout_seconds:1800,max_concurrent_runs:1,queue:{enabled:false},environments:[{environment_key:'gpu',spec:{base_environment:'databricks_ai_v6'}}],tasks:[{task_key:'vincent',notebook_task:{source:'GIT',notebook_path:NOTEBOOK,base_parameters:{reviewed_plan_path:PLAN,reviewed_plan_sha256:digest,stage:'train'}},compute:{hardware_accelerator:'GPU_1xA10'},environment_key:'gpu',timeout_seconds:1800,max_retries:0,retry_on_timeout:false,disable_auto_optimization:true}]};
}
export function jobOK(j,runner,digest){
 const s=j?.settings,t=s?.tasks?.[0],e=s?.environments?.[0],g=s?.git_source,expected=jobSettings(runner,digest);
 return !!(id(j?.job_id)&&j.run_as_user_name===runner&&s?.name===JOB&&s.timeout_seconds===1800&&s.max_concurrent_runs===1&&s.queue?.enabled===false&&!s.schedule&&!s.trigger&&!s.continuous&&(!s.parameters||s.parameters.length===0)&&(!s.job_clusters||s.job_clusters.length===0)&&canonical(g)===canonical(expected.git_source)&&s.tasks?.length===1&&t.task_key==='vincent'&&t.timeout_seconds===1800&&t.max_retries===0&&t.retry_on_timeout!==true&&t.disable_auto_optimization===true&&t.environment_key==='gpu'&&canonical(t.compute)===canonical(expected.tasks[0].compute)&&canonical(t.notebook_task)===canonical(expected.tasks[0].notebook_task)&&!t.existing_cluster_id&&!t.new_cluster&&!t.job_cluster_key&&(!t.libraries||!t.libraries.length)&&(!t.depends_on||!t.depends_on.length)&&s.environments?.length===1&&e.environment_key==='gpu'&&e.spec?.base_environment==='databricks_ai_v6'&&(!e.spec.dependencies||!e.spec.dependencies.length));
}
// Use only private credential-bound transports supplied by the existing worker.
async function rawSmall(api,kind,name){
 const r=await api.read(kind,name);
 if(!r.ok)throw Error('Private metadata HTTP '+r.status);
 const reader=r.body?.getReader();if(!reader)throw Error('Missing metadata');
 let size=0,parts=[];try{for(;;){const q=await reader.read();if(q.done)break;size+=q.value.byteLength;if(size>2097152)throw Error('Metadata too large');parts.push(q.value);}}finally{await reader.cancel().catch(()=>{});}
 const all=new Uint8Array(size);let i=0;for(const p of parts){all.set(p,i);i+=p.length;}return all;
}
export async function inspectParent(source){
 const manifestRaw=await rawSmall(source,'source','provenance_manifest.json');
 if(await sha(manifestRaw)!==MANIFEST)throw Error('Parent manifest hash mismatch');
 const markerRaw=await rawSmall(source,'source','VINCent_COMPLETE.json');
 const inventory=manifestInventory(JSON.parse(new TextDecoder().decode(manifestRaw)),JSON.parse(new TextDecoder().decode(markerRaw)));
 const list=[];let total=0;
 for(const [name,digest] of Object.entries(inventory)){
  const size=await source.size('source',name);if(!id(size)||size>TOTAL)throw Error('Invalid parent file size');total+=size;list.push({name,digest,size});
 }
 if(total!==TOTAL)throw Error('Parent byte total mismatch');
 return {files:list,total,marker_sha256:await sha(markerRaw),marker_bytes:markerRaw.byteLength};
}
async function readDigest(response,size){
 if(!response.ok||!response.body)throw Error('Private readback HTTP '+response.status);
 const digest=new crypto.DigestStream('SHA-256');let count=0;
 const verify=new TransformStream({transform(chunk,controller){count+=chunk.byteLength;if(count>size)throw Error('Readback exceeds byte bound');controller.enqueue(chunk);}});
 await response.body.pipeThrough(verify).pipeTo(digest);
 if(count!==size)throw Error('Readback length mismatch');
 return Array.from(new Uint8Array(await digest.digest),b=>b.toString(16).padStart(2,'0')).join('');
}
export async function copyMember(source,dest,entry){
 if(!safeName(entry.name)||!id(entry.size)||entry.size>TOTAL||!hex(entry.digest))throw Error('Invalid transfer member');
 const existing=await dest.size('parent',entry.name);
 if(existing===null){
  const src=await source.read('source',entry.name);if(!src.ok||!src.body)throw Error('Source HTTP '+src.status);
  const stream=new FixedLengthStream(entry.size);
  const pump=src.body.pipeTo(stream.writable);
  const [upload]=await Promise.all([dest.put('parent',entry.name,stream.readable),pump]);
  const code=upload.status;await upload.body?.cancel();if(!upload.ok)throw Error('Destination PUT HTTP '+code);
 }else if(existing!==entry.size)throw Error('Existing private file length mismatch');
 const actual=await readDigest(await dest.read('parent',entry.name),entry.size);
 if(actual!==entry.digest)throw Error('Private copy checksum mismatch');
 return {name:entry.name,size:entry.size,sha256:actual,verified:true};
}
export async function finishParent(source,dest,receipt,verified){
 if(receipt.total!==TOTAL||verified.length!==receipt.files.length||verified.some((x,i)=>!x.verified||x.name!==receipt.files[i].name||x.sha256!==receipt.files[i].digest||x.size!==receipt.files[i].size))throw Error('Incomplete transfer');
 const raw=await rawSmall(source,'source','VINCent_COMPLETE.json');
 if(raw.byteLength!==receipt.marker_bytes||await sha(raw)!==receipt.marker_sha256)throw Error('Source completion marker drift');
 // The marker is the last write and is never overwritten.
 const put=await dest.put('parent','VINCent_COMPLETE.json',raw);await put.body?.cancel();if(!put.ok&&put.status!==409)throw Error('Completion marker HTTP '+put.status);
 const verify=await rawSmall(dest,'parent','VINCent_COMPLETE.json');if(await sha(verify)!==receipt.marker_sha256)throw Error('Destination marker mismatch');
 return {manifest_sha256:MANIFEST,bytes:TOTAL,files:verified.length,readback_verified:true};
}
export async function stagePlan(dest){
 const payload=bytes(canonical(planDocument())),digest=await sha(payload);
 const result=await dest.put('plan','v11-round2-primary-20261215.json',payload);await result.body?.cancel();if(!result.ok&&result.status!==409)throw Error('Plan PUT HTTP '+result.status);
 const back=await rawSmall(dest,'plan','v11-round2-primary-20261215.json');if(await sha(back)!==digest)throw Error('Plan readback mismatch');
 return {path:PLAN,sha256:digest,verified:true};
}
export async function submitPrimary({api,registry,runner,prepared,plan,ownerFreeEdition}){
 if(ownerFreeEdition!==true||prepared?.readback_verified!==true||prepared.manifest_sha256!==MANIFEST||prepared.bytes!==TOTAL||plan?.verified!==true||plan.path!==PLAN||plan.sha256!==await sha(bytes(canonical(planDocument()))))return {status:'HOLD_ADMISSION'};
 const inventory=await api.active();if(!Array.isArray(inventory.runs??[])||inventory.has_more||inventory.next_page_token||(inventory.runs??[]).length)return {status:'HOLD_ACTIVE_INVENTORY'};
 const current=await registry.coordinationStatus();if(current.status!=='IDLE')return {status:'HOLD_LEASE'};
 const jobs=await api.find();if(jobs.has_more||jobs.next_page_token||!Array.isArray(jobs.jobs??[])||(jobs.jobs??[]).length>1)return {status:'HOLD_JOB_INVENTORY'};
 let jobId=jobs.jobs?.[0]?.job_id;
 if(jobId===undefined){const created=await api.create(jobSettings(runner,plan.sha256));jobId=created.job_id;}
 if(!id(jobId))return {status:'HOLD_JOB_ID'};
 const job=await api.get(jobId);if(!jobOK(job,runner,plan.sha256))return {status:'HOLD_JOB_SETTINGS',job_id:jobId};
 const history=await api.history(jobId);if(history.has_more||history.next_page_token||!Array.isArray(history.runs??[])||(history.runs??[]).length)return {status:'HOLD_JOB_HISTORY',job_id:jobId};
 const digest=await sha(bytes(canonical({job_id:jobId,settings:job.settings,request:REQUEST,workspace:DEST_HOST})));
 const claim=await registry.reserveGeneral({approval_id:REQUEST,approval_sha256:digest,verified:true,expires:Math.floor(Date.now()/1000)+3600});if(claim.status!=='RESERVED')return claim;
 if((await registry.transitionGeneral({approval_id:REQUEST,action:'mark'})).status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
 // Same stable token, no retry and no fallback accelerator.
 const run=await api.run({job_id:jobId,idempotency_token:REQUEST});if(!id(run.run_id))return {status:'HOLD_RECONCILE'};
 const tracked=await registry.transitionGeneral({approval_id:REQUEST,approval_sha256:digest,run_id:run.run_id,action:'record'});
 return {status:tracked.status==='TRACKING'?'SUBMITTED':'HOLD_RECONCILE',job_id:jobId,run_id:run.run_id,accelerator:'GPU_1xA10',timeout_seconds:1800,workspace:'primary',paid_compute:false,source_commit:COMMIT,plan_sha256:plan.sha256};
}

export const CHUNK=12*1024*1024;
export function chunkSpec(entry,i){
 if(!safeName(entry.name)||!id(entry.size)||entry.size>TOTAL||!hex(entry.digest)||!Number.isSafeInteger(i)||i<0||i>=Math.ceil(entry.size/CHUNK))throw Error('Invalid pinned range');
 const start=i*CHUNK,end=Math.min(entry.size,start+CHUNK)-1;
 return {start,end,size:end-start+1,name:entry.size<=CHUNK?entry.name:entry.name+'.part-'+String(i).padStart(4,'0')};
}
async function exactBytes(response,size,range=null){
 if(!response.ok||!response.body||range&&(response.status!==206||response.headers.get('Content-Range')!==range))throw Error('Private range HTTP '+response.status);
 const reader=response.body.getReader(),out=new Uint8Array(size);let n=0;
 try{for(;;){const q=await reader.read();if(q.done)break;if(n+q.value.byteLength>size)throw Error('Private range exceeded bound');out.set(q.value,n);n+=q.value.byteLength;}}finally{await reader.cancel().catch(()=>{});}
 if(n!==size)throw Error('Private range length mismatch');return out;
}
async function writeExact(dest,kind,name,payload){
 const r=await dest.put(kind,name,payload);const status=r.status;await r.body?.cancel();if(!r.ok&&status!==409)throw Error('Private PUT HTTP '+status);
 const actual=await exactBytes(await dest.read(kind,name),payload.length);
 if(await sha(actual)!==await sha(payload))throw Error('Private stored bytes mismatch');
 return actual;
}
export async function copyMemberChunked(source,dest,entry){
 const fullHash=new crypto.DigestStream('SHA-256'),writer=fullHash.getWriter();
 try{
  for(let i=0;i<Math.ceil(entry.size/CHUNK);i++){
   const p=chunkSpec(entry,i),size=await dest.size('parent',p.name);
   let actual;
   if(size===null){
    const ranged=entry.size>CHUNK;
    const payload=await exactBytes(await source.read('source',entry.name,ranged?'bytes='+p.start+'-'+p.end:null),p.size,ranged?'bytes '+p.start+'-'+p.end+'/'+entry.size:null);
    actual=await writeExact(dest,'parent',p.name,payload);
   }else{
    if(size!==p.size)throw Error('Existing chunk size mismatch');
    actual=await exactBytes(await dest.read('parent',p.name),p.size);
   }
   await writer.write(actual);
  }
  await writer.close();
 }catch(e){await writer.abort(e).catch(()=>{});throw e;}
 const actual=Array.from(new Uint8Array(await fullHash.digest),b=>b.toString(16).padStart(2,'0')).join('');
 if(actual!==entry.digest)throw Error('Complete chunk set checksum mismatch');
 return {name:entry.name,size:entry.size,sha256:actual,verified:true};
}
export async function finishChunkParent(source,dest,receipt,verified){
 if(receipt.total!==TOTAL||verified.length!==receipt.files.length||verified.some((x,i)=>!x.verified||x.name!==receipt.files[i].name||x.sha256!==receipt.files[i].digest||x.size!==receipt.files[i].size))throw Error('Incomplete verified chunk transfer');
 const raw=await rawSmall(source,'source','VINCent_COMPLETE.json');
 if(raw.byteLength!==receipt.marker_bytes||await sha(raw)!==receipt.marker_sha256)throw Error('Source marker drift');
 await writeExact(dest,'parent','VINCent_SOURCE_COMPLETE.json',raw);
 const layout=bytes(canonical({manifest_sha256:MANIFEST,chunk_bytes:CHUNK,total:TOTAL,sizes:Object.fromEntries(receipt.files.map(f=>[f.name,f.size]))}));
 await writeExact(dest,'parent','VINCent_CHUNK_LAYOUT.json',layout);
 return {manifest_sha256:MANIFEST,bytes:TOTAL,files:verified.length,readback_verified:true,chunked:true,assembled_on_device:false};
}

/** One durable step per chunk; verify each whole member in a separate step. */
export async function copyOneChunk(source,dest,entry,i){
 const p=chunkSpec(entry,i),size=await dest.size('parent',p.name);
 if(size===null){
  const ranged=entry.size>CHUNK;
  const payload=await exactBytes(await source.read('source',entry.name,ranged?'bytes='+p.start+'-'+p.end:null),p.size,ranged?'bytes '+p.start+'-'+p.end+'/'+entry.size:null);
  await writeExact(dest,'parent',p.name,payload);
 }else if(size!==p.size)throw Error('Existing chunk size mismatch');
 return {name:p.name,size:p.size};
}
export async function verifyChunkMember(dest,entry){
 const fullHash=new crypto.DigestStream('SHA-256'),writer=fullHash.getWriter();
 try{
  for(let i=0;i<Math.ceil(entry.size/CHUNK);i++){
   const p=chunkSpec(entry,i);
   await writer.write(await exactBytes(await dest.read('parent',p.name),p.size));
  }
  await writer.close();
 }catch(e){await writer.abort(e).catch(()=>{});throw e;}
 const actual=Array.from(new Uint8Array(await fullHash.digest),b=>b.toString(16).padStart(2,'0')).join('');
 if(actual!==entry.digest)throw Error('Complete chunk set checksum mismatch');
 return {name:entry.name,size:entry.size,sha256:actual,verified:true};
}
