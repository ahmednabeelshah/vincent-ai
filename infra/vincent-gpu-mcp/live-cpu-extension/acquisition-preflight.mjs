// Pure validation helper; not yet wired into production submission.
// Evidence must originate from trusted server-side probes, never caller assertions.
export function acquisitionPreflight({files, freeBytes, creditVerified, sharedStorageVerified, connectivityVerified, activeCount} = {}) {
  const reasons = [];
  if (creditVerified !== true) reasons.push('CREDIT_UNVERIFIED');
  if (sharedStorageVerified !== true) reasons.push('SHARED_STORAGE_UNVERIFIED');
  if (connectivityVerified !== true) reasons.push('HF_CONNECTIVITY_UNVERIFIED');
  if (activeCount !== 0) reasons.push('ACTIVE_OR_UNKNOWN_RUNS');
  const valid = Array.isArray(files) && files.length > 0 && files.every(f => f && typeof f.path === 'string' && f.path.length > 0 && !f.path.startsWith('/') && !f.path.includes('\\') && !f.path.split('/').includes('..') && Number.isSafeInteger(f.bytes) && f.bytes > 0);
  const total = valid ? files.reduce((n,f)=>n+f.bytes,0) : null;
  if (!valid || new Set(files.map(f=>f.path)).size !== files.length || !Number.isSafeInteger(total) || total > 10_000_000_000) reasons.push('INVALID_OR_OVERSIZE_BATCH');
  if (!Number.isSafeInteger(freeBytes) || total === null || freeBytes < total * 2) reasons.push('INSUFFICIENT_OR_UNKNOWN_STORAGE');
  return {ready: reasons.length === 0, reasons, totalBytes: total};
}

export const GLM5=Object.freeze({repo:'zai-org/GLM-5',revision:'c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2'});
export function glmMetadata(info) {
  if (info?.sha!==GLM5.revision || info.private!==false || info.gated!==false || info.cardData?.license!=='mit' || !Array.isArray(info.siblings)) throw Error('HF_IDENTITY_ACCESS_LICENSE');
  const files=info.siblings.map(s=>({path:s.rfilename,bytes:s.size,checksum:s.lfs?.sha256??s.blobId,method:s.lfs?'sha256':'git-sha1'}));
  const seen=new Set();
  for(const f of files){
    if(typeof f.path!=='string'||!f.path||f.path.startsWith('/')||f.path.includes('\\')||f.path.split('/').some(p=>!p||p==='.'||p==='..'||p==='.git'||p==='.cache')||seen.has(f.path)||!Number.isSafeInteger(f.bytes)||f.bytes<0||typeof f.checksum!=='string'||!(f.method==='sha256'?/^[a-f0-9]{64}$/:/^[a-f0-9]{40}$/).test(f.checksum))throw Error('HF_FILE_METADATA');
    seen.add(f.path);
  }
  const total=files.reduce((n,f)=>n+f.bytes,0);
  if(!Number.isSafeInteger(total)||!files.some(f=>f.path.endsWith('.safetensors'))||!seen.has('config.json'))throw Error('HF_INCOMPLETE_METADATA');
  const batches=[];let batch=[],bytes=0;
  for(const f of files){
    if(f.bytes>10000000000)throw Error('HF_SHARD_EXCEEDS_LIMIT');
    if(bytes+f.bytes>10000000000){batches.push(batch);batch=[];bytes=0;}
    batch.push(f);bytes+=f.bytes;
  }
  if(batch.length)batches.push(batch);
  return {totalBytes:total,fileCount:files.length,batches};
}
// This probes the Worker network only, never asserts Databricks egress or billing.
export async function probeGlmMetadata(fetcher,readBounded){
  try{
    const response=await fetcher('https://huggingface.co/api/models/'+GLM5.repo+'/revision/'+GLM5.revision+'?blobs=true',{redirect:'error',signal:AbortSignal.timeout(10000),headers:{Accept:'application/json'}});
    if(!response.ok){await response.body?.cancel();return {status:'HOLD_HF_HTTP',http_status:response.status};}
    const m=glmMetadata(JSON.parse(await readBounded(response.body,1024*1024)));
    return {status:'METADATA_VERIFIED',revision:GLM5.revision,total_bytes:m.totalBytes,file_count:m.fileCount,batch_count:m.batches.length,largest_batch_bytes:Math.max(...m.batches.map(b=>b.reduce((n,f)=>n+f.bytes,0))),databricks_egress_verified:false};
  }catch{return {status:'HOLD_HF_METADATA',databricks_egress_verified:false};}
}

export const ACQUISITION_DIRECTORY='/Volumes/workspace/default/vincent_checkpoints/neural_fusion';
export async function probeVolumeDirectory(fetcher,host,accessToken){
  try{
    const r=await fetcher(host+'/api/2.0/fs/directories'+ACQUISITION_DIRECTORY,{method:'HEAD',headers:{Authorization:'Bearer '+accessToken},redirect:'error',signal:AbortSignal.timeout(8000)});
    await r.body?.cancel();
    return {directory_readable:r.ok, status:r.ok?'VISIBLE':r.status===404?'NOT_FOUND':r.status===401||r.status===403?'ACCESS_DENIED':'UNAVAILABLE',http_status:r.status,capacity_verified:false,write_verified:false,compute_mount_verified:false};
  }catch{return {directory_readable:false,status:'UNAVAILABLE',capacity_verified:false,write_verified:false,compute_mount_verified:false};}
}
export async function inspectVolume(api){
  try{return await api.probeAcquisitionDirectory();}catch{return {directory_readable:false,status:'UNAVAILABLE',capacity_verified:false,write_verified:false,compute_mount_verified:false};}
}
