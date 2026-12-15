// Primary-only, read-only volume admission probe. No writes or compute.
export const PRIMARY_HOST='https://dbc-9c4a24bf-9a4b.cloud.databricks.com';
export const VOLUME_ROOT='/Volumes/workspace/default/vincent_checkpoints';
export async function probePrimaryStorage(fetcher,host,token){
 if(host!==PRIMARY_HOST||typeof token!=='string'||!token)throw Error('Primary workspace identity required');
 const result={workspace:'primary',root:VOLUME_ROOT,root_readable:false,root_listable:false,write_verified:false,compute_mount_verified:false,capacity_verified:false,paid_compute_verified:false,compute_submitted:false};
 const request=(path,method)=>fetcher(host+path,{method,headers:{Authorization:'Bearer '+token,Accept:'application/json'},redirect:'error',signal:AbortSignal.timeout(8000)});
 try{const h=await request('/api/2.0/fs/directories'+VOLUME_ROOT,'HEAD');result.head_status=h.status;result.root_readable=h.ok;await h.body?.cancel();if(!h.ok)return result;const l=await request('/api/2.0/fs/directories'+VOLUME_ROOT+'?page_size=1','GET');result.list_status=l.status;result.root_listable=l.ok;await l.body?.cancel();}catch{result.transport_error=true;}
 return result;
}

// Bounded private write/read receipt, one fixed diagnostic file; never overwrite,
// delete, enumerate contents, expose credentials or touch any model checkpoint.
export const WRITE_PROBE_PATH=VOLUME_ROOT+'/_vincent_primary_write_probe_20261215_v1.txt';
export async function verifyPrimaryWrite(fetcher,host,token){
 if(host!==PRIMARY_HOST||typeof token!=='string'||!token)throw Error('Primary workspace identity required');
 const receipt='vincent-primary-write-read-v1:20261215';
 const bytes=new TextEncoder().encode(receipt);
 const path=host+'/api/2.0/fs/files'+WRITE_PROBE_PATH;
 const out={workspace:'primary',probe_path:WRITE_PROBE_PATH,write_verified:false,readback_verified:false,compute_mount_verified:false,capacity_verified:false,compute_submitted:false};
 const req=(method,body)=>fetcher(path+(method==='PUT'?'?overwrite=false':''),{method,headers:{Authorization:'Bearer '+token, ...(method==='PUT'?{'Content-Type':'application/octet-stream'}:{})},...(body?{body}:{}),redirect:'error',signal:AbortSignal.timeout(8000)});
 try{
  const w=await req('PUT',bytes);out.put_status=w.status;await w.body?.cancel();
  if(!w.ok&&w.status!==409)return out;
  const r=await req('GET');out.get_status=r.status;
  if(!r.ok){await r.body?.cancel();return out;}
  const rd=r.body?.getReader();if(!rd)return out;
  const actual=[];try{while(true){const q=await rd.read();if(q.done)break;actual.push(...q.value);if(actual.length>bytes.length)return out;}}finally{await rd.cancel().catch(()=>{});}
  out.readback_verified=actual.length===bytes.length&&actual.every((v,i)=>v===bytes[i]);
  out.write_verified=w.ok&&out.readback_verified;
  out.existing_receipt_verified=w.status===409&&out.readback_verified;
 }catch{out.transport_error=true;}
 return out;
}
