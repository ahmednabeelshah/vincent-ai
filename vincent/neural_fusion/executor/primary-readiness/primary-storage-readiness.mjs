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
