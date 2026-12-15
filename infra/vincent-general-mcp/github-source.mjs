import {digestHex} from './file-admission.mjs';

const sha = /^[a-f0-9]{40}$/;
const pathPart = /^[A-Za-z0-9_][A-Za-z0-9_.-]*$/;
const repositoryName = /^[A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+$/;
const limit = 2 * 1024 * 1024;

export async function jsonBounded(response) {
  if(!response.ok){await response.body?.cancel();throw Error('GitHub HTTP '+response.status);}
  if(!response.body||Number(response.headers.get('Content-Length')||0)>limit){await response.body?.cancel();throw Error('GitHub object unavailable');}
  const reader=response.body.getReader();
  const buffer=[];
  let total=0;
  try {
    for(;;) {
      const {done,value}=await reader.read();
      if(done)break;
      total+=value.byteLength;
      if(total>limit)throw Error('GitHub object exceeds size limit');
      buffer.push(value);
    }
  } finally {
    await reader.cancel().catch(()=>{});
  }
  const bytes=new Uint8Array(total);
  let offset=0;
  for(const chunk of buffer){bytes.set(chunk,offset);offset+=chunk.length;}
  return JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
}

// Fixed provider host, repository allowlist and immutable Git object traversal.
// Optional server-only fine-grained read credential; never accept credentials in MCP arguments.
export function githubReadHeaders(token,userAgent='Vincent-General-Source-Review'){
  const headers={Accept:'application/vnd.github+json','User-Agent':userAgent};
  if(token!==undefined&&token!==null&&token!==''){
    if(typeof token!=='string'||token.length>256||!/^github_pat_[A-Za-z0-9_]+$/.test(token))
      throw Error('GitHub read credential invalid');
    headers.Authorization='Bearer '+token;
  }
  return headers;
}
export function createGitHubSource({repositories, fetcher=(...args)=>globalThis.fetch(...args),token}) {
  if(!Array.isArray(repositories)||repositories.some(x=>!repositoryName.test(x)))throw Error('Invalid repository policy');
  // Cache only immutable objects in this single source-review instance.
  const headers=githubReadHeaders(token);
  const objects=new Map();
  return async function readBlob({repository,commit,path}) {
    const parts=typeof path==='string'?path.split('/'):[];
    if(!repositories.includes(repository)||!sha.test(commit)||!parts.length||parts.length>8||
      !parts.every(x=>pathPart.test(x))||path.length>240)throw Error('GitHub source denied');
    const request=async route=>{
      const key=repository+'/'+route;
      if(objects.has(key))return objects.get(key);
      if(objects.size>=48)throw Error('GitHub request bound exceeded');
      let response;
      try{response=await fetcher('https://api.github.com/repos/'+repository+'/git/'+route,{
        headers,
        redirect:'error',signal:AbortSignal.timeout(7000)
      });}catch{throw Error('GitHub network request failed');}
      const object=await jsonBounded(response);objects.set(key,object);return object;
    };
    const revision=await request('commits/'+commit);
    if(revision.sha!==commit||!sha.test(revision.tree?.sha))throw Error('Commit mismatch');
    let digest=revision.tree.sha, leaf;
    for(const [index,part] of parts.entries()) {
      const tree=await request('trees/'+digest);
      if(tree.sha!==digest||tree.truncated!==false||!Array.isArray(tree.tree))throw Error('Incomplete Git tree');
      const matches=tree.tree.filter(x=>x.path===part);
      if(matches.length!==1||!sha.test(matches[0].sha))throw Error('Missing path');
      [leaf]=matches;
      if(index<parts.length-1&&(leaf.type!=='tree'||leaf.mode!=='040000'))throw Error('Non-directory path');
      digest=leaf.sha;
    }
    if(leaf.type!=='blob'||!['100644','100755'].includes(leaf.mode)||!Number.isSafeInteger(leaf.size)||
      leaf.size<0||leaf.size>1024*1024)throw Error('Non-regular or oversized file');
    const blob=await request('blobs/'+digest);
    if(blob.sha!==digest||blob.encoding!=='base64'||typeof blob.content!=='string')throw Error('Blob response mismatch');
    const bytes=Uint8Array.from(atob(blob.content.replace(/\s/g,'')),c=>c.charCodeAt(0));
    const header=new TextEncoder().encode('blob '+bytes.length+'\0');
    const payload=new Uint8Array(header.length+bytes.length);
    payload.set(header);payload.set(bytes,header.length);
    const observed=await digestHex('SHA-1',payload);
    if(bytes.length!==leaf.size||observed!==digest)throw Error('Blob integrity mismatch');
    return {type:'file',mode:leaf.mode,commit,bytes};
  };
}
