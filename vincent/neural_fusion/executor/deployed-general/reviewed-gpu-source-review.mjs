// Trusted source-review adapter: exact immutable repository files and successful
// CI on the reviewed commit. Caller input never supplies review or admission.
import {reviewBundle,digestHex} from './file-admission.mjs';
import {timeoutRetry} from './reviewed-gpu-workload-contract.mjs';
import {createGitHubSource,githubReadHeaders} from './github-source.mjs';
const REPO='ahmednabeelshah/vincent-ai';
const safePath=p=>typeof p==='string'&&p.length<=240&&p.includes('/')&&p.split('/').every(s=>/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(s));
const exact=(o,k)=>o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join('|')===k.slice().sort().join('|');
// Protected owner approval is an alternative authorization, not a claim of
// independent review. It is deliberately limited to bounded nonpersistent A10G.
export function sourceAuthorization(env,p,r){
 const common=['workload_id','commit','entry','dependencies','review_digest','ci_run'];
 if(exact(r,[...common,'independent_review_verified'])&&r.independent_review_verified===true)return 'INDEPENDENT_REVIEW';
 if(env.VINCENT_GENERAL_SOURCE_AUTHORIZATION_MODE!=='single-owner-v1'||
 !exact(r,[...common,'owner_authorization'])||p.approved!==true||p.paid_compute!==false||
 p.accelerator!=='GPU_1xA10'||p.persistent_storage!==false||
 !Number.isSafeInteger(p.timeout_seconds)||p.timeout_seconds<1||(p.timeout_seconds>900&&!timeoutRetry(p)))return null;
 const a=r.owner_authorization;
 if(!exact(a,['owner','owner_id','workload_id','commit','review_digest','source_sha256','ci_run','timeout_seconds'])||
 a.owner!=='ahmednabeelshah'||a.owner_id!=='264768073'||a.workload_id!==p.workload_id||
 a.commit!==p.commit||a.review_digest!==p.review_digest||a.source_sha256!==p.source_sha256||
 a.ci_run!==p.ci_run||a.timeout_seconds!==p.timeout_seconds)return null;
 return 'SINGLE_OWNER_AUTHORIZATION';
}
export async function verifyReviewedSource(env,p,{fetcher=(...a)=>globalThis.fetch(...a),readSource=createGitHubSource,review=reviewBundle}={}){
 try{
 const raw=env.VINCENT_GENERAL_REVIEWED_GPU_SOURCE_REVIEWS;
 if(typeof raw!=='string'||raw.length>32768)return false;
 const rs=JSON.parse(raw);if(!Array.isArray(rs)||rs.length>32)return false;
 const rows=rs.filter(r=>r?.workload_id===p.workload_id);
 if(rows.length!==1)return false;
 const r=rows[0];
 if(!sourceAuthorization(env,p,r)||
 r.commit!==p.commit||r.review_digest!==p.review_digest||r.ci_run!==p.ci_run||
 !safePath(r.entry)||!['.py','.ipynb'].some(s=>r.entry.endsWith(s))||
 !(r.entry===p.notebook_path||r.entry===p.notebook_path+'.py'||r.entry===p.notebook_path+'.ipynb')||
 !Array.isArray(r.dependencies)||r.dependencies.length>3||!r.dependencies.every(safePath))return false;
 const paths=[r.entry,...r.dependencies];
 if(new Set(paths).size!==paths.length)return false;
 // Exact reviewed paths determine allowed parent directories, not a fixed
 // notebooks/ prefix. The source adapter still enforces regular Git blobs.
 const roots=[...new Set(paths.map(s=>s.slice(0,s.lastIndexOf('/'))))];
 const entry=path=>({repository:REPO,commit:p.commit,path});
 const b=await review({policy:{repositories:{[REPO]:roots}},entry:entry(r.entry),dependencies:r.dependencies.map(entry),readBlob:readSource({repositories:[REPO],fetcher,token:env.VINCENT_GITHUB_READ_TOKEN})});
 if(b.digest!==p.review_digest||b.files?.[0]?.sha256!==p.source_sha256||b.files?.length!==paths.length||
 await digestHex('SHA-256',JSON.stringify(b.files))!==b.digest)return false;
 const res=await fetcher('https://api.github.com/repos/'+REPO+'/actions/runs/'+String(p.ci_run),{headers:githubReadHeaders(env.VINCENT_GITHUB_READ_TOKEN,'Vincent-Reviewed-GPU'),redirect:'error',signal:AbortSignal.timeout(7000)});
 if(!res.ok||!res.body){await res.body?.cancel();return false;}
 const reader=res.body.getReader(),parts=[];let size=0;
 try{while(true){const q=await reader.read();if(q.done)break;size+=q.value.length;if(size>262144)return false;parts.push(q.value);}}finally{await reader.cancel().catch(()=>{});}
 const bytes=new Uint8Array(size);let pos=0;for(const q of parts){bytes.set(q,pos);pos+=q.length;}
 const ci=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
 return ci.id===p.ci_run&&ci.head_sha===p.commit&&ci.status==='completed'&&ci.conclusion==='success'&&ci.repository?.full_name===REPO;
 }catch{return false;}
}
