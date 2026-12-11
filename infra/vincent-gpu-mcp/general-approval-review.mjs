// Offline, model-independent administrator approval verifier.
// This module has no network, credentials, job API, or MCP dispatch integration.
// A verified signature is necessary but never sufficient to execute a job.
const hex=(s,n)=>typeof s==='string'&&s.length===n&&/^[a-f0-9]+$/.test(s);
const id=n=>Number.isSafeInteger(n)&&n>0;
const exact=(o,keys)=>!!o&&typeof o==='object'&&!Array.isArray(o)&&Object.keys(o).sort().join(',')===keys.slice().sort().join(',');
const keys=['schema','approval_id','account','project','repository','repo_commit','notebook_sha256','config_sha256','purpose','operation','platform','timeout_seconds','not_before','expires','max_concurrent','paid_compute','readiness','checkpoint'];
const deny=()=>Object.freeze({verified:false,executable:false,reason:'Approval rejected'});
const textEncoder=new TextEncoder();
function decode(s,max){
 if(typeof s!=='string'||!s.length||s.length>max||!/^[A-Za-z0-9_-]+$/.test(s)||s.length%4===1)throw Error();
 const bytes=Uint8Array.from(atob(s.replace(/-/g,'+').replace(/_/g,'/')),c=>c.charCodeAt(0));
 if(btoa(String.fromCharCode(...bytes)).replace(/=/g,'').replace(/\+/g,'-').replace(/\//g,'_')!==s)throw Error();
 return bytes;
}
export function validPlan(p,now){
 if(!Number.isSafeInteger(now)||!exact(p,keys)||p.schema!=='vincent-general-approval-v1'||!hex(p.approval_id,32)||p.account!=='secondary'||p.project!=='vincent'||p.repository!=='ahmednabeelshah/vincent-ai'||
 !hex(p.repo_commit,40)||!hex(p.notebook_sha256,64)||!hex(p.config_sha256,64)||!['individual','fusion'].includes(p.purpose)||!['validate','train','resume'].includes(p.operation)||
 p.platform!==(p.purpose==='individual'?'a10g':'rtx6000')||p.max_concurrent!==1||p.paid_compute!==false||
 !Number.isSafeInteger(p.timeout_seconds)||p.timeout_seconds<600||p.timeout_seconds>(p.operation==='validate'?14400:43200)||
 !Number.isSafeInteger(p.not_before)||!Number.isSafeInteger(p.expires)||p.not_before>now||p.expires<=now||p.expires-p.not_before>86400||p.timeout_seconds>p.expires-now)return false;
 if(p.operation==='validate')return p.readiness===null&&p.checkpoint===null;
 const r=p.readiness;
 if(!exact(r,['run_id','report_sha256','repo_commit','config_sha256','platform'])||!id(r.run_id)||!hex(r.report_sha256,64)||r.repo_commit!==p.repo_commit||r.config_sha256!==p.config_sha256||r.platform!==p.platform)return false;
 if(p.operation==='train')return p.checkpoint===null;
 const c=p.checkpoint;
 return exact(c,['manifest_sha256','step','completed_candidates_sha256','config_sha256'])&&hex(c.manifest_sha256,64)&&Number.isSafeInteger(c.step)&&c.step>=0&&hex(c.completed_candidates_sha256,64)&&c.config_sha256===p.config_sha256;
}
export async function verifyAdministratorApproval(envelope,publicJwk,now){
 try{
  if(!exact(envelope,['payload','signature'])||!publicJwk||publicJwk.kty!=='RSA'||publicJwk.d!==undefined||publicJwk.p!==undefined||publicJwk.q!==undefined||decode(publicJwk.n,2048).length<256)return deny();
  const payload=decode(envelope.payload,8192),signature=decode(envelope.signature,2048);
  const key=await crypto.subtle.importKey('jwk',{kty:'RSA',n:publicJwk.n,e:publicJwk.e,alg:'RS256',ext:true},{name:'RSASSA-PKCS1-v1_5',hash:'SHA-256'},false,['verify']);
  const ok=await crypto.subtle.verify('RSASSA-PKCS1-v1_5',key,signature,textEncoder.encode('vincent-general-approval-v1.'+envelope.payload));
  if(!ok)return deny();
  const p=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(payload));
  if(!validPlan(p,now))return deny();
  // Return digest rather than granting execution or exposing arbitrary signed fields.
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',payload)),v=>v.toString(16).padStart(2,'0')).join('');
  return Object.freeze({verified:true,executable:false,approval_id:p.approval_id,approval_sha256:digest,operation:p.operation,platform:p.platform,expires:p.expires});
 }catch{return deny();}
}
