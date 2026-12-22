// Offline owner/coordinator enrollment proposal. This module NEVER writes Worker
// bindings or launches/authorizes jobs. Use the actual deployed parser.
import {isolatedProfile} from './cpu-group-runtime.mjs';
import {digestHex} from './file-admission.mjs';
const hex=(x,n)=>typeof x==='string'&&x.length===n&&/^[a-f0-9]+$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const fields=['lineage','commit','source_sha256','notebook_path','scratch_bytes','memory_bytes',
 'read_only_parent','job_local_scratch','persistent_writes','threads','tasks'];
const stable=x=>Array.isArray(x)?x.map(stable):x&&typeof x==='object'?Object.fromEntries(Object.keys(x).sort().map(k=>[k,stable(x[k])])):x;
const text=x=>JSON.stringify(stable(x));
const hash=x=>digestHex('SHA-256',text(x));
const parserEnv=x=>({VINCENT_GENERAL_PARALLEL_CPU_REGISTRY:JSON.stringify(x)});
function validated(registry){
 // isolatedProfile validates every entry even for a nonmatching source.
 if(!registry||!Array.isArray(registry.entries))throw Error('missing live registry');
 isolatedProfile(parserEnv(registry),{});
 return registry;
}
export function routingClassification(registry,reviewed,{serial_active=false}={}){
 const p=isolatedProfile(parserEnv(validated(registry)),reviewed);
 return {route:p?'parallel-cpu':'serial-cpu',lineage:p?.profile.lineage??null,
  cap:registry.cap,hold:serial_active?'EXISTING_SERIAL_RUN':p?null:'SOURCE_NOT_ENROLLED',
  execution_authorized:false,compute_submitted:false};
}
export async function proposeEnrollment(registry,{reviewed,entry,receipt,audit}={}){
 const old=validated(registry);
 if(!reviewed||!entry||!receipt||!audit)throw Error('missing evidence');
 if(!hex(reviewed.commit,40)||!hex(reviewed.source_sha256,64)||!hex(reviewed.review_digest,64)||
    reviewed.commit!==entry.commit||reviewed.source_sha256!==entry.source_sha256||
    reviewed.notebook_path!==entry.notebook_path)throw Error('exact source mismatch');
 // These are inputs from the protected coordinator after external verification,
 // not independent proof of permission or a client-callable admission service.
 if(receipt.commit!==reviewed.commit||receipt.digest!==reviewed.review_digest||
    receipt.source_sha256!==reviewed.source_sha256||!id(receipt.ci_run)||
    receipt.reviewed_ci!=='success'||receipt.owner_review_verified!==true||
    receipt.source_already_consumed!==false)throw Error('review evidence incomplete');
 if(audit.parent_read_only!==true||audit.unique_job_scratch!==true||
    audit.no_remote_writes!==true||audit.free_only!==true||
    audit.reporting_complete!==true||audit.resource_budget_reviewed!==true||
    audit.data_admission_verified!==true)throw Error('isolation / reporting / admission HOLD');
 if(Object.keys(entry).sort().join('|')!==fields.slice().sort().join('|'))throw Error('entry shape');
 const existing=old.entries.find(e=>e.source_sha256===entry.source_sha256);
 if(existing&&text(existing)!==text(entry))throw Error('source identity already registered');
 if(!existing&&old.entries.length>=48)throw Error('registry full; do not prune history');
 const next=existing?structuredClone(old):{...structuredClone(old),entries:[...structuredClone(old.entries),structuredClone(entry)]};
 const admitted=isolatedProfile(parserEnv(next),reviewed);
 if(!admitted||admitted.profile.lineage!==entry.lineage)throw Error('registry rejected');
 return {status:existing?'ALREADY_ENROLLED':'PROPOSED_APPEND_ONLY',
  previous_sha256:await hash(old),proposed_sha256:await hash(next),registry:next,
  execution_authorized:false,compute_submitted:false,deployed:false};
}
// Compare against a fresh privileged settings read before a separate approved
// version update. Never merge concurrent registry edits or rebase silently.
export async function verifyPriorRegistry(live,proposal){
 return await hash(validated(live))===proposal?.previous_sha256;
}
