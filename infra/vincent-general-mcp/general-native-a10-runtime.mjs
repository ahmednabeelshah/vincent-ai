import {nativeGateEnabled} from './native-gate-config.mjs';
import {freeEditionEnrollment} from './general-native-runtime.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {settingsDigest} from './saved-job-launcher.mjs';
import {digestHex} from './file-admission.mjs';
import {V10_CPU_REVIEW,v10CPUResultOK,nativeProfile,v10ResultOK,v10TimeoutEvidence,v10InventoryResultOK,v10SmokeResultOK,v10FirstResultOK,V10_FIRST_SOURCE_IDENTITY,v10Continue2PriorOK,v10Continue2ResultOK,v10Eval1PriorOK,v10Eval1ResultOK,v10Eval2PriorOK,v10Eval2ResultOK,v10Eval2AllocationFailureOK,v10Eval2RecoveryFailureOK,v10Eval2RecoveryHistoryOK,V10_EVAL2_RECOVERY_JOB,V10_EVAL2_RECOVERY_PRIOR} from './general-native-a10-contract.mjs';
const id=x=>Number.isSafeInteger(x)&&x>0;
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);
export function createA10Runtime(env,{journal,api=makeGeneralDatabricksTransport(env),clock=()=>Math.floor(Date.now()/1000),inspect=inspectReadiness,kind='a10'}={}){
 const profile=nativeProfile(kind);
 const {commit:A10_COMMIT,path:A10_PATH,runner:A10_RUNNER,repo:A10_REPO,timeout:A10_TIMEOUT,request:A10_REQUEST,bundle:A10_BUNDLE,jobOK:a10JobOK}=profile;
 const enabled=()=>env.VINCENT_GENERAL_EXECUTION_ENABLED==='true'&&nativeGateEnabled(env,profile.gate)&&!!freeEditionEnrollment(env);
 async function reviewed(){
  if(kind==='v10cpu'){
   if(await digestHex('SHA-256',JSON.stringify(V10_CPU_REVIEW))!==A10_BUNDLE||V10_CPU_REVIEW.commit!==A10_COMMIT)return false;
   const j=await api.getRun(V10_CPU_REVIEW.prior_run),t=j.tasks?.[0];
   if(j.job_id!==1124694869619994||j.state?.life_cycle_state!=='TERMINATED'||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1||t?.state?.result_state!=='SUCCESS'||!id(t.run_id))return false;
   const o=await api.getOutput(t.run_id);if(o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string')return false;
   const q=JSON.parse(o.notebook_output.result);
   return v10Eval2PriorOK(q)&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v10eval2'||kind==='v10eval2retry'||kind==='v10eval2recover'){
   if(kind==='v10eval2recover'){if(!await api.verifyV10AllocationHistory('v10eval2'))return false;}
   if(kind==='v10eval2retry'){
    const old=await api.findNativeA10Job('v10eval2');
    if(old?.job_id!==100756112870191||!nativeProfile('v10eval2').jobOK(old))return false;
    const history=await api.listNativeA10Runs(old.job_id,'v10eval2');
    if(history.length!==1||history[0].run_id!==440211184674865||history[0].state!=='INTERNAL_ERROR')return false;
    const failed=await api.getRun(440211184674865);
    if(!v10Eval2AllocationFailureOK(failed))return false;
   }
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V10_EVAL2_REVIEW??'null');
   const expected={"schema":"vincent-reviewed-v10-evaluation-slot2-v1","source_commit":"b7006799d2ff00c1ef1abcc68debd0bcb98eca97","source_identity":"86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562","bundle_digest":"01d2e50d29324487ed9d4be1bc490607cf1496cb5bf44ebbd61446adde6535f8","source_ci_run":49235944456,"source_ci_conclusion":"success","prior_run_id":24405354338342,"prior_job_id":1124694869619994,"prior_steps":0,"prior_records":267,"candidate_manifest":"482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566","candidate_path":"/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_bounded_v2/candidates/b1429e3187ba463e8fe1f7275258ea93","candidate_bytes":839101659,"stage":"evaluate","slot":2,"evaluation_store_limit_bytes":2151677952,"max_snapshots":0,"timeout_seconds":1800,"remote_quota_verified":false,"paid_compute":false,"prior_interrupted_stage":"ablate-blocks-0004","prior_evaluation_executor_commit":"2cf2b096a865e0b163f5e8b161875415d5353171"};
   if(!r||Object.keys(r).length!==Object.keys(expected).length||Object.keys(expected).some(k=>r[k]!==expected[k]))return false;
   const a=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW,b=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW_CONT;
   if(typeof a!=='string'||typeof b!=='string'||a.length>5000||b.length>5000)return false;
   const base=JSON.parse(a+b);
   if(!(base.commit===A10_COMMIT&&base.digest===A10_BUNDLE&&base.source_identity===V10_FIRST_SOURCE_IDENTITY&&base.ci_run_id===49235944456&&base.ci_conclusion==='success'&&Array.isArray(base.files)&&base.files.length===17&&await digestHex('SHA-256',JSON.stringify(base.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.prior_run_id),t=j.tasks?.[0];
   if(j.run_id!==r.prior_run_id||j.job_id!==r.prior_job_id||j.state?.life_cycle_state!=='TERMINATED'||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1||t?.state?.result_state!=='SUCCESS'||!id(t.run_id))return false;
   const prior=await api.findNativeA10Job('v10eval1');
   if(prior?.job_id!==r.prior_job_id||!nativeProfile('v10eval1').jobOK(prior))return false;
   const o=await api.getOutput(t.run_id);
   if(o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string')return false;
   const q=JSON.parse(o.notebook_output.result);
   return v10Eval2PriorOK(q)&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v10eval1'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V10_EVAL1_REVIEW??'null');
   const expected={"schema":"vincent-reviewed-v10-evaluation-slot1-v1","source_commit":"b7006799d2ff00c1ef1abcc68debd0bcb98eca97","source_identity":"86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562","bundle_digest":"01d2e50d29324487ed9d4be1bc490607cf1496cb5bf44ebbd61446adde6535f8","source_ci_run":49235944456,"source_ci_conclusion":"success","prior_run_id":486702915634907,"prior_job_id":995753503242406,"prior_steps":1024,"prior_records":76,"candidate_manifest":"482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566","candidate_path":"/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_bounded_v2/candidates/b1429e3187ba463e8fe1f7275258ea93","candidate_bytes":839101659,"stage":"evaluate","slot":1,"evaluation_store_limit_bytes":2151677952,"max_snapshots":0,"timeout_seconds":1800,"remote_quota_verified":false,"paid_compute":false};
   if(!r||Object.keys(r).length!==Object.keys(expected).length||Object.keys(expected).some(k=>r[k]!==expected[k]))return false;
   const a=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW,b=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW_CONT;
   if(typeof a!=='string'||typeof b!=='string'||a.length>5000||b.length>5000)return false;
   const base=JSON.parse(a+b);
   if(!(base.commit===A10_COMMIT&&base.digest===A10_BUNDLE&&base.source_identity===V10_FIRST_SOURCE_IDENTITY&&base.ci_run_id===49235944456&&base.ci_conclusion==='success'&&Array.isArray(base.files)&&base.files.length===17&&await digestHex('SHA-256',JSON.stringify(base.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.prior_run_id),t=j.tasks?.[0];
   if(j.run_id!==r.prior_run_id||j.job_id!==r.prior_job_id||j.state?.life_cycle_state!=='TERMINATED'||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1||t?.state?.result_state!=='SUCCESS'||!id(t.run_id))return false;
   const prior=await api.findNativeA10Job('v10continue2');
   if(prior?.job_id!==r.prior_job_id||!nativeProfile('v10continue2').jobOK(prior))return false;
   const o=await api.getOutput(t.run_id);
   if(o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string')return false;
   const q=JSON.parse(o.notebook_output.result);
   return v10Eval1PriorOK(q)&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v10continue2'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V10_CONTINUE2_REVIEW??'null');
   const expected={"schema":"vincent-reviewed-v10-continuation-slot2-v1","source_commit":"b7006799d2ff00c1ef1abcc68debd0bcb98eca97","source_identity":"86294418075cf781ce35993d480c4a94c2c99ed5bcc00d24ec89c9f7a759a562","bundle_digest":"01d2e50d29324487ed9d4be1bc490607cf1496cb5bf44ebbd61446adde6535f8","source_ci_run":49235944456,"source_ci_conclusion":"success","prior_run_id":454164461444715,"prior_job_id":53953734576865,"prior_steps":128,"prior_records":68,"prior_storage_bytes":892574250,"stage":"train","slot":2,"target_steps":1024,"training_store_limit_bytes":15036579840,"max_snapshot_attempts":12,"max_candidate_bytes":1073741824,"timeout_seconds":1800,"remote_quota_verified":false,"paid_compute":false};
   if(!r||Object.keys(r).length!==Object.keys(expected).length||Object.keys(expected).some(k=>r[k]!==expected[k]))return false;
   // Reuse the exact previously approved source bundle, not new executable code.
   const a=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW,b=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW_CONT;
   if(typeof a!=='string'||typeof b!=='string'||a.length>5000||b.length>5000)return false;
   const base=JSON.parse(a+b);
   if(!(base.commit===A10_COMMIT&&base.digest===A10_BUNDLE&&base.source_identity===V10_FIRST_SOURCE_IDENTITY&&base.ci_run_id===49235944456&&base.ci_conclusion==='success'&&Array.isArray(base.files)&&base.files.length===17&&await digestHex('SHA-256',JSON.stringify(base.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.prior_run_id),t=j.tasks?.[0];
   if(j.run_id!==r.prior_run_id||j.job_id!==r.prior_job_id||j.state?.life_cycle_state!=='TERMINATED'||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1||t?.state?.result_state!=='SUCCESS'||!id(t.run_id))return false;
   const first=await api.findNativeA10Job('v10first');
   if(first?.job_id!==r.prior_job_id||!nativeProfile('v10first').jobOK(first))return false;
   const o=await api.getOutput(t.run_id);
   if(o.notebook_output?.truncated||typeof o.notebook_output?.result!=='string')return false;
   const q=JSON.parse(o.notebook_output.result);
   return v10Continue2PriorOK(q)&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v10first'){
   const a=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW,b=env.VINCENT_GENERAL_NATIVE_V10_FIRST_REVIEW_CONT;
   if(typeof a!=='string'||typeof b!=='string'||!a||!b||a.length>5000||b.length>5000)return false;
   const r=JSON.parse(a+b);
   if(!(r?.schema==='vincent-reviewed-v10-first-slice-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.source_identity===V10_FIRST_SOURCE_IDENTITY&&r.ci_run_id===49235944456&&r.ci_conclusion==='success'&&r.smoke_run_id===6389979356549&&r.parent_run_id===751481939634951&&r.base_source_commit==='38efb3c7d8734a326a278387095f15e998ac73f2'&&r.base_source_manifest_digest==='b122ab35e62b7b02cadb7784bb23c1d0a00881f04edab41a7fd2fd43b1bdde6e'&&r.stage==='train'&&r.slot===1&&r.target_steps===1024&&r.max_slice_steps===128&&r.storage_limit_bytes===1342177280&&r.max_snapshots===1&&r.remote_quota_verified===false&&r.paid_compute===false&&Array.isArray(r.files)&&r.files.length===17&&r.files[0].path===A10_PATH+'.py'&&new Set(r.files.map(x=>x.path)).size===17&&r.files.every(x=>x.repository==='ahmednabeelshah/vincent-ai'&&x.commit===A10_COMMIT&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.smoke_run_id),api.getRun(r.parent_run_id)]);
   if(j.run_id!==r.smoke_run_id||j.job_id!==671374001062646||k.run_id!==r.parent_run_id||k.job_id!==120904808738968||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1||v.tasks[0].state?.result_state!=='SUCCESS'))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return v10SmokeResultOK(q)&&q.exact_resume_parity===true&&q.effective_runner_sha256===runner&&q.snapshot_bytes[0]===883527303&&q.snapshot_bytes[1]===883527431&&z.status==='A10G_V9B_RECOVERY_COMPLETED'&&z.peers===27&&z.post_training_blocks===56&&z.reload_exact===true&&z.checkpoint?.manifest_sha256==='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661'&&z.checkpoint.public_distribution===false&&z.effective_runner_sha256===runner;
  }
  if(kind==='v10smoke'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V10_SMOKE_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-v10-gpu-recovery-smoke-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49232893964&&r.ci_conclusion==='success'&&r.base_source_commit==='38efb3c7d8734a326a278387095f15e998ac73f2'&&r.base_source_manifest_digest==='b122ab35e62b7b02cadb7784bb23c1d0a00881f04edab41a7fd2fd43b1bdde6e'&&r.parent_run_id===751481939634951&&r.teacher_run_id===906575135843923&&r.persistent_writes===false&&r.paid_compute===false&&Array.isArray(r.files)&&r.files.length===1&&r.files[0].repository==='ahmednabeelshah/vincent-ai'&&r.files[0].commit===A10_COMMIT&&r.files[0].path===A10_PATH+'.py'&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.parent_run_id),api.getRun(r.teacher_run_id)]);
   if(j.run_id!==r.parent_run_id||k.run_id!==r.teacher_run_id||j.job_id!==120904808738968||k.job_id!==857481710093288||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1||v.tasks[0].state?.result_state!=='SUCCESS'))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return q.status==='A10G_V9B_RECOVERY_COMPLETED'&&q.peers===27&&q.post_training_blocks===56&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661'&&q.checkpoint.public_distribution===false&&q.effective_runner_sha256===runner&&z.status==='A10G_ALL_PEER_EXPANSION_COMPLETED'&&z.peers===27&&z.reload_exact===true&&z.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&z.checkpoint?.manifest_sha256==='d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd'&&z.checkpoint.public_distribution===false&&z.effective_runner_sha256===runner;
  }
  if(kind==='v10inventory'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V10_INVENTORY_REVIEW??'null');
   const paths=[A10_PATH+'.py','vincent/neural_fusion/v10_inventory.py','vincent/__init__.py','vincent/neural_fusion/__init__.py'];
   return !!(r?.schema==='vincent-reviewed-v10-inventory-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&
    r.ci_run_id===49226178472&&r.ci_conclusion==='success'&&Array.isArray(r.files)&&r.files.length===paths.length&&
    r.files.every((x,i)=>x.path===paths[i]&&x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&
    await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE);
  }
  if(kind==='v10functional'){
   const part1=env.VINCENT_GENERAL_NATIVE_V10_FUNCTIONAL_REVIEW,part2=env.VINCENT_GENERAL_NATIVE_V10_FUNCTIONAL_REVIEW_CONT;
   if(typeof part1!=='string'||typeof part2!=='string'||!part1||!part2||part1.length>5000||part2.length>5000)return false;
   const r=JSON.parse(part1+part2);
   if(!(r?.schema==='vincent-reviewed-v10-functional-fusion-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49215912122&&r.ci_conclusion==='success'&&r.parent_run_id===751481939634951&&r.quality_run_id===523821585112837&&r.parent_review_digest==='6836729491e374a4fa1ab999ad4e1b779a9bc8a09beb8d2966caf245d23dcd68'&&Array.isArray(r.files)&&r.files.length===28&&r.files[0].path===A10_PATH+'.py'&&new Set(r.files.map(x=>x.path)).size===28&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.parent_run_id),api.getRun(r.quality_run_id)]);
   if(j.run_id!==r.parent_run_id||k.run_id!==r.quality_run_id||j.job_id!==120904808738968||k.job_id!==210415687390957||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1||v.tasks[0].state?.result_state!=='SUCCESS'))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return q.status==='A10G_V9B_RECOVERY_COMPLETED'&&q.peers===27&&q.post_training_blocks===56&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661'&&q.checkpoint?.public_distribution===false&&q.report_sha256==='54c3503a6f8bdb1e0fc3a161a9354c0ccfbd00f18e1d6fa3862deb9daaabca14'&&q.promotion_allowed===false&&q.effective_runner_sha256===runner&&z.status==='A10G_V7_PAIRED_EVALUATION_COMPLETED'&&z.source_v7_run===906575135843923&&z.report_sha256==='83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa'&&z.overall?.tested===176&&z.overall?.candidate_correct===12&&z.effective_runner_sha256===runner;
  }
  if(kind==='v9brecovery'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V9B_RECOVERY_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-v9b-recovery-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49197675709&&r.ci_conclusion==='success'&&r.parent_run_id===1053047541403595&&r.quality_run_id===523821585112837&&r.parent_review_digest==='979fa2da8151a623ae811c592d12bf26b81f4a1d9c3eacfcc060abe32de63093'&&Array.isArray(r.files)&&r.files.length===17&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.parent_run_id),api.getRun(r.quality_run_id)]);
   if(j.job_id!==573653954233933||k.job_id!==210415687390957||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return q.status==='A10G_V9_RETENTION_COMPLETED'&&q.peers===27&&q.post_training_blocks===56&&q.quality?.overall?.v9_correct===10&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd'&&q.checkpoint?.public_distribution===false&&q.report_sha256==='a3cf5930448a4e5bf3db423c72b8194d62cdba3062b90d11755d2f4b37470482'&&q.effective_runner_sha256===runner&&z.status==='A10G_V7_PAIRED_EVALUATION_COMPLETED'&&z.source_v7_run===906575135843923&&z.report_sha256==='83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa'&&z.overall?.tested===176&&z.overall?.candidate_correct===12&&z.effective_runner_sha256===runner;
  }
  if(kind==='v9retention'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V9_RETENTION_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-v9-retention-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49196619072&&r.ci_conclusion==='success'&&r.parent_run_id===326076677643233&&r.quality_run_id===523821585112837&&r.parent_review_digest==='8dfd19f76cbdb3b8d94b54e62f57c45842ddae98475d3404eb04d8bf8f1be5f5'&&Array.isArray(r.files)&&r.files.length===16&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.parent_run_id),api.getRun(r.quality_run_id)]);
   if(j.job_id!==995427197956787||k.job_id!==210415687390957||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return q.status==='A10G_V8_PROGRESSIVE_COMPLETED'&&q.peers===27&&q.post_training_blocks===47&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1'&&q.checkpoint?.public_distribution===false&&q.report_sha256==='1062b503408146c2e9f5c1c9ec839cb83ecfc8953d794428f9d5d9fe72b08a77'&&q.effective_runner_sha256===runner&&z.status==='A10G_V7_PAIRED_EVALUATION_COMPLETED'&&z.source_v7_run===906575135843923&&z.report_sha256==='83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa'&&z.overall?.tested===176&&z.overall?.candidate_correct===12&&z.effective_runner_sha256===runner;
  }
  if(kind==='v8progressive'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V8_PROGRESSIVE_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-v8-progressive-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49194407004&&r.ci_conclusion==='success'&&r.parent_run_id===906575135843923&&r.quality_run_id===523821585112837&&r.parent_review_digest==='ed04679eb36f12d0c14b45a8f6d8c0d6f01508c8c6a193e588da9de3b0a9ca51'&&Array.isArray(r.files)&&r.files.length===13&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const [j,k]=await Promise.all([api.getRun(r.parent_run_id),api.getRun(r.quality_run_id)]);
   if(j.job_id!==857481710093288||k.job_id!==210415687390957||[j,k].some(v=>v.state?.result_state!=='SUCCESS'||v.state?.life_cycle_state!=='TERMINATED'||v.tasks?.length!==1))return false;
   const [o,p]=await Promise.all([api.getOutput(j.tasks[0].run_id),api.getOutput(k.tasks[0].run_id)]);
   if(o.notebook_output?.truncated||p.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result),z=JSON.parse(p.notebook_output.result),runner=await digestHex('SHA-256',A10_RUNNER);
   return q.status==='A10G_ALL_PEER_EXPANSION_COMPLETED'&&q.peers===27&&q.post_training_blocks===29&&q.trained===true&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd'&&q.checkpoint?.public_distribution===false&&q.effective_runner_sha256===runner&&z.status==='A10G_V7_PAIRED_EVALUATION_COMPLETED'&&z.source_v7_run===r.parent_run_id&&z.v7_manifest_sha256===q.checkpoint.manifest_sha256&&z.report_sha256==='83860a38b8a820accb777e1d13224545e2631854f062c4e60b88109afa0c73fa'&&z.overall?.tested===176&&z.overall?.candidate_correct===12&&z.overall?.regressions===2&&z.effective_runner_sha256===runner;
  }
  if(kind==='v7quality'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_V7_QUALITY_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-v7-quality-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49191519653&&r.ci_conclusion==='success'&&r.parent_run_id===906575135843923&&r.parent_review_digest==='1feb2ba8cd5d5fe6f05fdd57f3d0ccb9304a406df64173e1d05540f05d2f60b3'&&Array.isArray(r.files)&&r.files.length===13&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==857481710093288||j.state?.result_state!=='SUCCESS'||j.state?.life_cycle_state!=='TERMINATED'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_ALL_PEER_EXPANSION_COMPLETED'&&q.peers===27&&q.blocks_verified===29&&q.post_training_blocks===29&&q.trained===true&&q.reload_exact===true&&q.checkpoint?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&q.checkpoint?.manifest_sha256==='d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd'&&q.checkpoint?.public_distribution===false&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='allpeer2'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_ALL_PEER_RETRY_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-all-peer-v2'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49190308115&&r.ci_conclusion==='success'&&r.cpu_run_id===49184897485&&r.failed_run_id===785693913359816&&r.parent_run_id===813851299068764&&r.parent_review_digest==='ce2437aef5ba4cab8d5dbc8c0c334f7f4f783f94164781a8202b1a69b2c6bed7'&&Array.isArray(r.files)&&r.files.length===10&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const failed=await api.getRun(r.failed_run_id);
   if(failed.job_id!==826584803877739||failed.state?.result_state!=='FAILED'||!terminal.has(failed.state?.life_cycle_state)||failed.tasks?.length!==1)return false;
   const failOut=await api.getOutput(failed.tasks[0].run_id);
   if(!String(failOut.error??failOut.error_trace??'').includes('No encodable examples for registered source kind: verified_real_reference'))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==251955271072327||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_STRUCTURED_ARITHMETIC_COMPLETED'&&q.checkpoint_reload_exact===true&&q.peer_count===27&&q.checkpoint?.manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='allpeer'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_ALL_PEER_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-all-peer-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49188931329&&r.ci_conclusion==='success'&&r.cpu_run_id===49184897485&&r.parent_run_id===813851299068764&&r.parent_review_digest==='ce2437aef5ba4cab8d5dbc8c0c334f7f4f783f94164781a8202b1a69b2c6bed7'&&Array.isArray(r.files)&&r.files.length===10&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai'&&/^[a-f0-9]{64}$/.test(x.sha256))&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==251955271072327||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_STRUCTURED_ARITHMETIC_COMPLETED'&&q.checkpoint_reload_exact===true&&q.peer_count===27&&q.checkpoint?.manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='composition'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_COMP_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-composition-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49143901495&&r.ci_conclusion==='success'&&r.parent_run_id===591691024724730&&r.parent_review_digest==='f93809ad483789d1bbe0602f80546c45931b9843b7353c5711b7056d466d35ef'&&Array.isArray(r.files)&&r.files.length===2&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==905802059299449||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_DIGIT_COMPONENT_COMPLETED'&&q.typed_gate_passed===true&&q.parent_peer_count===27&&q.checkpoint?.sha256==='48c8800d7ad93cd6fe2f140148079943ea340240ed9f6a9d3ff9e2729a3e1b86'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='digit'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_DIGIT_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-digit-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49142771972&&r.ci_conclusion==='success'&&r.parent_run_id===813851299068764&&r.parent_review_digest==='ce2437aef5ba4cab8d5dbc8c0c334f7f4f783f94164781a8202b1a69b2c6bed7'&&Array.isArray(r.files)&&r.files.length===2&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==251955271072327||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_STRUCTURED_ARITHMETIC_COMPLETED'&&q.checkpoint_reload_exact===true&&q.peer_count===27&&q.checkpoint?.manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='structured'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_STRUCT_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-structured-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49135996431&&r.ci_conclusion==='success'&&r.parent_run_id===364548506031053&&r.parent_review_digest==='b4477359a942b7170e99bc60d01e91e5dd84750c12db3dab365bc984132d5fe7'&&Array.isArray(r.files)&&r.files.length===2&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==1033198057695546||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_ARITHMETIC_CONTINUATION_COMPLETED'&&q.checkpoint_reload_exact===true&&q.peer_count===27&&q.checkpoint?.manifest_sha256==='330943887ece7469786b96c6a921a901c095daa07001c04ff793c56b72c560de'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='arith'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_ARITH_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-arithmetic-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&r.ci_run_id===49134194699&&r.ci_conclusion==='success'&&r.parent_run_id===947789435975221&&r.parent_review_digest==='8d6afe1ead6a444731781115b6007df521db840329248bdb4bf1b09a0f74a6ae'&&Array.isArray(r.files)&&r.files.length===2&&r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const j=await api.getRun(r.parent_run_id);
   if(j.job_id!==988584781354774||j.state?.result_state!=='SUCCESS'||j.tasks?.length!==1)return false;
   const o=await api.getOutput(j.tasks[0].run_id);
   if(o.notebook_output?.truncated)return false;
   const q=JSON.parse(o.notebook_output.result);
   return q.status==='A10G_SAMPLED_PEER_PILOT_COMPLETED'&&q.checkpoint_reload_exact===true&&q.peer_count===27&&q.checkpoint?.manifest_sha256==='d6ca8939e2232c532475cb73d0eb99d5fc7c0281148e64367950e9ac2cffb781'&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='pilot'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_PILOT_REVIEW??'null');
   if(!(r?.schema==='vincent-reviewed-pilot-v1'&&r.commit===A10_COMMIT&&r.digest===A10_BUNDLE&&
     r.regression_run_id===49129108906&&r.regression_step_conclusion==='success'&&r.staging_run_id===505978924527108&&
     r.hardware_run_id===667018175572752&&Array.isArray(r.files)&&r.files.length===10&&
     r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&
     await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE))return false;
   const stage=await api.getRun(r.staging_run_id),gpu=await api.getRun(r.hardware_run_id);
   if(stage.job_id!==905585991339416||stage.state?.result_state!=='SUCCESS'||stage.tasks?.length!==1||
      gpu.job_id!==1051045724702682||gpu.state?.result_state!=='SUCCESS'||gpu.tasks?.length!==1)return false;
   const [s,g]=await Promise.all([api.getOutput(stage.tasks[0].run_id),api.getOutput(gpu.tasks[0].run_id)]);
   if(s.notebook_output?.truncated||g.notebook_output?.truncated)return false;
   const x=JSON.parse(s.notebook_output.result),y=JSON.parse(g.notebook_output.result);
   return x.status==='NATIVE_INPUTS_STAGED_VERIFIED'&&x.staged_bytes===33427040&&
    x.files?.['corpus/reference-structured-clean.jsonl']?.sha256==='de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c'&&
    y.status==='GPU_PREFLIGHT_MEASURED'&&y.gpu_probe===true&&y.gpu_name==='NVIDIA A10G'&&y.bf16_supported===true&&
    x.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER)&&y.effective_runner_sha256===x.effective_runner_sha256;
  }
  if(kind==='stage'){
   const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_STAGE_REVIEW??'null');
   return r?.schema==='vincent-reviewed-stage-v1'&&r.commit===A10_COMMIT&&r.ci_run_id===49126302208&&
    r.ci_conclusion==='success'&&r.metadata_commit==='9fc244a5c4058aec477c338a7ea37a6cebe83574'&&
    r.digest===A10_BUNDLE&&Array.isArray(r.files)&&r.files.length===6&&
    r.files[0].path===A10_PATH+'.py'&&r.files.every(x=>x.commit===A10_COMMIT&&x.repository==='ahmednabeelshah/vincent-ai')&&
    await digestHex('SHA-256',JSON.stringify(r.files))===A10_BUNDLE;
  }
  const r=JSON.parse(env.VINCENT_GENERAL_NATIVE_REVIEW_RECEIPT??'null');
  return r?.schema==='vincent-immutable-source-review-v1'&&r.commit===A10_COMMIT&&r.path===A10_PATH+'.py'&&
    r.repository==='ahmednabeelshah/vincent-ai'&&r.bundle_digest===A10_BUNDLE&&r.review_workflow==='vincent-native-runtime-check-20261213-v41';
 }
 const approvalDigest=(jobId,sha)=>digestHex('SHA-256',JSON.stringify([kind==='a10'?'vincent-native-a10-preflight-v1':kind==='v10eval2recover'?'vincent-native-v10-evaluation-slot2-recover-v1':kind==='v10eval2retry'?'vincent-native-v10-evaluation-slot2-retry-v1':kind==='v10eval2'?'vincent-native-v10-evaluation-slot2-v1':kind==='v10eval1'?'vincent-native-v10-evaluation-slot1-v1':kind==='v10continue2'?'vincent-native-v10-continuation-slot2-v1':kind==='v10first'?'vincent-native-v10-first-slice-v1':kind==='v10smoke'?'vincent-native-v10-gpu-recovery-smoke-v1':kind==='v10cpu'?'vincent-native-v10-cpu-evaluation-v1':kind==='v10inventory'?'vincent-native-v10-inventory-v1':kind==='stage'?'vincent-native-input-stage-v1':kind==='arith'?'vincent-native-arithmetic-v1':kind==='structured'?'vincent-native-structured-v1':kind==='digit'?'vincent-native-digit-v1':kind==='composition'?'vincent-native-composition-v1':kind==='allpeer'?'vincent-native-all-peer-v1':kind==='allpeer2'?'vincent-native-all-peer-v2':kind==='v7quality'?'vincent-native-v7-quality-v1':kind==='v10functional'?'vincent-native-v10-functional-fusion-v1':kind==='v9brecovery'?'vincent-native-v9b-recovery-v1':kind==='v9retention'?'vincent-native-v9-retention-v1':kind==='v8progressive'?'vincent-native-v8-progressive-v1':'vincent-native-a10-pilot-v1',jobId,A10_REQUEST,A10_BUNDLE,sha]));
 async function register(){
  if(!enabled()||!await reviewed())return {status:'DENIED'};
  const e=await inspect(env,api);
  if(e.status!=='SCOPED_EVIDENCE_VERIFIED'||!e.runner_verified||!e.both_registries_idle||e.visible_active_count!==0)return {status:'HOLD_MANAGED_INVENTORY'};
  const {job,created}=kind==='v10eval2recover'?{job:await api.findNativeA10Job(kind),created:false}:await api.ensureNativeA10Job(kind);
  if(kind==='v10eval2recover'&&(job?.job_id!==V10_EVAL2_RECOVERY_JOB||!await api.verifyV10AllocationHistory(kind)))return {status:'HOLD_RECOVERY_HISTORY'};
  if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  return {status:profile.registered,job_id:job.job_id,canonical_digest:await settingsDigest(job.settings),created,
    source_commit:A10_COMMIT,bundle_digest:A10_BUNDLE,accelerator:profile.accelerator,timeout_seconds:A10_TIMEOUT,paid_compute:false};
 }
 async function submit(reg){
  if(!enabled()||!await reviewed()||reg?.status!==profile.registered||!id(reg.job_id))return {status:'DENIED'};
  const cur=await journal.current();if(cur?.status!=='IDLE')return {status:'HOLD_JOURNAL',state:cur?.status,run_id:cur?.run_id??null};
  const job=await api.findNativeA10Job(kind);
  if(job?.job_id!==reg.job_id||!a10JobOK(job)||await settingsDigest(job.settings)!==reg.canonical_digest)return {status:'HOLD_JOB_SETTINGS'};
  const history=await api.listNativeA10Runs(job.job_id,kind);
  if(kind==='v10eval2recover'&&(job.job_id!==V10_EVAL2_RECOVERY_JOB||!await api.verifyV10AllocationHistory(kind)))return {status:'HOLD_RECOVERY_HISTORY'};
  if(kind!=='v10eval2recover'&&history.length)return {status:kind==='v10eval2retry'?'EXISTING_V10_EVAL2_RETRY_RUN':kind==='v10eval2'?'EXISTING_V10_EVAL2_RUN':kind==='v10eval1'?'EXISTING_V10_EVAL1_RUN':kind==='v10continue2'?'EXISTING_V10_CONTINUE2_RUN':kind==='v10first'?'EXISTING_V10_FIRST_RUN':kind==='v10smoke'?'EXISTING_V10_SMOKE_RUN':kind==='v10cpu'?'EXISTING_V10_CPU_RUN':kind==='v10inventory'?'EXISTING_V10_INVENTORY_RUN':kind==='stage'?'EXISTING_STAGE_RUN':kind==='pilot'?'EXISTING_PILOT_RUN':kind==='arith'?'EXISTING_ARITH_RUN':kind==='structured'?'EXISTING_STRUCT_RUN':kind==='digit'?'EXISTING_DIGIT_RUN':kind==='composition'?'EXISTING_COMP_RUN':kind==='allpeer'?'EXISTING_ALL_PEER_RUN':kind==='allpeer2'?'EXISTING_ALL_PEER_RETRY_RUN':kind==='v7quality'?'EXISTING_V7_QUALITY_RUN':kind==='v10functional'?'EXISTING_V10_FUNCTIONAL_RUN':kind==='v9brecovery'?'EXISTING_V9B_RECOVERY_RUN':kind==='v9retention'?'EXISTING_V9_RETENTION_RUN':kind==='v8progressive'?'EXISTING_V8_PROGRESSIVE_RUN':'EXISTING_A10_RUN',...history[0],job_id:job.job_id};
  const active=await api.listActiveRuns(),now=clock();
  if(active.length)return {status:'HOLD_ACTIVE_RUN'};
  const approval_sha256=await approvalDigest(job.job_id,reg.canonical_digest);
  const lease=await journal.reserve({approval:{approval_id:A10_REQUEST,approval_sha256,expires:now+A10_TIMEOUT+120,verified:true},
   inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:active},now});
  if(lease?.status!=='RESERVED')return {status:lease?.status??'HOLD_LEASE'};
  if((await journal.markSubmissionUncertain({approval_id:A10_REQUEST,now:clock()}))?.status!=='RECONCILE_SUBMISSION')return {status:'HOLD_RECONCILE'};
  try{
   const r=await api.runNativeA10({job_id:job.job_id,idempotency_token:approval_sha256},reg.canonical_digest,kind);
   const o=await journal.registerObservedRun({approval_id:A10_REQUEST,approval_sha256,run_id:r.run_id});
   return {status:o?.status==='TRACKING'?'SUBMITTED':'RECONCILE_SUBMISSION',job_id:job.job_id,run_id:r.run_id,accelerator:profile.accelerator,settings_digest:reg.canonical_digest};
  }catch(e){return {status:'RECONCILE_SUBMISSION',provider_http_status:e.httpStatus??null,job_id:job.job_id};}
 }
 async function status(runId){
  if(!id(runId))return {status:'DENIED'};
  const cur=await journal.current(),rec=await journal.lookupRun({run_id:runId});
  if(!(rec?.run_id===runId&&rec.approval_id===A10_REQUEST)&&!(cur?.run_id===runId&&cur.approval_id===A10_REQUEST&&cur.recovery_required))return {status:'DENIED'};
  const job=await api.findNativeA10Job(kind);if(!a10JobOK(job))return {status:'HOLD_JOB_SETTINGS'};
  const sha=await settingsDigest(job.settings);
  if(cur?.run_id===runId&&cur.approval_sha256!==await approvalDigest(job.job_id,sha))return {status:'HOLD_JOB_DIGEST'};
  const j=await api.getRun(runId),t=j.tasks?.[0];
  if(j.run_id!==runId||j.job_id!==job.job_id||j.run_type!=='JOB_RUN'||j.tasks?.length!==1||t?.task_key!=='vincent'||
     t.notebook_task?.source!=='GIT'||t.notebook_task?.notebook_path!==A10_PATH||
     (j.run_as_user_name!=null&&j.run_as_user_name!==A10_RUNNER)||(j.git_source?.git_url!=null&&j.git_source.git_url!==A10_REPO)||
     (j.git_source?.git_commit!=null&&j.git_source.git_commit!==A10_COMMIT)||
     (j.git_source?.git_snapshot?.used_commit!=null&&j.git_source.git_snapshot.used_commit!==A10_COMMIT)||
     (t.compute?.hardware_accelerator!=null&&t.compute.hardware_accelerator!==profile.accelerator))return {status:'HOLD_RUN_IDENTITY'};
  const out={status:profile.runStatus,run_id:runId,job_id:job.job_id,state:j.state?.life_cycle_state,result:j.state?.result_state??null,
   setup_duration_ms:j.setup_duration??null,execution_duration_ms:j.execution_duration??null,run_duration_ms:j.run_duration??null,
   task_state:t.state?.life_cycle_state??null,task_result:t.state?.result_state??null,provider_message:String(t.state?.state_message??j.state?.state_message??'').slice(0,400)};
  if(terminal.has(out.state)&&cur?.run_id===runId){
   const a=await api.listActiveRuns(),now=clock();
   if(!a.length)out.journal_status=(await journal.observeTerminal({approval_id:A10_REQUEST,run_id:runId,now,inventory:{account:'secondary',project:'vincent',complete:true,observed_at:now,unresolved_submission:false,unresolved_cancellation:false,runs:[{run_id:runId,state:out.state}]}})).status;
  }
  if(out.result==='SUCCESS'&&id(t.run_id)){const o=await api.getOutput(t.run_id);if(!o.notebook_output?.truncated&&typeof o.notebook_output?.result==='string'&&o.notebook_output.result.length<32768){try{out.report=JSON.parse(o.notebook_output.result);}catch{out.report_status='INVALID_JSON';}}}
  if((kind==='allpeer'||kind==='allpeer2'||kind==='v7quality'||kind==='v8progressive'||kind==='v9retention'||kind==='v9brecovery'||kind==='v10functional')&&out.result==='FAILED'&&id(t.run_id)){
   try{
    const o=await api.getOutput(t.run_id);
    const raw=String(o.error??o.error_trace??'');
    const safe=raw.replace(/(?:Bearer\s+|(?:token|secret|password|api[_-]?key)\s*[:=]\s*)[^\s,;]+/gi,'[redacted]').replace(/https?:\/\/[^\s"'<>]+/gi,'[url]');
    out.failure={error:safe.slice(0,1600),error_code:String(o.error_code??'').slice(0,80)};
   }catch(e){out.failure={error:'Provider failure details unavailable',http_status:e.httpStatus??null};}
  }
  // Identity, registration, job settings, task source and terminal state have
  // already been checked above. This is read-only and never launches a job.
  if((kind==='v10functional'||kind==='v10smoke'||kind==='v10first'||kind==='v10continue2'||kind==='v10eval1'||kind==='v10eval2'||kind==='v10eval2retry'||kind==='v10eval2recover')&&out.result==='TIMEDOUT'&&terminal.has(out.state)&&id(t.run_id)){
   try{out.failure=v10TimeoutEvidence(await api.getOutput(t.run_id));}
   catch(e){out.failure={output_available:false,http_status:e.httpStatus??null,timeout_stage_verified:false,checkpoint_inspected:false};}
  }
  if((kind==='v10eval2'||kind==='v10eval2retry'||kind==='v10eval2recover')&&out.report){
   out.evaluation_verified=v10Eval2ResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.full_evaluation_complete=out.evaluation_verified&&out.report.status==='A10G_V10_RESUMABLE_EVALUATION_COMPLETED';
   out.quality_accepted=out.full_evaluation_complete&&out.report.quality_acceptance===true;
  }
  if(kind==='v10eval1'&&out.report){
   out.evaluation_verified=v10Eval1ResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.full_evaluation_complete=out.evaluation_verified&&out.report.status==='A10G_V10_RESUMABLE_EVALUATION_COMPLETED';
   out.quality_accepted=out.full_evaluation_complete&&out.report.quality_acceptance===true;
  }
  if(kind==='v10continue2'&&out.report){
   out.continuation_verified=v10Continue2ResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.full_training_complete=out.continuation_verified&&out.report.status==='V10_TRAINING_COMPLETE';
  }
  if(kind==='v10first'&&out.report){
   out.first_slice_verified=v10FirstResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.full_training_complete=false;
  }
  if(kind==='v10smoke'&&out.report){
   out.smoke_report_verified=v10SmokeResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.gpu_recovery_smoke_passed=out.smoke_report_verified&&out.report.exact_resume_parity===true;
  }
  if(kind==='v10cpu'&&out.report){
   out.evaluation_verified=v10CPUResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.full_evaluation_complete=out.evaluation_verified&&out.report.status==='CPU_V10_RESUMABLE_EVALUATION_COMPLETED';
   out.quality_accepted=out.full_evaluation_complete&&out.report.quality_acceptance===true;
  }
  if(kind==='v10inventory'&&out.report){
   out.inventory_verified=v10InventoryResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='stage'&&out.report){
   const q=out.report,files=q.files??{};
   const expected={'expert-chunks.json':'c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646',
     'terms/receipt.json':'af712da8c472e0c477bb63ac91e1e07bbd5d7690bff00dd14d60a99de92cf7d6',
     'corpus/reference-structured-clean.jsonl':'de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c',
     'corpus/receipt.json':'7a06981049e7c20bf953ccf8c9ac37497eab10b4f1e8be8173bf283a62c245ed',
     'validation/data/quant/corpus_v1/validation.jsonl':'0f17129a923f969effcd04adb64c0ca5f5807e609687fa97258a5da4217a7343',
     'validation/data/quant/real_v2/validation.jsonl':'855ae23f282700bc0fa8316b5f005e3400ce451b593f71b094854d36d14ca3f0'};
   out.staging_verified=q.status==='NATIVE_INPUTS_STAGED_VERIFIED'&&q.training_rows===30509&&q.validation_rows===2069&&
    q.staged_bytes===33427040&&q.frozen_test_copied===false&&q.weights_downloaded===false&&q.training_performed===false&&
    Object.keys(files).length===6&&Object.entries(expected).every(([k,h])=>files[k]?.sha256===h)&&
    q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='pilot'&&out.report){
   const q=out.report,ck=q.checkpoint;
   out.pilot_verified=q.status==='A10G_SAMPLED_PEER_PILOT_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.peer_count===27&&
    q.post_training_peers_verified===27&&q.source_backbone===null&&q.steps===64&&q.unique_train_examples_visited===256&&
    q.validation_examples===96&&q.train_rows===31533&&q.validation_rows===2325&&
    q.checkpoint_reload_exact===true&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&
    ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_peer_a10_pilot_v1'&&
    ck.bytes>0&&ck.bytes<=1073741824&&/^[a-f0-9]{64}$/.test(ck.manifest_sha256??'')&&ck.public_distribution===false&&
    q.full_model_fusion===false&&q.general_phase_locked===true&&q.production_ready===false&&
    q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='arith'&&out.report){
   const q=out.report,ck=q.checkpoint;
   out.continuation_verified=q.status==='A10G_ARITHMETIC_CONTINUATION_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.parent_manifest_sha256==='d6ca8939e2232c532475cb73d0eb99d5fc7c0281148e64367950e9ac2cffb781'&&q.steps===256&&q.arithmetic_examples_visited===1536&&q.peer_count===27&&q.before?.tested===32&&q.after?.tested===32&&q.checkpoint_reload_exact===true&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_peer_a10_arithmetic_v2'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.public_distribution===false&&q.production_ready===false&&q.promotion_allowed===false&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='structured'&&out.report){
   const q=out.report,ck=q.checkpoint;
   out.structured_verified=q.status==='A10G_STRUCTURED_ARITHMETIC_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.parent_manifest_sha256==='330943887ece7469786b96c6a921a901c095daa07001c04ff793c56b72c560de'&&q.steps===384&&q.arithmetic_examples_visited===1728&&q.peer_count===27&&q.before?.tested===72&&q.after?.tested===72&&q.old_before?.tested===32&&q.old_after?.tested===32&&q.checkpoint_reload_exact===true&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_peer_a10_structured_v3'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.public_distribution===false&&q.production_ready===false&&q.promotion_allowed===false&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='digit'&&out.report){
   const q=out.report,ck=q.checkpoint,t=q.training,e=q.typed_evaluation;
   out.digit_verified=q.status==='A10G_DIGIT_COMPONENT_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.parent_manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.parent_peer_count===27&&t?.states===1300&&t.steps>0&&t.steps<=1800&&e?.tested===600&&e.typed_operands_only===true&&e.natural_language_acceptance===false&&q.language_benchmark?.tested===72&&q.older_language_benchmark?.tested===32&&q.language_weights_changed===false&&q.reloaded_evaluation_exact===true&&ck?.exact_reload===true&&ck.parent_manifest_sha256===q.parent_manifest_sha256&&/^[a-f0-9]{64}$/.test(ck.sha256??'')&&ck.bytes>0&&ck.bytes<1048576&&ck.public_distribution===false&&q.production_ready===false&&q.promotion_allowed===false&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='composition'&&out.report){
   const q=out.report,e=q.results;
   out.composition_verified=q.status==='A10G_NUMERICAL_COMPOSITION_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.parent_manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.digit_component_sha256==='48c8800d7ad93cd6fe2f140148079943ea340240ed9f6a9d3ff9e2729a3e1b86'&&e?.division?.tested===208&&e.rounded_ratio?.tested===208&&e.structured_routed?.tested===72&&e.financial?.tested===128&&e.unsupported?.tested===8&&e.grammar_based_routing===true&&e.learned_language_routing===false&&e.free_form_acceptance===false&&q.cpu_gpu_table_parity===true&&q.parent_weights_changed===false&&/^[a-f0-9]{64}$/.test(q.private_report_sha256??'')&&q.production_ready===false&&q.promotion_allowed===false&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if((kind==='allpeer'||kind==='allpeer2')&&out.report){
   const q=out.report,ck=q.checkpoint;
   out.all_peer_verified=q.status==='A10G_ALL_PEER_EXPANSION_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.parent_manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.source_cpu_run===49184897485&&q.source_evidence_exact===true&&(kind!=='allpeer2'||(q.max_length===512&&q.preflight_training_sources?.verified_real_reference>0&&q.preflight_validation_sources?.verified_real_reference>0&&q.preflight_training_sources?.synthetic_reference>0&&q.preflight_validation_sources?.synthetic_reference>0))&&q.peers===27&&q.peers_expanded===27&&q.new_blocks===29&&q.blocks_verified===29&&q.complete_sampled_expert_blocks===9&&q.projection_slices===20&&q.decoded_elements===237772800&&q.parent_parity===true&&q.reload_exact===true&&q.trained===true&&q.training_steps===128&&q.unique_train_examples_visited>0&&q.unique_train_examples_visited<=256&&q.post_training_peer_count===27&&q.post_training_blocks===29&&q.training_rows_staged===30509&&q.validation_rows_staged===2069&&q.retained_datasets===29&&q.external_datasets_admitted===0&&[q.parent_validation_ce,q.expanded_validation_ce,q.trained_validation_ce].every(Number.isFinite)&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_all_peer_expansion_v7'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.manifest_sha256===q.checkpoint_manifest_sha256&&/^[a-f0-9]{64}$/.test(ck.manifest_sha256??'')&&ck.public_distribution===false&&q.full_fusion===false&&q.quality_acceptance===false&&q.general_phase_locked===true&&q.production_ready===false&&q.promotion_allowed===false&&/^[a-f0-9]{64}$/.test(q.report_sha256??'')&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v7quality'&&out.report){
   const q=out.report,valid=(r,n)=>r?.tested===n&&[r.baseline_correct,r.candidate_correct,r.baseline_parsed,r.candidate_parsed,r.wins,r.regressions].every(x=>Number.isInteger(x)&&x>=0&&x<=n)&&r.baseline_correct<=r.baseline_parsed&&r.candidate_correct<=r.candidate_parsed&&r.candidate_correct-r.baseline_correct===r.wins-r.regressions;
   out.paired_quality_verified=q.status==='A10G_V7_PAIRED_EVALUATION_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.source_v7_run===906575135843923&&q.v3_manifest_sha256==='94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a'&&q.v7_manifest_sha256==='d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd'&&q.peers===27&&q.new_blocks===29&&valid(q.overall,176)&&valid(q.panels?.legacy_32,32)&&valid(q.panels?.structured_72,72)&&valid(q.panels?.post_checkpoint_paraphrases,72)&&q.provenance?.exact_prompt_overlap===0&&/^[a-f0-9]{64}$/.test(q.provenance?.task_sha256??'')&&[q.models?.v3,q.models?.v7].every(m=>m?.unbatched_generation_parity_checks===6&&Number.isFinite(m.registered_validation?.ce)&&m.registered_validation?.rows>0)&&q.models.v3.registered_validation.rows===q.models.v7.registered_validation.rows&&q.models.v3.registered_validation.supervised_tokens===q.models.v7.registered_validation.supervised_tokens&&q.trained===false&&q.full_fusion===false&&q.quality_acceptance===false&&q.fresh_external_acceptance===false&&q.promotion_allowed===false&&q.general_phase_locked===true&&q.private_report_path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_v7_paired_quality_v1/paired-report.json'&&/^[a-f0-9]{64}$/.test(q.report_sha256??'')&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v10functional'&&out.report){
   out.v10_functional_verified=v10ResultOK(out.report)&&out.report.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
   out.v10_quality_accepted=out.v10_functional_verified&&out.report.quality_acceptance===true;
  }
  if(kind==='v9brecovery'&&out.report){
   const q=out.report,t=q.training,ck=q.checkpoint,z=q.quality?.overall;
   out.v9b_recovery_verified=q.status==='A10G_V9B_RECOVERY_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.source_v8_run===326076677643233&&q.source_v9_run===1053047541403595&&q.source_quality_run===523821585112837&&q.parent_manifest_sha256==='4d1c42f8588a07aae6a9daf76b6fc5af245c93dc97d5e0b32f0867a8bd6178dd'&&q.peers===27&&q.prior_blocks===56&&q.new_blocks===0&&q.post_training_blocks===56&&q.post_training_peers===27&&q.parent_parity===true&&q.v7_probe_parity===true&&q.reload_exact===true&&Number.isInteger(q.new_decoded_elements)&&q.new_decoded_elements===0&&q.new_payload_bytes===0&&(q.source_range_bytes===null||q.source_range_bytes>=q.new_payload_bytes)&&t?.steps===256&&t.presentations===1280&&t.generated_presentations===768&&t.teacher==='V7_all_replay'&&Number.isFinite(t.mean_kl)&&t.examples_per_second>0&&t.registered_presentations?.synthetic_reference===256&&t.registered_presentations?.verified_real_reference===256&&['v7','v8','v9','v9b'].every(v=>q.transfer_diagnostics?.[v]?.tested===24)&&q.excluded_previous_v7_train===256&&q.unbatched_generation_parity_checks===6&&z?.tested===176&&z.v7_correct===12&&z.v8_correct===9&&z.v9_correct===10&&Number.isInteger(z.v9b_correct)&&z.v9b_correct>=0&&z.v9b_correct<=176&&q.task_provenance?.task_sha256==='99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec'&&q.additional_validation_after?.rows===57&&Number.isFinite(q.additional_validation_after.ce)&&q.retained_datasets===29&&q.external_datasets_admitted===0&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_recovery_v9b'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.manifest_sha256===q.checkpoint_manifest_sha256&&/^[a-f0-9]{64}$/.test(ck.manifest_sha256??'')&&ck.public_distribution===false&&q.full_fusion===false&&q.quality_acceptance===false&&q.general_phase_locked===true&&q.promotion_allowed===false&&q.production_ready===false&&/^[a-f0-9]{64}$/.test(q.report_sha256??'')&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v9retention'&&out.report){
   const q=out.report,t=q.training,ck=q.checkpoint,z=q.quality?.overall;
   out.v9_retention_verified=q.status==='A10G_V9_RETENTION_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.source_v8_run===326076677643233&&q.source_quality_run===523821585112837&&q.parent_manifest_sha256==='d065cb086e17158385372bb052facc9693e118b898e93eafdb60cc648c20fce1'&&q.peers===27&&q.prior_blocks===47&&q.new_blocks===9&&q.post_training_blocks===56&&q.post_training_peers===27&&q.parent_parity===true&&q.reload_exact===true&&Number.isInteger(q.new_decoded_elements)&&q.new_decoded_elements>0&&q.new_payload_bytes>0&&(q.source_range_bytes===null||q.source_range_bytes>=q.new_payload_bytes)&&t?.steps===256&&t.presentations===1280&&t.generated_presentations===768&&t.teacher==='V7_registered_only'&&Number.isFinite(t.mean_kl)&&t.examples_per_second>0&&t.registered_presentations?.synthetic_reference===256&&t.registered_presentations?.verified_real_reference===256&&['v7','v8','v9'].every(v=>q.transfer_diagnostics?.[v]?.tested===24)&&q.excluded_previous_v7_train===256&&q.unbatched_generation_parity_checks===6&&z?.tested===176&&z.v7_correct===12&&z.v8_correct===9&&Number.isInteger(z.v9_correct)&&z.v9_correct>=0&&z.v9_correct<=176&&q.task_provenance?.task_sha256==='99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec'&&q.additional_validation_after?.rows===57&&Number.isFinite(q.additional_validation_after.ce)&&q.retained_datasets===29&&q.external_datasets_admitted===0&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_retention_v9'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.manifest_sha256===q.checkpoint_manifest_sha256&&/^[a-f0-9]{64}$/.test(ck.manifest_sha256??'')&&ck.public_distribution===false&&q.full_fusion===false&&q.quality_acceptance===false&&q.general_phase_locked===true&&q.promotion_allowed===false&&q.production_ready===false&&/^[a-f0-9]{64}$/.test(q.report_sha256??'')&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  if(kind==='v8progressive'&&out.report){
   const q=out.report,t=q.training,ck=q.checkpoint,z=q.quality?.overall;
   out.v8_progressive_verified=q.status==='A10G_V8_PROGRESSIVE_COMPLETED'&&q.gpu==='NVIDIA A10G'&&q.source_v7_run===906575135843923&&q.source_quality_run===523821585112837&&q.parent_manifest_sha256==='d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd'&&q.peers===27&&q.prior_blocks===29&&q.new_blocks===18&&q.post_training_blocks===47&&q.post_training_peers===27&&q.parent_parity===true&&q.reload_exact===true&&Number.isInteger(q.new_decoded_elements)&&q.new_decoded_elements>0&&q.new_payload_bytes>0&&q.source_range_bytes>=q.new_payload_bytes&&t?.steps===256&&t.presentations===1024&&t.generated_presentations===512&&t.generated_families?.scanner===128&&t.registered_presentations?.synthetic_reference===256&&t.registered_presentations?.verified_real_reference===256&&t.distinct_examples>=514&&t.distinct_examples<=1024&&q.excluded_previous_v7_train===256&&q.unbatched_generation_parity_checks===6&&z?.tested===176&&z.v3_correct===9&&z.v7_correct===12&&Number.isInteger(z.v8_correct)&&z.v8_correct>=0&&z.v8_correct<=176&&z.v8_correct-z.v7_correct===z.wins_vs_v7-z.regressions_vs_v7&&q.task_provenance?.task_sha256==='99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec'&&q.additional_validation_after?.rows===57&&Number.isFinite(q.additional_validation_after.ce)&&q.retained_datasets===29&&q.external_datasets_admitted===0&&ck?.status==='PRIVATE_CHECKPOINT_READBACK_VERIFIED'&&ck.path==='/Volumes/workspace/default/vincent_checkpoints/native_sampled_progressive_v8'&&ck.bytes>0&&ck.bytes<=1073741824&&ck.manifest_sha256===q.checkpoint_manifest_sha256&&/^[a-f0-9]{64}$/.test(ck.manifest_sha256??'')&&ck.public_distribution===false&&q.full_fusion===false&&q.quality_acceptance===false&&q.general_phase_locked===true&&q.promotion_allowed===false&&q.production_ready===false&&/^[a-f0-9]{64}$/.test(q.report_sha256??'')&&q.effective_runner_sha256===await digestHex('SHA-256',A10_RUNNER);
  }
  return out;
 }
 return Object.freeze({register,submit,status});
}

