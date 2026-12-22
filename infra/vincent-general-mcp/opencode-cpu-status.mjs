// Read back an exact registered run and return a bounded application receipt.
// Neither provider success nor a notebook self-report authorizes continuation.
import {A10_REPO} from './general-native-a10-contract.mjs';
import {digestHex} from './file-admission.mjs';
import {parseOpenCPUPlan} from './opencode-cpu-admission.mjs';
import {evidencePlanIdentity,readOpenCPUEvidenceJSON} from './opencode-cpu-evidence.mjs';

const hex=x=>typeof x==='string'&&/^[a-f0-9]{64}$/.test(x);
const id=x=>Number.isSafeInteger(x)&&x>0;
const nowSeconds=()=>Math.floor(Date.now()/1000);
const active=new Set(['QUEUED','PENDING','RUNNING','TERMINATING','BLOCKED','WAITING_FOR_RETRY']);
const terminal=new Set(['TERMINATED','SKIPPED','INTERNAL_ERROR']);

export function createOpenCPUStatus({apiFactory,journalFactory,clock=nowSeconds}){
 return async (env,args,authorized)=>{
  if(authorized!==true||!args||Object.keys(args).sort().join(',')!=='request_id,run_id'||!id(args.run_id))return {status:'DENIED'};
  const p=parseOpenCPUPlan(env,clock(),{allowExpired:true});
  if(!p||args.request_id!==p.request.request_id)return {status:'DENIED'};
  const run_id=args.run_id;
  const hold=status=>({status,run_id});
  try{
   const archive=await journalFactory(env).lookupRun({run_id});
   const approval=(await digestHex('SHA-256','vincent-research-cpu-v1:'+p.source_sha256)).slice(0,32);
   if(archive?.approval_id!==approval||archive.run_id!==run_id||
     !['TRACKING','TERMINAL','CANCELLATION_UNCERTAIN'].includes(archive.status))return {status:'DENIED'};
   const api=apiFactory(env),run=await api.getRun(run_id),t=run.tasks?.[0];
   const req=p.request.parameters;
   if(run.run_id!==run_id||run.run_as_user_name!==p.runner||run.git_source?.git_url!==A10_REPO||
      (run.git_source.git_snapshot?.used_commit??run.git_source.git_commit)!==req.commit||
      run.tasks?.length!==1||run.next_page_token||run.has_more||t.task_key!=='vincent'||
      t.notebook_task?.notebook_path!==req.path.slice(0,-3)||t.compute?.hardware_accelerator||!id(t.run_id))
    return hold('HOLD_RUN_IDENTITY');
   const state=run.state?.life_cycle_state;
   if(active.has(state))return {...hold('RUNNING'),state};
   if(!terminal.has(state))return hold('HOLD_PROVIDER_STATE');
   if(state!=='TERMINATED'||run.state.result_state!=='SUCCESS'||t.state?.result_state!=='SUCCESS')
    return {...hold('TERMINAL_UNSUCCESSFUL'),state};
   if(archive.status!=='TERMINAL')return hold('HOLD_RECONCILIATION');
   const output=await api.getOutput(t.run_id);
   const raw=output.notebook_output?.result;
   if(output.metadata?.run_id!==t.run_id||output.notebook_output?.truncated!==false||
     typeof raw!=='string'||raw.length>8192)return hold('HOLD_NOTEBOOK_OUTPUT');
   const report=JSON.parse(raw);
   if(report.schema!=='vincent-opencode-cpu-session-v1'||report.validation!=='PASS'||
     report.parent_manifest!==p.parent_manifest_sha256||
     report.output_checkpoint!==p.output_checkpoint||!hex(report.output_manifest)||!hex(report.protocol)||
     !Number.isSafeInteger(report.start_step)||report.start_step<0||!id(report.end_step)||report.end_step<=report.start_step)
    return hold('HOLD_APPLICATION_RESULT');
   const identity=await evidencePlanIdentity(p);
   const challenge=crypto.randomUUID(),begin=clock();
   const response=await env.VINCENT_OPENCODE_CPU_EVIDENCE.fetch(new Request(
    'https://vincent-cpu-evidence.internal/v1/verify-checkpoint',{
     method:'POST',redirect:'error',signal:AbortSignal.timeout(10000),
     headers:{'Content-Type':'application/json'},
     body:JSON.stringify({identity,challenge,run_id,task_run_id:t.run_id,commit:req.commit,
      checkpoint:p.output_checkpoint,manifest:report.output_manifest,parent_manifest:report.parent_manifest,
      protocol:report.protocol,start_step:report.start_step,end_step:report.end_step}),
    }));
   const proof=await readOpenCPUEvidenceJSON(response),now=clock();
   if(proof.schema!=='vincent-opencode-cpu-checkpoint-v1'||proof.identity!==identity||proof.challenge!==challenge||
     proof.run_id!==run_id||proof.manifest!==report.output_manifest||proof.immutable!==true||
     proof.bytes_verified!==true||proof.retention_verified!==true||proof.optimizer_verified!==true||
     !Number.isSafeInteger(proof.observed_at)||proof.observed_at<begin||proof.observed_at>now||now-proof.observed_at>30)
    return hold('HOLD_CHECKPOINT_VERIFICATION');
   return {status:'REVIEW_EXACT_CONTINUATION',run_id,terminal:'SUCCESS',validation:'PASS',
    output_manifest:report.output_manifest,output_namespace:p.output_checkpoint,protocol:report.protocol,
    end_step:report.end_step};
  }catch{return hold('HOLD_STATUS_SOURCE');}
 };
}
