import {settingsDigest} from './saved-job-launcher.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {digestHex} from './file-admission.mjs';

export async function verifyPreflight(env, api = makeGeneralDatabricksTransport(env)) {
 const pin = JSON.parse(env.VINCENT_GENERAL_SAVED_JOB_REGISTRY ?? 'null');
 if (!pin || pin.job_id !== 721781345840708 ||
     !['true','false'].includes(env.VINCENT_GENERAL_EXECUTION_ENABLED)) {
  return {status:'HOLD_CONFIGURATION'};
 }
 const job = await api.getSavedJob(pin.job_id);
 const settings = job.settings;
 const task = settings?.tasks?.[0];
 if (job.job_id !== pin.job_id || job.run_as_user_name !== pin.runner ||
     settings?.git_source?.git_commit !== pin.commit ||
     settings?.git_source?.git_url !== 'https://github.com/ahmednabeelshah/vincent-ai' ||
     settings?.tasks?.length !== 1 || task?.notebook_task?.notebook_path !== pin.path ||
     task?.compute?.hardware_accelerator !== 'GPU_1xRTX6000' ||
     settings?.timeout_seconds !== 600 || task?.timeout_seconds !== 600 ||
     settings.schedule || settings.trigger || settings.continuous ||
     await digestHex('SHA-256', JSON.stringify(settings)) !== pin.receipt_digest) {
  return {status:'HOLD_JOB_SETTINGS',job_id:pin.job_id};
 }
 const canonical = await settingsDigest(settings);
 if (pin.canonical_digest && canonical !== pin.canonical_digest) return {status:'HOLD_CANONICAL_DIGEST'};
 const evidence = await inspectReadiness(env, api);
 return {status:pin.canonical_digest?'REGISTRATION_VERIFIED':'CANONICAL_PIN_PENDING',
  job_id:pin.job_id,canonical_digest:canonical,execution_enabled:env.VINCENT_GENERAL_EXECUTION_ENABLED==='true',
  capacity:{required_bytes:151552,artifact_bytes:0,receipt_run_id:evidence.run_id??null,
   bounded_write_read_verified:evidence.runner_verified===true&&evidence.volume_read_write_verified===true&&evidence.bytes_written>=151552,
   remote_quota_verified:false}};
}
