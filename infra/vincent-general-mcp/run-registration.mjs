// Permanent fail-closed run registration and monitoring authorization helper
// for vincent-general-mcp. Enables authorized external Vincent-CPU-* runs
// (such as Batch 3 run 421849029666980 / job 944927129470496) to be monitored
// and registered without manual static env-var edits or weakening security.

export const PINNED_RUNNER_SP = '25bdd244-46f5-4d44-a661-d040d7624235';
export const PINNED_REPO_URL = 'https://github.com/ahmednabeelshah/vincent-ai';
export const EXTERNAL_CPU_RUN_NAME_RE = /^Vincent-CPU-[0-9a-f]{16}-[0-9a-f]{16}$/;
export const CPU_NOTEBOOK_RE = /^notebooks\/research\/cpu_[A-Za-z0-9_-]+(?:\.py)?$/;
export const REGISTER_RUN_TOOL = 'vincent_general_register_run';

const validId = n => Number.isSafeInteger(n) && n > 0;

export const registerRunDefinition = Object.freeze({
  name: REGISTER_RUN_TOOL,
  description: 'Verify and idempotently register an authorized Vincent CPU research run for monitoring. Never creates or submits jobs.',
  inputSchema: {
    type: 'object',
    properties: { run_id: { type: 'integer', minimum: 1 } },
    required: ['run_id'],
    additionalProperties: false,
  },
  annotations: { readOnlyHint: false, idempotentHint: true },
});

/**
 * Strictly validates that a Databricks run (+ optional parent job settings)
 * belongs to the authorized Vincent CPU research pipeline.
 */
export function isAuthorizedExternalCPURun(run, jobSettings = null, opts = {}) {
  const runnerSp = opts.runnerSp || PINNED_RUNNER_SP;
  const repoUrl = opts.repoUrl || PINNED_REPO_URL;
  if (!run || typeof run !== 'object' || !validId(run.run_id)) {
    return { ok: false, reason: 'INVALID_RUN_ID' };
  }
  const runName = typeof run.run_name === 'string' ? run.run_name : jobSettings?.name;
  if (typeof runName !== 'string' || !EXTERNAL_CPU_RUN_NAME_RE.test(runName)) {
    return { ok: false, reason: 'UNRECOGNIZED_RUN_NAME' };
  }
  const runAsSp = run.run_as?.service_principal_name ?? jobSettings?.run_as?.service_principal_name ?? null;
  if (runAsSp !== runnerSp) {
    return { ok: false, reason: 'UNTRUSTED_RUNNER_SP' };
  }
  const gitUrl = run.git_source?.git_url ?? jobSettings?.git_source?.git_url ?? null;
  if (gitUrl !== repoUrl) {
    return { ok: false, reason: 'UNTRUSTED_GIT_SOURCE' };
  }
  const tasks = Array.isArray(run.tasks) && run.tasks.length > 0
    ? run.tasks
    : (Array.isArray(jobSettings?.tasks) ? jobSettings.tasks : []);
  if (tasks.length === 0) {
    return { ok: false, reason: 'MISSING_TASKS' };
  }
  for (const task of tasks) {
    if (task?.compute?.hardware_accelerator || task?.new_cluster?.node_type_id?.includes?.('gpu')) {
      return { ok: false, reason: 'GPU_NOT_ALLOWED' };
    }
    const nbPath = task?.notebook_task?.notebook_path;
    if (typeof nbPath !== 'string' || !CPU_NOTEBOOK_RE.test(nbPath)) {
      return { ok: false, reason: 'UNAPPROVED_NOTEBOOK_PATH' };
    }
    if (task?.notebook_task?.source !== 'GIT') {
      return { ok: false, reason: 'NON_GIT_NOTEBOOK_SOURCE' };
    }
  }
  return {
    ok: true,
    reason: null,
    metadata: {
      run_id: run.run_id,
      job_id: validId(run.job_id) ? run.job_id : null,
      run_name: runName,
      git_commit: run.git_source?.git_commit ?? jobSettings?.git_source?.git_commit ?? null,
      runner_sp: runAsSp,
      registration: 'verified-external-cpu',
    },
  };
}

/**
 * Authorizes read-only monitoring for:
 *  1. Static env allowlist (registeredEnvIds)
 *  2. Worker Durable Object research journal (journalIds)
 *  3. Verified external Vincent-CPU-* runs read back from Databricks
 */
export async function authorizeRunForMonitoring(runId, {
  registeredEnvIds = [],
  journalIds = [],
  getRun,
  getJob = null,
  runnerSp = PINNED_RUNNER_SP,
  repoUrl = PINNED_REPO_URL,
} = {}) {
  if (!validId(runId)) throw new Error('Monitoring not authorized');
  if (registeredEnvIds.includes(runId)) {
    return { authorized: true, source: 'registered-env', run: null, metadata: { run_id: runId } };
  }
  if (journalIds.includes(runId)) {
    return { authorized: true, source: 'research-journal', run: null, metadata: { run_id: runId } };
  }
  if (typeof getRun !== 'function') throw new Error('Monitoring not authorized');
  let run;
  try {
    run = await getRun(runId);
  } catch {
    throw new Error('Monitoring not authorized');
  }
  if (!run || run.run_id !== runId) throw new Error('Monitoring not authorized');
  let jobSettings = null;
  if (typeof getJob === 'function' && validId(run.job_id)) {
    try {
      const job = await getJob(run.job_id);
      jobSettings = job?.settings ?? null;
    } catch {
      jobSettings = null;
    }
  }
  const check = isAuthorizedExternalCPURun(run, jobSettings, { runnerSp, repoUrl });
  if (!check.ok) throw new Error('Monitoring not authorized');
  return { authorized: true, source: 'verified-external-cpu', run, metadata: check.metadata };
}

/**
 * Scope-gated idempotent registration handler for vincent_general_register_run.
 * Verifies vincent:execute scope and live Databricks identity before storing.
 */
export async function registerAuthorizedRun({
  args,
  authHeader,
  authenticate,
  cfg,
  execScope = 'vincent:execute',
  registeredEnvIds = [],
  journalIds = [],
  getRun,
  getJob = null,
  persist,
} = {}) {
  if (!args || typeof args !== 'object' || Array.isArray(args) || Object.keys(args).join(',') !== 'run_id' || !validId(args.run_id)) {
    return { isError: true, content: [{ type: 'text', text: 'Invalid arguments' }] };
  }
  if (typeof authenticate !== 'function' || !(await authenticate(authHeader, cfg, execScope))) {
    return { isError: true, content: [{ type: 'text', text: 'Registration not authorized' }] };
  }
  const runId = args.run_id;
  if (registeredEnvIds.includes(runId) || journalIds.includes(runId)) {
    return {
      content: [{
        type: 'text',
        text: JSON.stringify({ status: 'ALREADY_REGISTERED', run_id: runId, duplicate_prevented: true }),
      }],
    };
  }
  let authz;
  try {
    authz = await authorizeRunForMonitoring(runId, { registeredEnvIds, journalIds, getRun, getJob });
  } catch {
    return { isError: true, content: [{ type: 'text', text: 'Monitoring not authorized' }] };
  }
  if (typeof persist === 'function') {
    await persist(runId, authz.metadata);
  }
  return {
    content: [{
      type: 'text',
      text: JSON.stringify({ status: 'REGISTERED', run_id: runId, registration: authz.source, job_id: authz.metadata.job_id }),
    }],
  };
}
