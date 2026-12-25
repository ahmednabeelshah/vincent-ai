// Permanent fail-closed run registration and monitoring authorization helper
// for vincent-general-mcp. Enables authorized external Vincent-CPU-* runs
// (such as Batch 3 run 421849029666980 / job 944927129470496) to be monitored
// and durably registered without manual Cloudflare allowlist edits.

export const PINNED_RUNNER_SP = '25bdd244-46f5-4d44-a661-d040d7624235';
export const PINNED_REPO_URL = 'https://github.com/ahmednabeelshah/vincent-ai';
export const EXTERNAL_CPU_RUN_NAME_RE = /^Vincent-CPU-[0-9a-f]{16}-[0-9a-f]{16}$/;
export const CPU_NOTEBOOK_RE = /^notebooks\/research\/cpu_[A-Za-z0-9_-]+(?:\.py)?$/;
export const FULL_GIT_SHA_RE = /^[0-9a-f]{40}$/;
export const GPU_NODE_TOKEN_RE = /(?:^|[^a-z0-9])(gpu|g4dn|g5|g6|p3|p4|p5|a10|a100|h100|l4|t4|v100|rtx|nc\d+|nd\d+|nv\d+)(?:[^a-z0-9]|$)/i;
export const REGISTER_RUN_TOOL = 'vincent_general_register_run';

const validId = n => Number.isSafeInteger(n) && n > 0;

export const registerRunDefinition = Object.freeze({
  name: REGISTER_RUN_TOOL,
  description: 'Verify immutable commit, actual CPU-only config, and idempotently register an authorized Vincent CPU research run in durable storage. Never creates or submits jobs.',
  inputSchema: {
    type: 'object',
    properties: { run_id: { type: 'integer', minimum: 1 } },
    required: ['run_id'],
    additionalProperties: false,
  },
  annotations: { readOnlyHint: false, idempotentHint: true },
});

/**
 * Parse env.VINCENT_AUTHORIZED_CPU_COMMITS (JSON array of 40-char hex SHAs).
 */
export function parseAuthorizedCommits(env) {
  const raw = env?.VINCENT_AUTHORIZED_CPU_COMMITS;
  if (!raw || typeof raw !== 'string' || raw.length > 32768) return new Set();
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return new Set();
    return new Set(parsed.filter(c => typeof c === 'string' && FULL_GIT_SHA_RE.test(c)));
  } catch {
    return new Set();
  }
}

function isTaskCpuOnly(task, environmentsByKey) {
  if (!task || typeof task !== 'object') return { ok: false, reason: 'INVALID_TASK' };
  const accel = task.compute?.hardware_accelerator;
  if (accel !== undefined && accel !== null && String(accel).toUpperCase() !== 'CPU') {
    return { ok: false, reason: 'GPU_NOT_ALLOWED' };
  }
  if (task.existing_cluster_id) {
    return { ok: false, reason: 'UNVERIFIED_EXISTING_CLUSTER' };
  }
  const nodeType = task.new_cluster?.node_type_id;
  if (typeof nodeType === 'string' && GPU_NODE_TOKEN_RE.test(nodeType)) {
    return { ok: false, reason: 'GPU_NOT_ALLOWED' };
  }
  const driverType = task.new_cluster?.driver_node_type_id;
  if (typeof driverType === 'string' && GPU_NODE_TOKEN_RE.test(driverType)) {
    return { ok: false, reason: 'GPU_NOT_ALLOWED' };
  }
  if (task.environment_key !== undefined) {
    const envSpec = environmentsByKey.get(task.environment_key);
    if (!envSpec) return { ok: false, reason: 'UNKNOWN_ENVIRONMENT_KEY' };
    const envAccel = envSpec?.spec?.accelerator ?? envSpec?.spec?.hardware_accelerator ?? envSpec?.spec?.gpu;
    if (envAccel !== undefined && envAccel !== null && String(envAccel).toUpperCase() !== 'CPU') {
      return { ok: false, reason: 'GPU_NOT_ALLOWED' };
    }
    const envClient = envSpec?.spec?.client;
    if (typeof envClient === 'string' && GPU_NODE_TOKEN_RE.test(envClient)) {
      return { ok: false, reason: 'GPU_NOT_ALLOWED' };
    }
  }
  const nbPath = task.notebook_task?.notebook_path;
  if (typeof nbPath !== 'string' || !CPU_NOTEBOOK_RE.test(nbPath)) {
    return { ok: false, reason: 'UNAPPROVED_NOTEBOOK_PATH' };
  }
  if (task.notebook_task?.source !== 'GIT') {
    return { ok: false, reason: 'NON_GIT_NOTEBOOK_SOURCE' };
  }
  return { ok: true, reason: null, notebook_path: nbPath };
}

/**
 * Strictly validates that a Databricks run (+ parent job settings) belongs to
 * an authorized immutable Vincent CPU research commit with CPU-only compute.
 */
export function isAuthorizedExternalCPURun(run, jobSettings = null, opts = {}) {
  const runnerSp = opts.runnerSp || PINNED_RUNNER_SP;
  const repoUrl = opts.repoUrl || PINNED_REPO_URL;
  const authorizedCommits = opts.authorizedCommits instanceof Set
    ? opts.authorizedCommits
    : new Set(Array.isArray(opts.authorizedCommits) ? opts.authorizedCommits : []);
  const requireCommitAllowlist = opts.requireCommitAllowlist !== false;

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
  const gitCommit = run.git_source?.git_commit ?? jobSettings?.git_source?.git_commit ?? null;
  if (typeof gitCommit !== 'string' || !FULL_GIT_SHA_RE.test(gitCommit)) {
    return { ok: false, reason: 'UNVERIFIED_GIT_COMMIT' };
  }
  if (requireCommitAllowlist && !authorizedCommits.has(gitCommit)) {
    return { ok: false, reason: 'COMMIT_NOT_AUTHORIZED' };
  }

  const environmentsByKey = new Map();
  const envs = Array.isArray(jobSettings?.environments) ? jobSettings.environments : [];
  for (const e of envs) {
    if (e && typeof e.environment_key === 'string') environmentsByKey.set(e.environment_key, e);
  }
  const tasks = Array.isArray(run.tasks) && run.tasks.length > 0
    ? run.tasks
    : (Array.isArray(jobSettings?.tasks) ? jobSettings.tasks : []);
  if (tasks.length === 0) {
    return { ok: false, reason: 'MISSING_TASKS' };
  }

  const notebookPaths = [];
  for (const task of tasks) {
    const check = isTaskCpuOnly(task, environmentsByKey);
    if (!check.ok) return { ok: false, reason: check.reason };
    notebookPaths.push(check.notebook_path);
  }

  return {
    ok: true,
    reason: null,
    metadata: {
      run_id: run.run_id,
      job_id: validId(run.job_id) ? run.job_id : null,
      run_name: runName,
      git_commit: gitCommit,
      git_url: gitUrl,
      runner_sp: runAsSp,
      notebook_paths: notebookPaths,
      cpu_only_verified: true,
      registration: 'verified-external-cpu',
    },
  };
}

/**
 * Authorizes read-only monitoring for:
 *  1. Static env allowlist (registeredEnvIds)
 *  2. Worker Durable Object research journal (journalIds)
 *  3. Verified external Vincent-CPU-* runs with immutable commit verification
 */
export async function authorizeRunForMonitoring(runId, {
  registeredEnvIds = [],
  journalIds = [],
  getRun,
  getJob = null,
  authorizedCommits = null,
  verifyCommit = null,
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
      throw new Error('Monitoring not authorized');
    }
  }

  const check = isAuthorizedExternalCPURun(run, jobSettings, {
    runnerSp,
    repoUrl,
    authorizedCommits: authorizedCommits ?? new Set(),
    requireCommitAllowlist: typeof verifyCommit !== 'function',
  });
  if (!check.ok) throw new Error('Monitoring not authorized');

  if (typeof verifyCommit === 'function') {
    const allowed = await verifyCommit(check.metadata.git_commit, check.metadata.notebook_paths);
    const ok = allowed === true || (allowed && typeof allowed === 'object' && allowed.ok === true);
    if (!ok) throw new Error('Monitoring not authorized');
  }

  return { authorized: true, source: 'verified-external-cpu', run, metadata: check.metadata };
}

/**
 * Scope-gated idempotent registration handler for vincent_general_register_run.
 * Fails closed unless immutable commit is verified AND durable persist() succeeds.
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
  authorizedCommits = null,
  verifyCommit = null,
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
  if (typeof persist !== 'function') {
    return { isError: true, content: [{ type: 'text', text: 'PERSISTENCE_REQUIRED' }] };
  }
  let authz;
  try {
    authz = await authorizeRunForMonitoring(runId, {
      registeredEnvIds,
      journalIds,
      getRun,
      getJob,
      authorizedCommits,
      verifyCommit,
    });
  } catch {
    return { isError: true, content: [{ type: 'text', text: 'Monitoring not authorized' }] };
  }
  let persistResult;
  try {
    persistResult = await persist(runId, authz.metadata);
  } catch {
    return { isError: true, content: [{ type: 'text', text: 'PERSISTENCE_FAILED' }] };
  }
  const persisted = persistResult === true
    || (persistResult && typeof persistResult === 'object' && persistResult.ok === true);
  if (!persisted) {
    return { isError: true, content: [{ type: 'text', text: 'PERSISTENCE_FAILED' }] };
  }
  return {
    content: [{
      type: 'text',
      text: JSON.stringify({
        status: 'REGISTERED',
        run_id: runId,
        job_id: authz.metadata.job_id,
        git_commit: authz.metadata.git_commit,
        cpu_only_verified: true,
        registration: authz.source,
        persisted: true,
      }),
    }],
  };
}
