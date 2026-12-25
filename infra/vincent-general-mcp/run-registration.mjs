// Permanent fail-closed run registration and monitoring authorization helper
// for vincent-general-mcp. Requires immutable run-level commit identity,
// authoritative CPU-only execution metadata, and confirmed durable DO persistence.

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
  description: 'Verify immutable run-level commit, authoritative CPU-only execution metadata, and atomically register an authorized Vincent CPU research run in VincentGpuJournal. Never creates or submits jobs.',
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

/**
 * Creates a GitHub-backed commit verifier that checks commit presence,
 * exact Vincent-Review trailer, and passing review workflow CI without manual allowlist edits.
 */
export function makeGitHubReviewedCommitVerifier({ token, fetcher = globalThis.fetch, repo = 'ahmednabeelshah/vincent-ai' } = {}) {
  const headers = {
    Accept: 'application/vnd.github+json',
    'User-Agent': 'vincent-general-mcp/1',
    ...(typeof token === 'string' && token ? { Authorization: 'Bearer ' + token } : {}),
  };
  return async function verifyCommit(commit, notebookPaths = []) {
    if (!FULL_GIT_SHA_RE.test(commit || '')) return { ok: false, reason: 'INVALID_COMMIT_SHA' };
    try {
      const cRes = await fetcher(`https://api.github.com/repos/${repo}/commits/${commit}`, { headers, redirect: 'error', signal: AbortSignal.timeout(8000) });
      if (!cRes.ok) return { ok: false, reason: 'COMMIT_LOOKUP_FAILED' };
      const cData = await cRes.json();
      const msg = typeof cData?.commit?.message === 'string' ? cData.commit.message : '';
      const hasReviewTrailer = /^Vincent-Review:\s+notebooks\/research\/cpu_[A-Za-z0-9_./-]+\s+[0-9a-f]{64}$/m.test(msg);
      if (!hasReviewTrailer) return { ok: false, reason: 'MISSING_REVIEW_TRAILER' };
      const rRes = await fetcher(`https://api.github.com/repos/${repo}/commits/${commit}/check-runs`, { headers, redirect: 'error', signal: AbortSignal.timeout(8000) });
      if (!rRes.ok) return { ok: false, reason: 'CHECK_RUNS_LOOKUP_FAILED' };
      const rData = await rRes.json();
      const runs = Array.isArray(rData?.check_runs) ? rData.check_runs : [];
      const green = runs.some(r => r?.conclusion === 'success' && /review/i.test(String(r?.name || '')));
      if (!green) return { ok: false, reason: 'REVIEW_CI_NOT_GREEN' };
      return { ok: true, reason: null, notebook_paths: notebookPaths };
    } catch {
      return { ok: false, reason: 'COMMIT_VERIFICATION_ERROR' };
    }
  };
}

function resolveImmutableCommit(run, jobSettings) {
  const runSnapshotCommit = run?.git_snapshot?.used_commit ?? null;
  const runSourceCommit = run?.git_source?.git_commit ?? null;
  const jobSourceCommit = jobSettings?.git_source?.git_commit ?? null;

  // Prefer immutable run-level commit identity; fail closed on any disagreement.
  const candidates = [runSnapshotCommit, runSourceCommit, jobSourceCommit].filter(x => x !== null && x !== undefined);
  if (candidates.length === 0) return { ok: false, reason: 'UNVERIFIED_GIT_COMMIT' };
  for (const c of candidates) {
    if (typeof c !== 'string' || !FULL_GIT_SHA_RE.test(c)) {
      return { ok: false, reason: 'UNVERIFIED_GIT_COMMIT' };
    }
  }
  const runLevel = runSnapshotCommit ?? runSourceCommit;
  if (runLevel === null) {
    // Only job-level commit was present; require exact run-level identity unless explicitly allowed.
    return { ok: false, reason: 'MISSING_RUN_LEVEL_COMMIT' };
  }
  if (runSnapshotCommit && runSourceCommit && runSnapshotCommit !== runSourceCommit) {
    return { ok: false, reason: 'COMMIT_IDENTITY_MISMATCH' };
  }
  if (jobSourceCommit && runLevel !== jobSourceCommit) {
    return { ok: false, reason: 'MUTABLE_JOB_COMMIT_DRIFT' };
  }
  return { ok: true, commit: runLevel, source: runSnapshotCommit ? 'run.git_snapshot.used_commit' : 'run.git_source.git_commit' };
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
  if (task.cluster_instance && task.cluster_instance.cluster_id) {
    const node = task.cluster_instance.node_type_id ?? task.new_cluster?.node_type_id;
    if (typeof node === 'string' && GPU_NODE_TOKEN_RE.test(node)) {
      return { ok: false, reason: 'GPU_NOT_ALLOWED' };
    }
  }
  const nodeType = task.new_cluster?.node_type_id;
  if (typeof nodeType === 'string' && GPU_NODE_TOKEN_RE.test(nodeType)) {
    return { ok: false, reason: 'GPU_NOT_ALLOWED' };
  }
  const driverType = task.new_cluster?.driver_node_type_id;
  if (typeof driverType === 'string' && GPU_NODE_TOKEN_RE.test(driverType)) {
    return { ok: false, reason: 'GPU_NOT_ALLOWED' };
  }
  // Authoritative serverless CPU environment check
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
  } else if (!task.compute && !task.new_cluster) {
    // Ambiguous compute configuration with neither environment_key nor explicit CPU spec fails closed.
    return { ok: false, reason: 'AMBIGUOUS_COMPUTE_CONFIGURATION' };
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
 * Strictly validates that a Databricks run (+ optional job settings) belongs to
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
  // Prefer run-level identity; fail closed if run-level is present and mismatches pinned SP.
  const runLevelSp = run.run_as?.service_principal_name ?? run.creator_user_name ?? null;
  const jobLevelSp = jobSettings?.run_as?.service_principal_name ?? null;
  if (runLevelSp !== runnerSp) {
    return { ok: false, reason: 'UNTRUSTED_RUNNER_SP' };
  }
  if (jobLevelSp && jobLevelSp !== runnerSp) {
    return { ok: false, reason: 'RUNNER_SP_MISMATCH' };
  }
  const gitUrl = run.git_source?.git_url ?? jobSettings?.git_source?.git_url ?? null;
  if (gitUrl !== repoUrl) {
    return { ok: false, reason: 'UNTRUSTED_GIT_SOURCE' };
  }
  const commitCheck = resolveImmutableCommit(run, jobSettings);
  if (!commitCheck.ok) {
    return { ok: false, reason: commitCheck.reason };
  }
  if (requireCommitAllowlist && !authorizedCommits.has(commitCheck.commit)) {
    return { ok: false, reason: 'COMMIT_NOT_AUTHORIZED' };
  }

  const environmentsByKey = new Map();
  const envs = Array.isArray(jobSettings?.environments) ? jobSettings.environments : [];
  for (const e of envs) {
    if (e && typeof e.environment_key === 'string') environmentsByKey.set(e.environment_key, e);
  }
  const tasks = Array.isArray(run.tasks) && run.tasks.length > 0 ? run.tasks : [];
  if (tasks.length === 0) {
    return { ok: false, reason: 'MISSING_RUN_TASKS' };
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
      git_commit: commitCheck.commit,
      commit_source: commitCheck.source,
      git_url: gitUrl,
      runner_sp: runLevelSp,
      notebook_paths: notebookPaths,
      cpu_only_verified: true,
      registration: 'verified-external-cpu',
    },
  };
}

/**
 * Atomic, idempotent external-run store adapter for Cloudflare SQLite Durable Objects
 * (VincentGpuJournal ctx.storage). Performs write + readback verification inside a transaction.
 */
export function makeDurableExternalRunStore(storage, { keyPrefix = 'external-run-v1:', indexKey = 'external-run-index-v1' } = {}) {
  return {
    async listIds() {
      const idx = await storage.get(indexKey);
      return Array.isArray(idx) ? idx.filter(validId) : [];
    },
    async getRun(runId) {
      if (!validId(runId)) return null;
      return (await storage.get(keyPrefix + String(runId))) ?? null;
    },
    async registerExternalRun(runId, metadata) {
      if (!validId(runId) || !metadata || typeof metadata !== 'object' || metadata.cpu_only_verified !== true || !FULL_GIT_SHA_RE.test(metadata.git_commit || '')) {
        return { ok: false, reason: 'INVALID_EXTERNAL_RUN_RECORD' };
      }
      return storage.transaction(async tx => {
        const key = keyPrefix + String(runId);
        const existing = await tx.get(key);
        if (existing && existing.run_id === runId) {
          return { ok: true, status: 'ALREADY_REGISTERED', run_id: runId, duplicate_prevented: true, record: existing };
        }
        const record = { ...metadata, run_id: runId, registered_at: Date.now() };
        const rawIdx = await tx.get(indexKey);
        const idx = Array.isArray(rawIdx) ? rawIdx.filter(validId) : [];
        if (!idx.includes(runId)) idx.push(runId);
        await tx.put(key, record);
        await tx.put(indexKey, idx);
        const readback = await tx.get(key);
        if (!readback || readback.run_id !== runId || readback.git_commit !== metadata.git_commit) {
          return { ok: false, reason: 'READBACK_VERIFICATION_FAILED' };
        }
        return { ok: true, status: 'REGISTERED', run_id: runId, duplicate_prevented: false, record: readback };
      });
    },
  };
}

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
  const already = persistResult && typeof persistResult === 'object' && persistResult.status === 'ALREADY_REGISTERED';
  return {
    content: [{
      type: 'text',
      text: JSON.stringify({
        status: already ? 'ALREADY_REGISTERED' : 'REGISTERED',
        run_id: runId,
        job_id: authz.metadata.job_id,
        git_commit: authz.metadata.git_commit,
        commit_source: authz.metadata.commit_source,
        cpu_only_verified: true,
        duplicate_prevented: already,
        registration: authz.source,
        persisted: true,
      }),
    }],
  };
}
