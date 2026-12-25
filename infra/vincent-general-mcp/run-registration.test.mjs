import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PINNED_REPO_URL,
  PINNED_RUNNER_SP,
  authorizeRunForMonitoring,
  isAuthorizedExternalCPURun,
  makeDurableExternalRunStore,
  makeGitHubReviewedCommitVerifier,
  parseAuthorizedCommits,
  registerAuthorizedRun,
} from './run-registration.mjs';

const BATCH3_COMMIT = '525ce9a7c35aecff22395fc5ea21b6ee1f9ce230';
const AUTH_COMMITS = new Set([BATCH3_COMMIT]);
const cpuEnv = [{ environment_key: 'default', spec: { environment_version: '6' } }];

const batch3Run = {
  run_id: 421849029666980,
  job_id: 944927129470496,
  run_name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  creator_user_name: PINNED_RUNNER_SP,
  git_snapshot: { used_commit: BATCH3_COMMIT },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  state: { life_cycle_state: 'RUNNING' },
  tasks: [
    {
      task_key: 'vincent',
      run_id: 843526776960209,
      environment_key: 'default',
      notebook_task: { notebook_path: 'notebooks/research/cpu_research_controller_v1', source: 'GIT' },
    },
  ],
};

const batch3JobSettings = {
  name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  git_source: { git_url: PINNED_REPO_URL, git_commit: BATCH3_COMMIT },
  environments: cpuEnv,
};

function makeMockStorage() {
  const map = new Map();
  return {
    async get(k) { return map.has(k) ? structuredClone(map.get(k)) : undefined; },
    async put(k, v) { map.set(k, structuredClone(v)); },
    async transaction(fn) {
      return fn({
        get: async k => (map.has(k) ? structuredClone(map.get(k)) : undefined),
        put: async (k, v) => { map.set(k, structuredClone(v)); },
      });
    },
    _map: map,
  };
}

test('existing static env allowlist and journal fast paths remain authorized', async () => {
  const envRes = await authorizeRunForMonitoring(422269984476165, {
    registeredEnvIds: [422269984476165],
    getRun: async () => { throw new Error('must not call'); },
  });
  assert.equal(envRes.source, 'registered-env');
  const jRes = await authorizeRunForMonitoring(422269984476165, {
    journalIds: [422269984476165],
    getRun: async () => { throw new Error('must not call'); },
  });
  assert.equal(jRes.source, 'research-journal');
});

test('immutable run-level git_snapshot.used_commit passes and drift fails closed', () => {
  const ok = isAuthorizedExternalCPURun(batch3Run, batch3JobSettings, { authorizedCommits: AUTH_COMMITS });
  assert.equal(ok.ok, true);
  assert.equal(ok.metadata.commit_source, 'run.git_snapshot.used_commit');

  // Job-only commit without run-level identity fails closed
  const noRunLevel = { ...batch3Run, git_snapshot: undefined, git_source: { git_url: PINNED_REPO_URL } };
  assert.equal(isAuthorizedExternalCPURun(noRunLevel, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'MISSING_RUN_LEVEL_COMMIT');

  // Mutable job commit drift fails closed
  const drifted = { ...batch3JobSettings, git_source: { git_url: PINNED_REPO_URL, git_commit: 'b'.repeat(40) } };
  assert.equal(isAuthorizedExternalCPURun(batch3Run, drifted, { authorizedCommits: AUTH_COMMITS }).reason, 'MUTABLE_JOB_COMMIT_DRIFT');

  // Run snapshot vs run git_source mismatch fails closed
  const mismatch = { ...batch3Run, git_source: { git_url: PINNED_REPO_URL, git_commit: 'c'.repeat(40) } };
  assert.equal(isAuthorizedExternalCPURun(mismatch, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'COMMIT_IDENTITY_MISMATCH');
});

test('ambiguous compute, GPU accelerator, existing cluster, and untrusted SP fail closed', () => {
  const ambiguous = { ...batch3Run, tasks: [{ task_key: 'vincent', run_id: 1, notebook_task: { notebook_path: 'notebooks/research/cpu_x', source: 'GIT' } }] };
  assert.equal(isAuthorizedExternalCPURun(ambiguous, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'AMBIGUOUS_COMPUTE_CONFIGURATION');

  assert.equal(isAuthorizedExternalCPURun({ ...batch3Run, tasks: [{ ...batch3Run.tasks[0], compute: { hardware_accelerator: 'A10G' } }] }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'GPU_NOT_ALLOWED');
  assert.equal(isAuthorizedExternalCPURun({ ...batch3Run, tasks: [{ ...batch3Run.tasks[0], existing_cluster_id: '0123-abc' }] }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNVERIFIED_EXISTING_CLUSTER');
  assert.equal(isAuthorizedExternalCPURun({ ...batch3Run, creator_user_name: 'someone@example.com' }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNTRUSTED_RUNNER_SP');
});

test('durable DO store writes atomically, verifies readback, and prevents duplicates', async () => {
  const storage = makeMockStorage();
  const store = makeDurableExternalRunStore(storage);
  const res = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
    persist: (id, meta) => store.registerExternalRun(id, meta),
  });
  const body = JSON.parse(res.content[0].text);
  assert.equal(body.status, 'REGISTERED');
  assert.equal(body.persisted, true);
  assert.deepEqual(await store.listIds(), [421849029666980]);

  const dup = await store.registerExternalRun(421849029666980, { git_commit: BATCH3_COMMIT, cpu_only_verified: true });
  assert.equal(dup.ok, true);
  assert.equal(dup.status, 'ALREADY_REGISTERED');
  assert.equal(dup.duplicate_prevented, true);
});

test('GitHub reviewed commit verifier checks trailer and green review CI', async () => {
  const mockFetch = async url => {
    if (url.endsWith('/check-runs')) {
      return { ok: true, json: async () => ({ check_runs: [{ name: 'Vincent reviewed research', conclusion: 'success' }] }) };
    }
    return {
      ok: true,
      json: async () => ({
        commit: { message: `batch 3\n\nVincent-Review: notebooks/research/cpu_research_controller_v1.py ${'0'.repeat(64)}` },
      }),
    };
  };
  const verifier = makeGitHubReviewedCommitVerifier({ fetcher: mockFetch });
  assert.equal((await verifier(BATCH3_COMMIT, ['notebooks/research/cpu_research_controller_v1'])).ok, true);

  const noTrailer = makeGitHubReviewedCommitVerifier({
    fetcher: async url => url.endsWith('/check-runs')
      ? { ok: true, json: async () => ({ check_runs: [{ name: 'review', conclusion: 'success' }] }) }
      : { ok: true, json: async () => ({ commit: { message: 'unreviewed commit' } }) },
  });
  assert.equal((await noTrailer(BATCH3_COMMIT, [])).reason, 'MISSING_REVIEW_TRAILER');
});

test('parseAuthorizedCommits accepts only 40-char lowercase hex SHAs', () => {
  const s = parseAuthorizedCommits({ VINCENT_AUTHORIZED_CPU_COMMITS: JSON.stringify([BATCH3_COMMIT, 'bad', 'A'.repeat(40)]) });
  assert.equal(s.size, 1);
  assert.equal(s.has(BATCH3_COMMIT), true);
});
