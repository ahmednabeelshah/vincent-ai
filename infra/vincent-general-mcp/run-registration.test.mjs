import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PINNED_REPO_URL,
  PINNED_RUNNER_SP,
  authorizeRunForMonitoring,
  isAuthorizedExternalCPURun,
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
  git_source: {
    git_url: PINNED_REPO_URL,
    git_commit: BATCH3_COMMIT,
  },
  environments: cpuEnv,
};

test('existing static env allowlist run (Batch 2) remains authorized without extra calls', async () => {
  const res = await authorizeRunForMonitoring(422269984476165, {
    registeredEnvIds: [422269984476165],
    getRun: async () => { throw new Error('should not call'); },
  });
  assert.equal(res.authorized, true);
  assert.equal(res.source, 'registered-env');
});

test('existing research-journal run remains authorized without extra calls', async () => {
  const res = await authorizeRunForMonitoring(422269984476165, {
    journalIds: [422269984476165],
    getRun: async () => { throw new Error('should not call'); },
  });
  assert.equal(res.authorized, true);
  assert.equal(res.source, 'research-journal');
});

test('Batch 3 external authorized CPU run passes immutable commit + CPU-only verification', async () => {
  const res = await authorizeRunForMonitoring(421849029666980, {
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
  });
  assert.equal(res.authorized, true);
  assert.equal(res.source, 'verified-external-cpu');
  assert.equal(res.metadata.job_id, 944927129470496);
  assert.equal(res.metadata.git_commit, BATCH3_COMMIT);
  assert.equal(res.metadata.cpu_only_verified, true);
});

test('unlisted or malformed git commit fails closed', () => {
  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    git_source: { git_url: PINNED_REPO_URL, git_commit: 'not-a-sha' },
  }, { authorizedCommits: AUTH_COMMITS }).reason, 'UNVERIFIED_GIT_COMMIT');

  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    git_source: { git_url: PINNED_REPO_URL, git_commit: 'a'.repeat(40) },
  }, { authorizedCommits: AUTH_COMMITS }).reason, 'COMMIT_NOT_AUTHORIZED');
});

test('foreign repo, untrusted SP, GPU cluster/env/accelerator, and bad notebook fail closed', () => {
  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    git_source: { git_url: 'https://github.com/attacker/evil', git_commit: BATCH3_COMMIT },
  }, { authorizedCommits: AUTH_COMMITS }).reason, 'UNTRUSTED_GIT_SOURCE');

  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    run_as: { service_principal_name: '00000000-0000-0000-0000-000000000000' },
  }, { authorizedCommits: AUTH_COMMITS }).reason, 'UNTRUSTED_RUNNER_SP');

  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], compute: { hardware_accelerator: 'A10G' } }],
  }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'GPU_NOT_ALLOWED');

  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], existing_cluster_id: '0123-456789-abcd' }],
  }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNVERIFIED_EXISTING_CLUSTER');

  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], new_cluster: { node_type_id: 'g5.xlarge' } }],
  }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'GPU_NOT_ALLOWED');

  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    environments: [{ environment_key: 'default', spec: { accelerator: 'A10G' } }],
  }, { authorizedCommits: AUTH_COMMITS }).reason, 'GPU_NOT_ALLOWED');

  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], environment_key: 'missing' }],
  }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNKNOWN_ENVIRONMENT_KEY');

  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], notebook_task: { notebook_path: 'notebooks/other', source: 'GIT' } }],
  }, batch3JobSettings, { authorizedCommits: AUTH_COMMITS }).reason, 'UNAPPROVED_NOTEBOOK_PATH');
});

test('registerAuthorizedRun requires execute scope AND mandatory confirmed persistence', async () => {
  const denied = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer bad',
    authenticate: async () => false,
    cfg: {},
  });
  assert.equal(denied.isError, true);

  const noPersist = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
  });
  assert.equal(noPersist.isError, true);
  assert.equal(noPersist.content[0].text, 'PERSISTENCE_REQUIRED');

  const failPersist = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
    persist: async () => ({ ok: false }),
  });
  assert.equal(failPersist.isError, true);
  assert.equal(failPersist.content[0].text, 'PERSISTENCE_FAILED');

  const saved = [];
  const created = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    authorizedCommits: AUTH_COMMITS,
    persist: async (id, meta) => { saved.push({ id, meta }); return { ok: true }; },
  });
  const payload = JSON.parse(created.content[0].text);
  assert.equal(payload.status, 'REGISTERED');
  assert.equal(payload.persisted, true);
  assert.equal(payload.cpu_only_verified, true);
  assert.equal(saved.length, 1);

  const dup = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    journalIds: [421849029666980],
    persist: async () => { throw new Error('must not duplicate'); },
  });
  const dupPayload = JSON.parse(dup.content[0].text);
  assert.equal(dupPayload.status, 'ALREADY_REGISTERED');
  assert.equal(dupPayload.duplicate_prevented, true);
});

test('parseAuthorizedCommits accepts only valid 40-char lowercase hex SHAs', () => {
  const s = parseAuthorizedCommits({
    VINCENT_AUTHORIZED_CPU_COMMITS: JSON.stringify([BATCH3_COMMIT, 'bad', 'A'.repeat(40)]),
  });
  assert.equal(s.size, 1);
  assert.equal(s.has(BATCH3_COMMIT), true);
});
