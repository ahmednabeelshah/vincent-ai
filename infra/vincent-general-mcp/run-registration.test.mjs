import test from 'node:test';
import assert from 'node:assert/strict';
import {
  PINNED_REPO_URL,
  PINNED_RUNNER_SP,
  authorizeRunForMonitoring,
  isAuthorizedExternalCPURun,
  registerAuthorizedRun,
} from './run-registration.mjs';

const batch3Run = {
  run_id: 421849029666980,
  job_id: 944927129470496,
  run_name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  state: { life_cycle_state: 'RUNNING' },
  tasks: [
    {
      task_key: 'vincent',
      run_id: 111111111,
      notebook_task: { notebook_path: 'notebooks/research/cpu_research_controller_v1', source: 'GIT' },
    },
  ],
};

const batch3JobSettings = {
  name: 'Vincent-CPU-525ce9a7c35aecff-4b390336817b8900',
  run_as: { service_principal_name: PINNED_RUNNER_SP },
  git_source: {
    git_url: PINNED_REPO_URL,
    git_commit: '525ce9a7c35aecff22395fc5ea21b6ee1f9ce230',
  },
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

test('Batch 3 external authorized CPU run passes strict verification', async () => {
  const res = await authorizeRunForMonitoring(421849029666980, {
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
  });
  assert.equal(res.authorized, true);
  assert.equal(res.source, 'verified-external-cpu');
  assert.equal(res.metadata.job_id, 944927129470496);
  assert.equal(res.metadata.git_commit, '525ce9a7c35aecff22395fc5ea21b6ee1f9ce230');
});

test('foreign repo, untrusted SP, GPU accelerator, and bad notebook paths fail closed', () => {
  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    git_source: { git_url: 'https://github.com/attacker/evil' },
  }).reason, 'UNTRUSTED_GIT_SOURCE');
  assert.equal(isAuthorizedExternalCPURun(batch3Run, {
    ...batch3JobSettings,
    run_as: { service_principal_name: '00000000-0000-0000-0000-000000000000' },
  }).reason, 'UNTRUSTED_RUNNER_SP');
  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], compute: { hardware_accelerator: 'A10G' } }],
  }, batch3JobSettings).reason, 'GPU_NOT_ALLOWED');
  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    tasks: [{ ...batch3Run.tasks[0], notebook_task: { notebook_path: 'notebooks/other', source: 'GIT' } }],
  }, batch3JobSettings).reason, 'UNAPPROVED_NOTEBOOK_PATH');
  assert.equal(isAuthorizedExternalCPURun({
    ...batch3Run,
    run_name: 'arbitrary-job-name',
  }, batch3JobSettings).reason, 'UNRECOGNIZED_RUN_NAME');
});

test('unauthorized foreign run monitoring is rejected', async () => {
  await assert.rejects(
    () => authorizeRunForMonitoring(999999, {
      getRun: async () => ({ ...batch3Run, run_id: 999999, run_name: 'foreign-job' }),
      getJob: async () => ({ settings: batch3JobSettings }),
    }),
    /Monitoring not authorized/,
  );
});

test('registerAuthorizedRun requires execute scope, is idempotent, and persists verified runs', async () => {
  const denied = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer bad',
    authenticate: async () => false,
    cfg: {},
  });
  assert.equal(denied.isError, true);

  const saved = [];
  const created = await registerAuthorizedRun({
    args: { run_id: 421849029666980 },
    authHeader: 'Bearer ok',
    authenticate: async () => true,
    cfg: {},
    getRun: async () => batch3Run,
    getJob: async () => ({ settings: batch3JobSettings }),
    persist: async (id, meta) => saved.push({ id, meta }),
  });
  const payload = JSON.parse(created.content[0].text);
  assert.equal(payload.status, 'REGISTERED');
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
