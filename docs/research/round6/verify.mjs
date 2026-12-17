// Recompute public metadata using the actual executor file reviewer.
// No MCP connection, jobs, GitHub token, private files or approval claims.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {test} from 'node:test';
import {reviewBundle} from '../../../infra/vincent-general-mcp/file-admission.mjs';
// Use the same local base-class definitions as the executor's own Node tests.
import '../../../infra/vincent-general-mcp/node-cloudflare.test-helper.js';
const {validCPURequest} = await import('../../../infra/vincent-general-mcp/cpu-research-runtime.mjs');

const ledger = JSON.parse(readFileSync(new URL('./receipts.json', import.meta.url)));
const git = (...args) => execFileSync('git', args, {maxBuffer: 1024 * 1024});
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const repository = 'ahmednabeelshah/vincent-ai';
assert.equal(ledger.repository, repository);
assert.equal(ledger.review_workflow_sha256, 'ce16d5553728f2f58fd53a00cf823d0e390f3f5fb92ec4cd2b9a1114b90692cb');
assert.equal(ledger.reviews.length, 10);
assert.equal(new Set(ledger.reviews.map(r => r.commit)).size, ledger.reviews.length);
assert.equal(new Set(ledger.reviews.flatMap(r => [r.review.id, r.cpu.id])).size, 20);
for (const row of ledger.reviews) {
  const {path, commit} = row;
  assert.match(commit, /^[0-9a-f]{40}$/);
  assert.match(path, /^notebooks\/research\/cpu_r6_[a-z]+\.py$/);
  test('public source and executor digest ' + commit, async () => {
    git('merge-base', '--is-ancestor', commit, 'HEAD');
    const entry = {repository, commit, path};
    const file = p => git('show', commit + ':' + p);
    assert.match(git('ls-tree', commit, '--', path).toString(), /^100644 blob /);
    const message = git('log', '-1', '--format=%B', commit).toString();
    assert.deepEqual(message.split('\n').filter(l => l.startsWith('Vincent-Review:')),
      ['Vincent-Review: ' + path + ' ' + row.entry_sha256]);
    assert.equal(hash(file('.github/workflows/vincent-reviewed-research.yml')), ledger.review_workflow_sha256);
    const bundle = await reviewBundle({
      entry, dependencies: [], policy: {repositories: {[repository]: ['notebooks/research']}},
      readBlob: async source => {
        assert.deepEqual(source, entry);
        return {type: 'file', mode: '100644', commit, bytes: file(path)};
      }
    });
    assert.equal(bundle.files[0].sha256, row.entry_sha256);
    assert.equal(bundle.digest, row.expected_review_file_digest);
    assert.equal(row.request_id, bundle.digest.slice(0, 32));
    assert.ok(validCPURequest({
      request_id: row.request_id, workload_id: 'research-cpu-v1', timeout_seconds: 0,
      parameters: {action: 'prepare', commit, path, ci_run: row.review.id, digest: bundle.digest}
    }));
    assert.equal(row.source_gate_passed, row.review.conclusion === 'success' && row.cpu.conclusion === 'success');
    assert.equal(row.cpu.tests_executed, row.cpu.suites.reduce((sum, s) => sum + s.tests, 0));
    assert.equal(row.private_job_submitted, false);
  });
}
