// The native validation workflow also runs the separately pinned JARVIS kernel suite.
// It also exercises the JARVIS integration contract class from that pinned checkout.
import test from 'node:test';
import assert from 'node:assert/strict';
import { sha256, applyCheckpointReadIntegration, preparePinnedGeneralWorker,
  DEPLOYED_GENERAL_WORKER_SHA256, CHECKPOINT_READ_MODULE } from '../cloudflare/worker-patches/prepare-general-worker.mjs';

const fixture = [
  "import {fileReviewDefinition,reviewFileRequest} from './file-review-tool.mjs';",
  "const CHECKPOINT_CONSENT_TOOL='vincent_general_checkpoint_authorize';",
  "const tools=[...defs,checkpointConsentDefinition,...executionDefs,...probeDefs];",
  "  if(n===CHECKPOINT_CONSENT_TOOL)return result(rid,await checkpointConsent(req.headers.get('Authorization'),cfg,authenticate,a));"
].join('\n');

test('patch inserts dedicated module, discoverable read-only tool and scope-checked dispatch once', () => {
  const patched = applyCheckpointReadIntegration(fixture);
  assert.match(patched, /from '.\/checkpoint-read-only\.mjs'/);
  assert.match(patched, /checkpointConsentDefinition,checkpointReadDefinition/);
  assert.match(patched, /checkpointReadTool\(req\.headers\.get\('Authorization'\),cfg,authenticate,env,a\)/);
  assert.equal((patched.match(/checkpointReadDefinition/g) || []).length, 2);
  assert.equal((patched.match(/checkpointReadTool\(/g) || []).length, 1);
});

test('patch refuses already-integrated source and non-unique anchors', () => {
  const patched = applyCheckpointReadIntegration(fixture);
  assert.throws(() => applyCheckpointReadIntegration(patched), /already_integrated/);
  assert.throws(() => applyCheckpointReadIntegration(fixture + '\n' + fixture.split('\n')[0]), /anchor_import/);
});

test('production wrapper requires the exact deployed source digest', () => {
  assert.match(DEPLOYED_GENERAL_WORKER_SHA256, /^[a-f0-9]{64}$/);
  assert.throws(() => preparePinnedGeneralWorker(fixture), /source_digest_mismatch/);
  assert.equal(sha256(fixture).length, 64);
  assert.equal(CHECKPOINT_READ_MODULE, 'checkpoint-read-only.mjs');
});
