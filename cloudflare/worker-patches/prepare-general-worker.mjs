import { createHash } from 'node:crypto';

export const DEPLOYED_GENERAL_WORKER_SHA256 = '5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27';
export const CHECKPOINT_READ_MODULE = 'checkpoint-read-only.mjs';

const IMPORT_ANCHOR = "import {fileReviewDefinition,reviewFileRequest} from './file-review-tool.mjs';";
const TOOLS_ANCHOR = '...defs,checkpointConsentDefinition,...executionDefs,...probeDefs';
const DISPATCH_ANCHOR = "  if(n===CHECKPOINT_CONSENT_TOOL)return result(rid,await checkpointConsent(req.headers.get('Authorization'),cfg,authenticate,a));";

export function sha256(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function replaceOnce(source, anchor, replacement, label) {
  const first = source.indexOf(anchor);
  if (first < 0 || source.indexOf(anchor, first + anchor.length) >= 0) {
    throw new Error('worker_patch_anchor_' + label);
  }
  return source.slice(0, first) + replacement + source.slice(first + anchor.length);
}

export function applyCheckpointReadIntegration(source) {
  if (typeof source !== 'string' || !source.length) throw new TypeError('worker_source_required');
  if (source.includes('checkpointReadDefinition') || source.includes('CHECKPOINT_READ_TOOL')) {
    throw new Error('checkpoint_read_already_integrated');
  }
  let out = replaceOnce(
    source,
    IMPORT_ANCHOR,
    IMPORT_ANCHOR + "\nimport {CHECKPOINT_READ_TOOL,checkpointReadDefinition,checkpointReadTool} from './checkpoint-read-only.mjs';",
    'import'
  );
  out = replaceOnce(
    out,
    TOOLS_ANCHOR,
    '...defs,checkpointConsentDefinition,checkpointReadDefinition,...executionDefs,...probeDefs',
    'tools'
  );
  out = replaceOnce(
    out,
    DISPATCH_ANCHOR,
    DISPATCH_ANCHOR + "\n  if(n===CHECKPOINT_READ_TOOL)return result(rid,await checkpointReadTool(req.headers.get('Authorization'),cfg,authenticate,env,a));",
    'dispatch'
  );
  return out;
}

export function preparePinnedGeneralWorker(source) {
  const actual = sha256(source);
  if (actual !== DEPLOYED_GENERAL_WORKER_SHA256) throw new Error('deployed_worker_source_digest_mismatch');
  const patched = applyCheckpointReadIntegration(source);
  return Object.freeze({
    source_sha256: actual,
    patched_source_sha256: sha256(patched),
    module: CHECKPOINT_READ_MODULE,
    source: patched
  });
}
