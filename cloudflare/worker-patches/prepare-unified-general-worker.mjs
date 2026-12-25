import { createHash } from 'node:crypto';
import { applyCheckpointReadIntegration, DEPLOYED_GENERAL_WORKER_SHA256 } from './prepare-general-worker.mjs';

export const UNIFIED_MODULES = Object.freeze([
  'checkpoint-read-only.mjs',
  'run-registration.mjs',
]);

const RUN_REG_IMPORT_ANCHOR = "import {CHECKPOINT_READ_TOOL,checkpointReadDefinition,checkpointReadTool} from './checkpoint-read-only.mjs';";
const TOOLS_ANCHOR = 'checkpointReadDefinition,...executionDefs';
const REGISTER_DISPATCH_ANCHOR = "  if(n==='vincent_general_registered_runs')return result(rid,content({run_ids:[...new Set([...registeredRuns(env),...await researchIds()])]}));";

export function sha256(text) {
  return createHash('sha256').update(text, 'utf8').digest('hex');
}

function replaceOnce(source, anchor, replacement, label) {
  const first = source.indexOf(anchor);
  if (first < 0 || source.indexOf(anchor, first + anchor.length) >= 0) {
    throw new Error('unified_patch_anchor_' + label);
  }
  return source.slice(0, first) + replacement + source.slice(first + anchor.length);
}

/**
 * Applies both PR #107 checkpoint read-only integration AND permanent
 * fail-closed external CPU run registration onto general-worker.mjs.
 */
export function applyUnifiedGeneralWorkerPatch(source) {
  let out = applyCheckpointReadIntegration(source);
  out = replaceOnce(
    out,
    RUN_REG_IMPORT_ANCHOR,
    RUN_REG_IMPORT_ANCHOR + "\nimport {REGISTER_RUN_TOOL,registerRunDefinition,parseAuthorizedCommits,authorizeRunForMonitoring,registerAuthorizedRun} from './run-registration.mjs';",
    'import_run_reg'
  );
  out = replaceOnce(
    out,
    TOOLS_ANCHOR,
    'checkpointReadDefinition,registerRunDefinition,...executionDefs',
    'tools_run_reg'
  );
  out = replaceOnce(
    out,
    REGISTER_DISPATCH_ANCHOR,
    `  if(n===REGISTER_RUN_TOOL)return result(rid,await registerAuthorizedRun({args:a,authHeader:req.headers.get('Authorization'),authenticate,cfg,execScope:EXEC,registeredEnvIds:registeredRuns(env),journalIds:await researchIds(),getRun:id=>researchFactory(env).api.getRun(id),getJob:id=>researchFactory(env).api.getJob(id),authorizedCommits:parseAuthorizedCommits(env),persist:async(id,meta)=>researchFactory(env).journal.registerExternalRun(id,meta)}));\n` + REGISTER_DISPATCH_ANCHOR,
    'dispatch_run_reg'
  );
  return out;
}

export function prepareUnifiedGeneralWorker(source, { expectedSha256 = DEPLOYED_GENERAL_WORKER_SHA256 } = {}) {
  const actual = sha256(source);
  if (actual !== expectedSha256) throw new Error('deployed_worker_source_digest_mismatch');
  const patched = applyUnifiedGeneralWorkerPatch(source);
  return Object.freeze({
    source_sha256: actual,
    patched_source_sha256: sha256(patched),
    modules: UNIFIED_MODULES,
    source: patched,
  });
}
