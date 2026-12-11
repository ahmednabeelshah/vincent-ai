// Offline lifecycle advisor. No credentials, network, MCP routes, or mutation APIs.
// Recommendations are NOT permissions or requests to execute; existing grants remain authoritative.
const terminal = new Set(["TERMINATED", "SKIPPED", "INTERNAL_ERROR"]);
const active = new Set(["QUEUED", "PENDING", "RUNNING", "TERMINATING", "BLOCKED", "WAITING_FOR_RETRY"]);
const digest = x => typeof x === "string" && /^[a-f0-9]{64}$/.test(x);
const commit = x => typeof x === "string" && /^[a-f0-9]{40}$/.test(x);
const id = x => Number.isSafeInteger(x) && x > 0;
const advise = (action, reason, details={}) => Object.freeze({action, reason, ...details, executable:false});

export function reviewLifecycle({inventory, candidate, checkpoint, now, lastObservation, maxAgeSeconds=120}={}) {
  if (!Number.isSafeInteger(now) || !Number.isSafeInteger(maxAgeSeconds) || maxAgeSeconds<1 || maxAgeSeconds>300)
    return advise("HOLD","Invalid review clock");
  if (inventory?.account !== "secondary" || inventory?.project !== "vincent" ||
      inventory?.complete !== true || !Array.isArray(inventory.runs) ||
      !Number.isSafeInteger(inventory.observedAt) || inventory.observedAt>now ||
      now-inventory.observedAt>maxAgeSeconds)
    return advise("HOLD","Fresh complete secondary Vincent inventory required");
  if (inventory.unresolvedSubmission !== false || inventory.unresolvedCancellation !== false)
    return advise("RECONCILE","Ambiguous operation; do not submit or cancel again");
  const seen = new Set();
  for (const run of inventory.runs) {
    if (!id(run?.runId) || seen.has(run.runId) || run.account!=="secondary" ||
        run.project!=="vincent" || !(active.has(run.state)||terminal.has(run.state)))
      return advise("HOLD","Unverified run identity or lifecycle");
    seen.add(run.runId);
  }
  if (lastObservation?.runId && !seen.has(lastObservation.runId))
    return advise("RECONCILE","Previously observed run missing from inventory");
  const running = inventory.runs.filter(r=>active.has(r.state));
  if (running.length>1) return advise("HOLD","Concurrent GPU run conflict");
  if (running.length===1) {
    const run=running[0];
    if (run.state==="TERMINATING")
      return advise("OBSERVE","Cancellation is not terminal",{runId:run.runId});
    if (run.failureEvidence?.verified===true && run.failureEvidence?.severity==="fatal" &&
        digest(run.failureEvidence?.reportSha256) &&
        run.failureEvidence?.runId===run.runId)
      return advise("REVIEW_STOP","Verified fatal fault; review under existing cancellation authority",
        {runId:run.runId,evidenceSha256:run.failureEvidence.reportSha256});
    return advise("OBSERVE","Active run; elapsed time or stale telemetry alone never justifies stopping",
      {runId:run.runId});
  }
  if (!candidate || candidate.account!=="secondary" || candidate.project!=="vincent" ||
      !["individual","fusion"].includes(candidate.purpose) || !commit(candidate.repoCommit) ||
      !digest(candidate.notebookSha256) || !digest(candidate.configSha256))
    return advise("REVIEW_ARTIFACT","Exact candidate artifact and configuration required");
  const platform=candidate.purpose==="fusion"?"rtx6000":"a10g";
  if (candidate.platform!==platform) return advise("HOLD","A10G-first individual and RTX fusion policy");
  if (candidate.reviewed!==true || candidate.cpuChecksPassed!==true)
    return advise("REVIEW_ARTIFACT","Candidate requires review and CPU validation",{platform});
  if (candidate.readiness?.passed!==true ||
      candidate.readiness.repoCommit!==candidate.repoCommit ||
      candidate.readiness.configSha256!==candidate.configSha256 ||
      candidate.readiness.platform!==platform ||
      !digest(candidate.readiness.reportSha256))
    return advise("REVIEW_VALIDATION","GPU validation evidence required",{platform});
  if (candidate.resume===true &&
      (checkpoint?.verified!==true || checkpoint?.optimizerVerified!==true ||
       checkpoint?.completedCandidatesRetained!==true ||
       checkpoint?.configSha256!==candidate.configSha256 ||
       !digest(checkpoint?.manifestSha256) || !Number.isSafeInteger(checkpoint.step) ||
       checkpoint.step<0))
    return advise("HOLD","Verified compatible recovery checkpoint required");
  return advise("REVIEW_PLAN","Candidate ready for administrator review through existing authorization",
    {platform,repoCommit:candidate.repoCommit,notebookSha256:candidate.notebookSha256,
     configSha256:candidate.configSha256,resume:candidate.resume===true});
}
