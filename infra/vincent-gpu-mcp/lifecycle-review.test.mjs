import test from "node:test";
import assert from "node:assert/strict";
import {reviewLifecycle} from "./lifecycle-review.mjs";

const hash="a".repeat(64), commit="b".repeat(40), now=10000;
const baseline=()=>({now,inventory:{account:"secondary",project:"vincent",complete:true,observedAt:now,
 unresolvedSubmission:false,unresolvedCancellation:false,runs:[]},candidate:{account:"secondary",project:"vincent",
 purpose:"individual",platform:"a10g",repoCommit:commit,notebookSha256:hash,configSha256:hash,
 reviewed:true,cpuChecksPassed:true,readiness:{passed:true,repoCommit:commit,configSha256:hash,platform:"a10g",reportSha256:hash}}});
const run=(state="RUNNING")=>({account:"secondary",project:"vincent",runId:123,state});
const check=(x,action)=>{const r=reviewLifecycle(x);assert.equal(r.action,action);assert.equal(r.executable,false);assert.equal(Object.isFrozen(r),true);return r;};

test("reviewed individual candidate recommends A10G, never grants execution",()=>check(baseline(),"REVIEW_PLAN"));
test("primary workspace always rejected",()=>{const x=baseline();x.inventory.account="primary";check(x,"HOLD");});
test("incomplete and stale observations fail closed",()=>{for(const patch of [{complete:false},{observedAt:now-121},{observedAt:now+1}]){const x=baseline();Object.assign(x.inventory,patch);check(x,"HOLD");}});
test("ambiguous submission and cancellation require reconciliation",()=>{for(const key of ["unresolvedSubmission","unresolvedCancellation"]){const x=baseline();x.inventory[key]=true;check(x,"RECONCILE");}});
test("lost prior run cannot be treated as idle",()=>{const x=baseline();x.lastObservation={runId:123};check(x,"RECONCILE");});
test("active run remains protected despite long runtime",()=>{const x=baseline();x.inventory.runs=[{...run(),elapsedSeconds:999999}];check(x,"OBSERVE");});
test("cancel only reviewed with verified fatal evidence bound to owned run",()=>{const x=baseline();x.inventory.runs=[{...run(),failureEvidence:{verified:true,severity:"fatal",reportSha256:hash,runId:999}}];check(x,"OBSERVE");x.inventory.runs[0].failureEvidence.runId=123;check(x,"REVIEW_STOP");});
test("terminating run must reconcile before replacement",()=>{const x=baseline();x.inventory.runs=[run("TERMINATING")];check(x,"OBSERVE");});
test("foreign, duplicate, concurrent and unknown runs block",()=>{for(const runs of [[{...run(),project:"rupaiyya"}],[run(),run()],[run(),{...run(),runId:124}],[run("UNKNOWN")]]){const x=baseline();x.inventory.runs=runs;check(x,"HOLD");}});
test("unreviewed edits cannot become launch recommendations",()=>{const x=baseline();x.candidate.reviewed=false;check(x,"REVIEW_ARTIFACT");});
test("stale validation evidence cannot be reused on changed config",()=>{const x=baseline();x.candidate.configSha256="c".repeat(64);check(x,"REVIEW_VALIDATION");});
test("RTX reserved for fusion",()=>{const x=baseline();x.candidate.platform="rtx6000";check(x,"HOLD");x.candidate.purpose="fusion";x.candidate.readiness.platform="rtx6000";check(x,"REVIEW_PLAN");});
test("resume requires checkpoint, optimizer and completed candidate integrity",()=>{const x=baseline();x.candidate.resume=true;check(x,"HOLD");x.checkpoint={verified:true,optimizerVerified:true,completedCandidatesRetained:true,configSha256:hash,manifestSha256:hash,step:250};check(x,"REVIEW_PLAN");x.checkpoint.completedCandidatesRetained=false;check(x,"HOLD");});
test("invalid clocks fail closed",()=>{for(const patch of [{now:NaN},{maxAgeSeconds:1000}])check({...baseline(),...patch},"HOLD");});
