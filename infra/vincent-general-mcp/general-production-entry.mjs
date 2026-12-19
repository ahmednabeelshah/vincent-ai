import {standalone} from './standalone.mjs';
import {handleBridge} from './interactive-notebook-bridge.mjs';
import {handleNotebookTelemetry} from './interactive-notebook-monitor.mjs';
// Candidate deployment entrypoint. No deployment or migration is applied here.
import {createWorker} from './general-worker.mjs';
import {createNativeRuntime,freeEditionEnrollment} from './general-native-runtime.mjs';
import {createReviewedRuntime} from './reviewed-gpu-workload-runtime.mjs';
import {verifyReviewedSource} from './reviewed-gpu-source-review.mjs';
import {makeGeneralDatabricksTransport} from './general-databricks-transport.mjs';
import {inspectReadiness} from './general-readiness-evidence.mjs';
import {digestHex} from './file-admission.mjs';
import {createProductionRuntime} from './general-production-runtime.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
const coordinatedJournal=env=>makeCoordinatedJournal(sharedJournal(env),env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'));
import {connectionProbe} from './general-connection-probe.mjs';
import {createStandingRuntime} from './general-standing-runtime.mjs';
import {monitorRun,monitorConfigured} from './general-owner-monitor.mjs';
export {VincentGpuJournal} from './general-journal-do.mjs';
const reviewedFreeEnrollment=env=>freeEditionEnrollment(env)!==null;
const reviewedFactory=env=>createReviewedRuntime(env,{api:makeGeneralDatabricksTransport(env,{freeEnrollment:reviewedFreeEnrollment}),journal:coordinatedJournal(env),freeEnrollment:reviewedFreeEnrollment,inspect:inspectReadiness,verifySource:verifyReviewedSource,digest:x=>digestHex('SHA-256',x)});
const researchFactory=env=>({api:makeGeneralDatabricksTransport(env),journal:coordinatedJournal(env),
 inspect:inspectReadiness,registered:()=>sharedJournal(env).researchIds(),
 arm:id=>sharedJournal(env).armResearch(id),poll:id=>sharedJournal(env).researchStatus(id)});
const existingWorker=createWorker({standaloneFactory:standalone,researchFactory,reviewedFactory,nativeFactory:env=>createNativeRuntime(env,{journal:coordinatedJournal(env)}),connectionProbe,monitor:monitorRun,monitorReady:monitorConfigured,standingFactory:(env,opts)=>createStandingRuntime(env,{...opts,journalFactory:coordinatedJournal}),runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:coordinatedJournal})});

export {VincentGeneralReadinessEvidence} from './general-readiness-evidence.mjs';

export default {async scheduled(_event,env,ctx){
 // Only a protected administrator-installed policy can enable native submissions.
 // Existing owner monitor alarm and HTTP endpoints remain unchanged.
 ctx.waitUntil(sharedJournal(env).tickAutonomous().catch(()=>{}));
},async fetch(req,env,ctx){if(new URL(req.url).pathname==='/v1/standalone'){
 try{return await standalone(env).receive(req);}catch{return new Response(null,{status:400});}
}if(new URL(req.url).pathname==='/v1/notebook-bridge')return handleBridge(req,env);if(new URL(req.url).pathname==='/v1/notebook-telemetry')return handleNotebookTelemetry(req,env);return existingWorker.fetch(req,env,ctx);}};

