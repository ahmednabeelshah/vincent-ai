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
export default createWorker({reviewedFactory,nativeFactory:env=>createNativeRuntime(env,{journal:coordinatedJournal(env)}),connectionProbe,monitor:monitorRun,monitorReady:monitorConfigured,standingFactory:(env,opts)=>createStandingRuntime(env,{...opts,journalFactory:coordinatedJournal}),runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:coordinatedJournal})});

export {VincentGeneralReadinessEvidence} from './general-readiness-evidence.mjs';
