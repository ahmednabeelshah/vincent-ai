// Candidate deployment entrypoint. No deployment or migration is applied here.
import {createWorker} from './general-worker.mjs';
import {createNativeRuntime} from './general-native-runtime.mjs';
import {createProductionRuntime} from './general-production-runtime.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {makeCoordinatedJournal} from './general-coordination.mjs';
const coordinatedJournal=env=>makeCoordinatedJournal(sharedJournal(env),env.VINCENT_LEGACY_REGISTRY.getByName('vincent-secondary'));
import {connectionProbe} from './general-connection-probe.mjs';
import {createStandingRuntime} from './general-standing-runtime.mjs';
import {monitorRun,monitorConfigured} from './general-owner-monitor.mjs';
export {VincentGpuJournal} from './general-journal-do.mjs';
export default createWorker({nativeFactory:env=>createNativeRuntime(env,{journal:coordinatedJournal(env)}),connectionProbe,monitor:monitorRun,monitorReady:monitorConfigured,standingFactory:(env,opts)=>createStandingRuntime(env,{...opts,journalFactory:coordinatedJournal}),runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:coordinatedJournal})});

export {VincentGeneralReadinessEvidence} from './general-readiness-evidence.mjs';
