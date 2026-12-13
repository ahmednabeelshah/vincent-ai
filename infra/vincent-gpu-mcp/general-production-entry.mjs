// Candidate deployment entrypoint. No deployment or migration is applied here.
import {createWorker} from './general-worker.mjs';
import {createProductionRuntime} from './general-production-runtime.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {connectionProbe} from './general-connection-probe.mjs';
import {createStandingRuntime} from './general-standing-runtime.mjs';
import {monitorRun,monitorConfigured} from './general-owner-monitor.mjs';
export {VincentGpuJournal} from './general-journal-do.mjs';
export default createWorker({connectionProbe,monitor:monitorRun,monitorReady:monitorConfigured,standingFactory:(env,opts)=>createStandingRuntime(env,{...opts,journalFactory:sharedJournal}),runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:sharedJournal})});

export {VincentGeneralReadinessEvidence} from './general-readiness-evidence.mjs';
