// Candidate deployment entrypoint. No deployment or migration is applied here.
import {createWorker} from './general-worker.mjs';
import {createProductionRuntime} from './general-production-runtime.mjs';
import {sharedJournal} from './general-journal-do.mjs';
import {connectionProbe} from './general-connection-probe.mjs';
export {VincentGpuJournal} from './general-journal-do.mjs';
export default createWorker({connectionProbe,runtimeFactory:(env,opts)=>createProductionRuntime(env,{...opts,journalFactory:sharedJournal})});
