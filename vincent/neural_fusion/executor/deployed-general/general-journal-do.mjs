// Cloudflare runtime adapter. Not exposed through any HTTP or MCP route.
// A single named object must be shared by every Vincent GPU launch path.
// No production binding or migration is applied by this commit.
import {DurableObject} from 'cloudflare:workers';
import {makeJournal} from './general-lifecycle-journal.mjs';
export class VincentGpuJournal extends DurableObject {
 constructor(ctx,env){super(ctx,env);this.journal=makeJournal(ctx.storage);}
 current(){return this.journal.current();}
 lookupRun(x){return this.journal.lookupRun(x);}
 reserve(x){return this.journal.reserve(x);}
 markSubmissionUncertain(x){return this.journal.markSubmissionUncertain(x);}
 claimUncertainRecovery(x){return this.journal.claimUncertainRecovery(x);}
 registerObservedRun(x){return this.journal.registerObservedRun(x);}
 markCancellationUncertain(x){return this.journal.markCancellationUncertain(x);}
 observeTerminal(x){return this.journal.observeTerminal(x);}
 confirmTerminal(x){return this.journal.confirmTerminal(x);}
 abandonUnsubmitted(x){return this.journal.abandonUnsubmitted(x);}
}
export function sharedJournal(env){
 if(!env.VINCENT_GPU_JOURNAL||typeof env.VINCENT_GPU_JOURNAL.getByName!=='function')throw Error('Shared coordinator missing');
 return env.VINCENT_GPU_JOURNAL.getByName('vincent-secondary-gpu');
}
