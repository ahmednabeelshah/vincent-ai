const id=x=>Number.isSafeInteger(x)&&x>0;
const sameScope=(e,r)=>e?.account===r.account&&e?.workspace===r.workspace&&e?.volume===r.volume;
const nowSeconds=()=>Math.floor(Date.now()/1000);

export function createTrustedReadiness({provider,clock=nowSeconds}) {
 if(!provider||!['storage','jobPermission','compute','inventory'].every(k=>typeof provider[k]==='function'))
  throw Error('Trusted provider required');
 return async function inspectReadiness(registration,request) {
  if(registration?.account!=='secondary'||!registration.workspace||!registration.volume?.startsWith('/Volumes/')||
    !id(registration.jobId)||!registration.runner||!id(registration.minFreeBytes))
   throw Error('Incomplete readiness registration');
  const [storage,acl,compute,inventory]=await Promise.all([
   provider.storage(registration),provider.jobPermission(registration),
   provider.compute(registration,request.platform),provider.inventory(registration)
  ]);
  const now=clock();
  const fresh=e=>Number.isSafeInteger(e?.observedAt)&&e.observedAt<=now&&now-e.observedAt<=120;
  if(![storage,acl,compute,inventory].every(fresh)||
     !sameScope(storage,registration)||acl.workspace!==registration.workspace||
     compute.workspace!==registration.workspace||inventory.workspace!==registration.workspace)
   throw Error('Stale or mismatched readiness evidence');
  const runnerVerified=acl.jobId===registration.jobId&&acl.runner===registration.runner&&
   acl.canRun===true&&acl.runAsVerified===true;
  const storageVerified=storage.runner===registration.runner&&storage.readbackVerified===true&&
   storage.capacitySource==='provider-quota'&&Number.isSafeInteger(storage.availableBytes)&&
   storage.availableBytes>=registration.minFreeBytes;
  const resourceVerified=compute.platform===request.platform&&compute.available===true&&compute.noFallback===true;
  const {observedAt:invObserved,workspace:unused,sharedLeaseVerified,...journalInventory}=inventory;
  return {observedAt:Math.min(storage.observedAt,acl.observedAt,compute.observedAt,invObserved),
   platform:request.platform,runnerVerified,storageVerified,resourceVerified,
   zeroCostVerified:compute.zeroCostVerified===true,paidBudgetEnforced:compute.paidBudgetEnforced===true,
   maxRateMicrosPerHour:compute.maxRateMicrosPerHour,currency:compute.currency,
   sharedLeaseVerified:sharedLeaseVerified===true,checkpointDigest:storage.checkpointDigest,inventory:{...journalInventory,observed_at:invObserved}};
 };
}
