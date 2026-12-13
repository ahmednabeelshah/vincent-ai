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
   provider.compute(registration,request.platform,registration.workloadClass),
   provider.inventory(registration)
  ]);
  const now=clock();
  const fresh=e=>Number.isSafeInteger(e?.observedAt)&&e.observedAt<=now&&now-e.observedAt<=120;
  if(![storage,acl,compute,inventory].every(fresh)||
     !sameScope(storage,registration)||!sameScope(acl,registration)||
     !sameScope(compute,registration)||inventory.account!=='secondary'||
     inventory.project!=='vincent'||inventory.workspace!==registration.workspace)
   throw Error('Stale or mismatched readiness evidence');
  const runnerVerified=acl.jobId===registration.jobId&&acl.runner===registration.runner&&
   acl.canRun===true&&acl.runAsVerified===true;
  const allowedStorageSource=registration.workloadClass==='gpu_preflight'
   ?['bounded-probe','provider-quota'].includes(storage.capacitySource)
   :storage.capacitySource==='provider-quota';
  const availableBytes=Number.isSafeInteger(storage.availableBytes)?storage.availableBytes:-1;
  const storageVerified=storage.runner===registration.runner&&storage.readbackVerified===true&&
   allowedStorageSource&&availableBytes>=registration.minFreeBytes;
  const resourceVerified=compute.platform===request.platform&&compute.available===true&&compute.noFallback===true;
  const inventoryVerified=inventory.account==='secondary'&&inventory.project==='vincent'&&
   inventory.complete===true&&inventory.unresolved_submission===false&&
   inventory.unresolved_cancellation===false&&Array.isArray(inventory.runs)&&
   inventory.runs.length===0&&inventory.sharedLeaseVerified===true;
  const {observedAt:invObserved,workspace:unused,sharedLeaseVerified,...journalInventory}=inventory;
  return {observedAt:Math.min(storage.observedAt,acl.observedAt,compute.observedAt,invObserved),
   platform:request.platform,runnerVerified,storageVerified,storageCapacitySource:storage.capacitySource,
   availableBytes,artifactBytes:registration.artifactBytes,resourceVerified,
   zeroCostVerified:compute.zeroCostVerified===true,paidBudgetEnforced:compute.paidBudgetEnforced===true,
   maxRateMicrosPerHour:compute.maxRateMicrosPerHour,currency:compute.currency,
   sharedLeaseVerified:inventoryVerified,checkpointDigest:storage.checkpointDigest,
   inventory:{...journalInventory,observed_at:invObserved}};
 };
}
