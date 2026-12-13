import assert from 'node:assert/strict';
import test from 'node:test';
import {createTrustedReadiness} from './trusted-readiness.mjs';
const registration={account:'secondary',workspace:'w',volume:'/Volumes/a/b/v',jobId:10,runner:'r',minFreeBytes:100};
const scope={account:'secondary',workspace:'w',volume:registration.volume,observedAt:1000};
const provider={
 storage:async()=>({...scope,runner:'r',readbackVerified:true,capacitySource:'provider-quota',availableBytes:100}),
 jobPermission:async()=>({...scope,jobId:10,runner:'r',canRun:true,runAsVerified:true}),
 compute:async()=>({...scope,platform:'rtx6000',available:true,noFallback:true}),
 inventory:async()=>({workspace:'w',observedAt:1000,account:'secondary',project:'vincent',complete:true,unresolved_submission:false,unresolved_cancellation:false,runs:[],sharedLeaseVerified:true})
};
test('binds readiness evidence to runner, workspace, capacity and exact GPU',async()=>{
 const call=async overrides=>createTrustedReadiness({provider:{...provider,...overrides},clock:()=>1000})(registration,{platform:'rtx6000'});
 const good=await call();
 assert.equal(good.storageVerified,true);
 assert.equal(good.runnerVerified,true);
 assert.equal(good.resourceVerified,true);
 assert.equal(good.inventory.observed_at,1000);
 const mountOnly=await call({storage:async()=>({...await provider.storage(),capacitySource:'mount-statvfs'})});
 assert.equal(mountOnly.storageVerified,false);
 const wrongRunner=await call({jobPermission:async()=>({...await provider.jobPermission(),runner:'unrelated'})});
 assert.equal(wrongRunner.runnerVerified,false);
 await assert.rejects(()=>call({compute:async()=>({...await provider.compute(),observedAt:879})}),/Stale/);
});
