import {test} from 'node:test';
import assert from 'node:assert/strict';
import {isTransientReadFailure,pollExistingRun} from './poll-reliability.mjs';
function harness(){
 const delays=[];
 return {delays,step:{do:async (_name,_opts,fn)=>fn(),sleep:async(_name,delay)=>{delays.push(delay);}}};
}
test('temporary transport errors recover, without submission',async()=>{
 const {step,delays}=harness();let calls=0;
 const res=await pollExistingRun(step,async()=>{
  calls++;
  if(calls<=2)throw Error('Databricks OAuth transport failed');
  return {state:'TERMINATED',result:'SUCCESS'};
 },{prefix:'test',polls:5});
 assert.equal(calls,3);assert.deepEqual(delays,['5 seconds','10 seconds']);
 assert.equal(res.monitor,'COMPLETE');assert.equal(res.status.result,'SUCCESS');
});
test('authorization and identity failures are not retried',async()=>{
 for(const message of ['GPU policy denied','Databricks OAuth HTTP 403','A10 recovery identity mismatch']){
  assert.equal(isTransientReadFailure(Error(message)),false);
  const {step,delays}=harness();let calls=0;
  await assert.rejects(pollExistingRun(step,async()=>{calls++;throw Error(message);},{prefix:'test',polls:5}));
  assert.equal(calls,1);assert.equal(delays.length,0);
 }
});
test('persistent transport failure is not reported as a failed GPU run',async()=>{
 const {step}=harness();let calls=0;
 const res=await pollExistingRun(step,async()=>{if(++calls===1)return {state:'RUNNING'};throw Error('Databricks OAuth transport failed');},{prefix:'test',polls:6,maxConsecutiveFailures:2});
 assert.equal(res.monitor,'TRANSPORT_UNAVAILABLE');assert.equal(res.status.state,'RUNNING');assert.equal(calls,3);
});
