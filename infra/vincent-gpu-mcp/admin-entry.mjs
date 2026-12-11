import { WorkflowEntrypoint } from 'cloudflare:workers';
import worker from './worker.mjs';
import { probe, recoveryProbe } from './admin-probe.mjs';
export class VincentReadOnlyProbe extends WorkflowEntrypoint {
 async run(event,step){
  const readiness=await step.do('read two pinned GPU run states',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>probe(this.env));
  const recovery=await step.do('read two owner-approved training run states',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>recoveryProbe(this.env));
  return {...readiness,recovery};
 }
}
export default worker;
