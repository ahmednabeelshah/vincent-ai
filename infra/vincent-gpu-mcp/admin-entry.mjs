import { WorkflowEntrypoint } from 'cloudflare:workers';
import worker from './worker.mjs';
import { probe } from './admin-probe.mjs';
export class VincentReadOnlyProbe extends WorkflowEntrypoint {
 async run(event,step){
  return await step.do('read two pinned GPU run states',{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>probe(this.env));
 }
}
export default worker;
