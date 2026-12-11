// Read-only monitor resilience. Never retries a submit operation, authorization
// failure, identity mismatch, or unknown error.
const TRANSIENT = new Set([
  'Databricks OAuth transport failed',
  'Databricks transport ambiguous; reconcile before retry',
  'Databricks OAuth HTTP 429',
  'Databricks OAuth HTTP 502',
  'Databricks OAuth HTTP 503',
  'Databricks OAuth HTTP 504',
]);
export function isTransientReadFailure(error) {
  return TRANSIENT.has(error?.message);
}
export async function pollExistingRun(step, read, {prefix, polls=370, maxConsecutiveFailures=12}){
  let failures=0, lastStatus=null;
  for(let i=0;i<polls;i++){
    // Classify inside the step: only retry known transport faults; auth errors
    // are returned as fatal markers and thrown outside the retry boundary.
    const result=await step.do(prefix+' read '+i,{retries:{limit:0,delay:'1 second'},timeout:'2 minutes'},async()=>{
      try{return {kind:'status',status:await read()};}
      catch(error){
        return isTransientReadFailure(error)?{kind:'transient'}:{kind:'fatal'};
      }
    });
    if(result.kind==='fatal')throw Error('Read-only monitoring stopped: non-transient access or response failure');
    if(result.kind==='status'){
      failures=0;lastStatus=result.status;
      if(['TERMINATED','SKIPPED','INTERNAL_ERROR'].includes(lastStatus.state))return {status:lastStatus,monitor:'COMPLETE'};
    }else if(++failures>=maxConsecutiveFailures){
      return {status:lastStatus,monitor:'TRANSPORT_UNAVAILABLE',consecutive_failures:failures};
    }
    const delay=failures?Math.min(120,5*2**(failures-1)):120;
    await step.sleep(prefix+' sleep '+i,delay+' seconds');
  }
  return {status:lastStatus,monitor:'POLL_WINDOW_EXHAUSTED'};
}
