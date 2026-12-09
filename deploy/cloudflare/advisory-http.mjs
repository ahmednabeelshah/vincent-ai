// HTTP policy for the read-only Vincent advisory endpoint.
export async function readLatest(kv,limit=262144){
 const stream=await kv.get("latest.json",{type:"stream"});if(stream===null)return null;
 const reader=stream.getReader(),parts=[];let size=0;
 try{while(true){const {done,value}=await reader.read();if(done)break;if(!(value instanceof Uint8Array)||size+value.byteLength>limit)throw Error("report size");size+=value.byteLength;parts.push(value);}}
 finally{await reader.cancel().catch(()=>{});reader.releaseLock();}
 const data=new Uint8Array(size);let i=0;for(const p of parts){data.set(p,i);i+=p.byteLength;}return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(data));
}

export async function tokenMatches(token,expected){
 const hash=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(token));
 const wanted=Uint8Array.from(expected.match(/../g),x=>parseInt(x,16));
 return crypto.subtle.timingSafeEqual(hash,wanted);
}

export function makeHandler({schema,responseFor,negotiate,readReport=readLatest,authenticate=tokenMatches,now=Date.now}){
 const contract="vincent.rupaiyya.advisory/v1",vary="Authorization, Accept, X-Vincent-Contract",allow="GET, HEAD, OPTIONS";
 const error=(status,code,message,headers={})=>({status,headers:{"Cache-Control":"no-store","Vary":vary,"X-Vincent-Contract":contract,...headers},body:{error:{code,message}}});
 return async function handle(req,env){
  try{
   const configured=/^[a-fA-F0-9]{64}$/.test(env.VINCENT_APP_TOKEN_SHA256||"")&&typeof env.ADVISORY_REPORT?.get==="function"&&typeof env.AUTH_RATE?.limit==="function"&&typeof env.FAIL_RATE?.limit==="function";
   if(req.path==="/health"&&req.method==="GET")return {status:configured?200:503,headers:{"Cache-Control":"no-store"},body:{service:"vincent-advisory-staging",mode:"read_only",auth_configured:configured}};
   if(req.path!=="/v1/rupaiyya/advisory")return error(404,"not_found","Not found.");
   if(req.headers.has("origin"))return error(403,"browser_origin_not_allowed","This endpoint is not available to browsers.");
   if(req.method==="OPTIONS")return {status:204,headers:{Allow:allow,"Cache-Control":"no-store"},body:null};
   if(!["GET","HEAD"].includes(req.method))return error(405,"method_not_allowed","This endpoint is read-only.",{Allow:allow});
   if(req.query)return error(400,"query_not_supported","This endpoint takes no query parameters.");
   if(!configured)return error(503,"not_configured","The advisory endpoint is not configured on this server.");
   const ip=req.headers.get("cf-connecting-ip")||"unknown";
   const raw=req.headers.get("authorization")||"",m=/^Bearer ([A-Za-z0-9_-]{43,128})$/i.exec(raw);
   if(!m||!await authenticate(m[1],env.VINCENT_APP_TOKEN_SHA256)){
    const hit=await env.FAIL_RATE.limit({key:ip});if(hit.success!==true)return error(429,"too_many_failed_attempts","Too many failed authentication attempts.",{"Retry-After":"60"});
    return error(401,"unauthorized","A valid bearer token is required.",{"WWW-Authenticate":'Bearer realm="vincent-advisory"'});
   }
   const hit=await env.AUTH_RATE.limit({key:ip});if(hit.success!==true)return error(429,"rate_limited","Too many requests.",{"Retry-After":"60"});
   const n=negotiate(req.headers.get("accept"),req.headers.get("x-vincent-contract"));if(n.status!==200)return error(n.status,n.code,"Only advisory contract v1 and supported JSON media types are available.");
   let expiry=259200;const rawExpiry=env.VINCENT_ADVISORY_EXPIRE_S;
   if(rawExpiry!==undefined){if(!/^\d{1,9}$/.test(rawExpiry))return error(503,"not_configured","Invalid report expiry configuration.");expiry=Math.max(900,Math.min(2592000,Number(rawExpiry)));}
   let payload;try{payload=await readReport(env.ADVISORY_REPORT);}catch{return error(503,"report_corrupt","The advisory report could not be read.");}
   const out=responseFor(payload,schema,now(),req.headers.get("if-none-match"),expiry);
   return {...out,headers:{"Vary":vary,"X-Vincent-Contract":contract,...out.headers,"Content-Type":(out.status===200?n.type:"application/json")+"; charset=utf-8"}};
  }catch{return error(503,"unavailable","The advisory service is unavailable.");}
 };
}
