// Cloudflare Worker transport. Schema is generated from the canonical contract during deployment.
import schema from "./advisory-schema.mjs";
import { responseFor, negotiate } from "./advisory-core.mjs";
import { makeHandler } from "./advisory-http.mjs";
const handle = makeHandler({schema, responseFor, negotiate});
export default {
 async fetch(request, env) {
  try {
   const url = new URL(request.url);
   const out = await handle({path:url.pathname,query:url.search,method:request.method,headers:request.headers},env);
   const headers = new Headers(out.headers);
   headers.set("X-Content-Type-Options","nosniff");
   const body = out.body===null ? null : JSON.stringify(out.body);
   if(body!==null&&!headers.has("Content-Type"))headers.set("Content-Type","application/json; charset=utf-8");
   if(request.method==="HEAD"&&body!==null)headers.set("Content-Length",String(new TextEncoder().encode(body).byteLength));
   return new Response(request.method==="HEAD"||out.status===204||out.status===304?null:body,{status:out.status,headers});
  } catch {
   return new Response(request.method==="HEAD"?null:JSON.stringify({error:{code:"unavailable",message:"The advisory service is unavailable."}}),{status:503,headers:{"Cache-Control":"no-store","Content-Type":"application/json; charset=utf-8","X-Content-Type-Options":"nosniff"}});
  }
 }
};
