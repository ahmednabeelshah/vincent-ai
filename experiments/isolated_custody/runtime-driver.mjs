// Test-only RPC driver. Never referenced by wrangler or deployed.
export {Custody} from "./worker.mjs";
export default {async fetch(request,env){
 try{
   const envelope=await request.json();
   const stub=env.CUSTODY.getByName("native-v9b");
   const result=envelope.body.action==="recover"?await stub.recover(envelope):envelope.body.action==="inspect"?await stub.inspect(envelope):await stub.apply(envelope);
   return Response.json(result);
 }catch(e){return Response.json({error:e.message},{status:409});}
}};
