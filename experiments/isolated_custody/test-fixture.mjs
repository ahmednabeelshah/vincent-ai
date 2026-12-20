import {canonical,authority} from "./protocol.mjs";
import {randomBytes} from "node:crypto";
export const hash=x=>x.repeat(64);
export const nonce=()=>randomBytes(32).toString("hex");
export const sec=()=>Math.floor(Date.now()/1000);
const enc=new TextEncoder(), hex=b=>Buffer.from(b).toString("hex");
export async function fixture(now=sec()){
 const roles=["root","provider","owner","evaluator","receipt"],pairs={},keys={};
 for(const role of roles){
   pairs[role]=await crypto.subtle.generateKey("Ed25519",true,["sign","verify"]);
   if(role!=="root")keys[role]=hex(await crypto.subtle.exportKey("raw",pairs[role].publicKey));
 }
 const certBody={schema:"vincent-custody-authority-v1",namespace:"native-v9b",epoch:1,issued_at:now-1,expires_at:now+600,keys};
 const cert={...certBody,signature:hex(await crypto.subtle.sign("Ed25519",pairs.root.privateKey,enc.encode("vincent-custody-authority-v1\0"+canonical(certBody))))};
 const root=hex(await crypto.subtle.exportKey("raw",pairs.root.publicKey));
 const env={ROOT_PUBLIC_KEY:root,AUTHORITY_CERTIFICATE:JSON.stringify(cert),RECEIPT_PRIVATE_PKCS8:hex(await crypto.subtle.exportKey("pkcs8",pairs.receipt.privateKey))};
 const a=await authority(cert,root,now);
 const body=(action,extra={},t=sec(),ttl=30)=>({schema:"vincent-fence-request-v1",namespace:"native-v9b",authority_id:a.id,nonce:nonce(),issued_at:t,expires_at:t+ttl,action,...extra});
 const sign=async b=>{
   const signatures={};
   for(const role of ["acquire","commit"].includes(b.action)?["provider","owner","evaluator"]:["provider"])
    signatures[role]=hex(await crypto.subtle.sign("Ed25519",pairs[role].privateKey,enc.encode("vincent-fence-request-v1\0"+canonical(b))));
   return {body:b,signatures};
 };
 return {env,root,cert,body,sign,pairs};
}
