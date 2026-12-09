// Cloudflare-compatible advisory contract core. Reuses the canonical JSON Schema.
export function matchesSchema(value,s,root,depth=0){
 if(depth>32||!s||typeof s!=="object"||Array.isArray(s))return false;
 const supported=new Set(["$schema","$id","title","description","type","additionalProperties","required","properties","const","$ref","minimum","maximum","pattern","maxItems","items","maxLength","$defs","enum"]);
 if(Object.keys(s).some(k=>!supported.has(k)))return false;
 if(s.$ref!==undefined){if(!/^#\/\$defs\/[A-Za-z0-9_-]+$/.test(s.$ref))return false;const k=s.$ref.split("/").pop();if(!Object.hasOwn(root.$defs||{},k)||!matchesSchema(value,root.$defs[k],root,depth+1))return false;}
 if(Object.hasOwn(s,"const")&&value!==s.const)return false;
 if(s.enum&&!s.enum.includes(value))return false;
 const object=value!==null&&typeof value==="object"&&!Array.isArray(value);
 const type=t=>t==="null"?value===null:t==="array"?Array.isArray(value):t==="object"?object:t==="integer"?Number.isSafeInteger(value):t==="number"?typeof value==="number"&&Number.isFinite(value):["string","boolean"].includes(t)&&typeof value===t;
 if(s.type&&!(Array.isArray(s.type)?s.type:[s.type]).some(type))return false;
 if(typeof value==="number"&&((s.minimum!==undefined&&value<s.minimum)||(s.maximum!==undefined&&value>s.maximum)))return false;
 if(typeof value==="string"&&((s.maxLength!==undefined&&Array.from(value).length>s.maxLength)||(s.pattern!==undefined&&!new RegExp(s.pattern,"u").test(value))))return false;
 if(Array.isArray(value)){if(s.maxItems!==undefined&&value.length>s.maxItems)return false;if(s.items&&!value.every(v=>matchesSchema(v,s.items,root,depth+1)))return false;}
 if(object){if(s.required?.some(k=>!Object.hasOwn(value,k)))return false;for(const [k,v] of Object.entries(value)){if(Object.hasOwn(s.properties||{},k)){if(!matchesSchema(v,s.properties[k],root,depth+1))return false;}else if(s.additionalProperties===false)return false;else if(typeof s.additionalProperties==="object"&&!matchesSchema(v,s.additionalProperties,root,depth+1))return false;}}
 return true;
}

export function safeBoundary(value,depth=0){
 if(depth>32)return false;
 if(value===null||typeof value!=="object")return typeof value!=="string"||!/(?:u_[a-f0-9]{16}|anon-[a-f0-9]{12})/i.test(value);
 if(Array.isArray(value))return value.every(v=>safeBoundary(v,depth+1));
 const forbidden=new Set(["order","orders","quantity","qty","size","leverage","place_order","execute","set_params","new_params","firebase_uid","email","token","secret","api_key","__proto__","constructor","prototype"]);
 return Object.entries(value).every(([k,v])=>!forbidden.has(k.toLowerCase())&&!/(?:u_[a-f0-9]{16}|anon-[a-f0-9]{12})/i.test(k)&&safeBoundary(v,depth+1));
}

export function etagMatches(header,etag){
 if(typeof header!=="string"||header.length>2048)return false;
 const parts=header.split(",");if(parts.length>32)return false;
 return parts.some(x=>{x=x.trim();return x==="*"||x===etag||x===`"${etag}"`||x===`W/"${etag}"`;});
}

export function responseFor(payload,schema,now,ifNoneMatch,expirySeconds=259200){
 const error=(code,message)=>({status:503,headers:{"Cache-Control":"no-store"},body:{error:{code,message}}});
 if(!Number.isSafeInteger(now)||!Number.isSafeInteger(expirySeconds)||expirySeconds<900||expirySeconds>2592000)return error("not_configured","Invalid server configuration.");
 if(!payload)return error("no_report_available","No advisory report is available yet.");
 if(!matchesSchema(payload,schema,schema)||!safeBoundary(payload))return error("payload_invalid","The advisory payload failed validation.");
 const m=payload.meta;
 if(m.boundary!=="advisory_only"||Object.values(m.capabilities).some(v=>v!==false)||m.stale_after_ms!==m.as_of_ms+900000||m.max_age_s>300)return error("payload_invalid","The advisory boundary or freshness policy is invalid.");
 if(m.as_of_ms>now+300000)return error("report_invalid","The advisory report is dated in the future.");
 if(now-m.as_of_ms>expirySeconds*1000)return error("report_expired","The latest advisory report is too old to serve.");
 const stale=now>m.stale_after_ms;
 const headers={"ETag":`W/"${m.etag}"`,"Cache-Control":`private, max-age=${stale?0:m.max_age_s}`,"X-Vincent-Contract":"vincent.rupaiyya.advisory/v1","X-Vincent-Stale":stale?"1":"0","Vary":"Authorization, Accept, X-Vincent-Contract"};
 if(!stale&&etagMatches(ifNoneMatch,m.etag))return {status:304,headers,body:null};
 return {status:200,headers,body:{...payload,meta:{...m,stale,served_at_ms:now,age_ms:Math.max(0,now-m.as_of_ms)}}};
}

export function negotiate(accept,contract){
 if(contract!=null){const m=/^(?:vincent\.rupaiyya\.advisory\/)?v?([0-9]{1,3})(?:\.[0-9]{1,3})?$/.exec(contract.trim());if(!m)return {status:400,code:"invalid_contract_header"};if(Number(m[1])!==1)return {status:406,code:"unsupported_contract"};}
 if(!accept?.trim())return {status:200,type:"application/json"};
 let json=false,vendor=false,other=false;
 for(const part of accept.slice(0,1024).split(",").slice(0,32)){const [raw,...params]=part.split(";");const type=raw.trim().toLowerCase(),p=Object.create(null);for(const item of params){const i=item.indexOf("=");if(i>=0)p[item.slice(0,i).trim().toLowerCase()]=item.slice(i+1).trim().replace(/^"|"$/g,"");}const q=Number(p.q??"1");if(!Number.isFinite(q)||q<=0)continue;if(["*/*","application/*","application/json"].includes(type))json=true;const m=/^application\/vnd\.vincent\.rupaiyya\.advisory(?:\.v([0-9]{1,3}))?\+json$/.exec(type);if(m){if(String(m[1]||p.v||p.version||"1").replace(/^v/,"")==="1")vendor=true;else other=true;}}
 return json?{status:200,type:"application/json"}:vendor?{status:200,type:"application/vnd.vincent.rupaiyya.advisory.v1+json"}:{status:406,code:other?"unsupported_contract":"not_acceptable"};
}
