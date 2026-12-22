// Byte-pinned delta to live Worker version 2fe4f709-c1e2-408f-a8dd-cd7130b43921.
// No other module or API policy is changed.
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
const sha=s=>createHash('sha256').update(s,'utf8').digest('hex');
export const baseline='d28b07b541bf7a96127a767b5040dfd82627d07911c23c3368cda881626ab34b';
export const expected='5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27';
export const changes=[
  [
    "  const ids=[env.AUTH0_CLIENT_ID,env.AUTH0_CLAUDE_CLIENT_ID].filter(Boolean);",
    "  const ids=[env.AUTH0_CLIENT_ID,env.AUTH0_CLAUDE_CLIENT_ID].filter(Boolean);\n  // Optional distinct public client; malformed or duplicate values never expand access.\n  const candidate=env.AUTH0_OPENCODE_CLIENT_ID;\n  const openCodeID=typeof candidate==='string'&&/^[A-Za-z0-9_-]{1,128}$/.test(candidate)&&!ids.includes(candidate)?candidate:null;"
  ],
  [
    "  return {resource,issuer,subject,ids};",
    "  return {resource,issuer,subject,ids:openCodeID?[...ids,openCodeID]:ids,openCodeID};"
  ],
  [
    "return rejected('CLIENT');",
    "return rejected('CLIENT');\n      if(cfg.openCodeID&&(p.azp??p.client_id)===cfg.openCodeID&&scope!==SCOPE)return rejected('OPENCODE_SCOPE');"
  ],
  [
    "  const opts={verifyExecuteScope:",
    "  // An authenticated OpenCode principal cannot reach any existing execution or export path.\n  let openCode=false;\n  if(cfg.openCodeID){try{const p=parse(req.headers.get('Authorization').slice(7).split('.')[1]);openCode=(p.azp??p.client_id)===cfg.openCodeID;}catch{return error(rid,-32600,'Invalid token');}}\n  if(openCode){\n   const tools=connectionProbe?[{name:'vincent_general_connection_probe',description:'Verify scoped Databricks OAuth and registered run read access; no compute.',inputSchema:{type:'object',properties:{},additionalProperties:false},annotations:{readOnlyHint:true}}]:[];\n   if(m.method==='tools/list')return result(rid,{tools});\n   if(m.method!=='tools/call'||m.params?.name!=='vincent_general_connection_probe'||!connectionProbe||!exact(m.params?.arguments??{},[]))return error(rid,-32602,'OpenCode read-only tool or arguments denied');\n   try{return result(rid,content(await connectionProbe(env)));}catch{return result(rid,{isError:true,content:[{type:'text',text:'Databricks connection probe failed'}]});}\n  }\n  const opts={verifyExecuteScope:"
  ]
];
export function patch(source){
 if(sha(source)!==baseline)throw Error('incorrect deployment baseline');
 for(const [before,after] of changes){if(source.split(before).length!==2)throw Error('nonunique anchor');source=source.replace(before,after);}
 if(sha(source)!==expected)throw Error('unexpected output');
 return source;
}
if(process.argv[2]&&process.argv[3])writeFileSync(process.argv[3],patch(readFileSync(process.argv[2],'utf8')));
