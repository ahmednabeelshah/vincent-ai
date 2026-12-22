// Offline candidate patch; requires exact deployed OAuth baseline, never uploads.
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const file=process.argv[2];
let s=readFileSync(file,'utf8');
if(createHash('sha256').update(s).digest('hex')!=='5b11a62cbdad60cd5fb1deaa9afefc15e06c73df3bb94a9061cf75f034f80e27')throw Error('baseline mismatch');
function replace(a,b){if(s.split(a).length!==2)throw Error('ambiguous anchor');s=s.replace(a,()=>b);}
s="import {OPEN_CPU_SCOPE} from './opencode-cpu-admission.mjs';\n"+s;
replace("if(cfg.openCodeID&&(p.azp??p.client_id)===cfg.openCodeID&&scope!==SCOPE)return rejected('OPENCODE_SCOPE');","if(scope===OPEN_CPU_SCOPE&&(!cfg.openCodeID||(p.azp??p.client_id)!==cfg.openCodeID))return rejected('OPENCODE_CPU_CLIENT');\n      if(cfg.openCodeID&&(p.azp??p.client_id)===cfg.openCodeID&&![SCOPE,OPEN_CPU_SCOPE].includes(scope))return rejected('OPENCODE_SCOPE');");
replace('reviewedFactory=null}={})','reviewedFactory=null,openCPU=null}={})');
replace("if(m.method==='tools/list')return result(rid,{tools});\n   if(m.method!=='tools/call'||m.params?.name!=='vincent_general_connection_probe'","const cpuAuthorized=!!openCPU?.configured(env)&&await authenticate(req.headers.get('Authorization'),cfg,OPEN_CPU_SCOPE);\n   if(cpuAuthorized)tools.push({name:'vincent_opencode_cpu',description:'Prepare or submit the exact owner-pinned CPU workload, only after fresh safety checks.',inputSchema:{type:'object',properties:{action:{enum:['prepare','submit']},request_id:{type:'string',pattern:'^[a-f0-9]{32}$'}},required:['action','request_id'],additionalProperties:false}});\n   if(m.method==='tools/list')return result(rid,{tools});\n   if(m.method==='tools/call'&&m.params?.name==='vincent_opencode_cpu'){if(!cpuAuthorized)return result(rid,content({status:'DENIED'}));return result(rid,content(await openCPU.call(env,m.params.arguments,true)));}\n   if(m.method!=='tools/call'||m.params?.name!=='vincent_general_connection_probe'");
writeFileSync(file,s);
