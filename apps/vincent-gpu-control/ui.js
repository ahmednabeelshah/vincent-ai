"use strict";
const status=document.getElementById("status"), runs=document.getElementById("runs"), output=document.getElementById("report"), start=document.getElementById("launch");
let busy=false;
async function read(path,options){const r=await fetch(path,{cache:"no-store",...options});const data=await r.json();if(!r.ok)throw new Error(data.error||"Request unavailable");return data;}
async function inspect(id){try{output.textContent=JSON.stringify(await read("/api/runs/"+id),null,2);}catch(e){output.textContent=e.message;}}
async function refresh(){
  start.disabled=true;
  try{
    const d=await read("/api/status");
    status.textContent="Job "+d.job_id+" • "+(d.launch_policy_valid?"Policy verified":"Read-only / launch locked")+"\nSettings SHA-256: "+d.settings_sha256;
    runs.replaceChildren();
    for(const row of d.runs){const b=document.createElement("button");b.className="run";b.textContent=row.run_id+" · "+row.state+(row.result?" · "+row.result:"");b.addEventListener("click",()=>inspect(row.run_id));runs.append(b);}
    if(!d.runs.length)runs.textContent="No visible runs.";
    start.disabled=busy||!d.launch_policy_valid||d.runs.some(r=>["RUNNING","PENDING","QUEUED","TERMINATING","BLOCKED","WAITING_FOR_RETRY"].includes(r.state));
  }catch(e){status.textContent=e.message;}
}
document.getElementById("refresh").addEventListener("click",refresh);
start.addEventListener("click",async()=>{
 if(busy||!confirm("Submit the single administrator-approved GPU job?"))return;
 busy=true;start.disabled=true;
 try{const d=await read("/api/launch",{method:"POST",headers:{"Content-Type":"application/json","X-Vincent-Action":"launch-reviewed-job"},body:JSON.stringify({confirm:true})});output.textContent=JSON.stringify(d,null,2);}
 catch(e){output.textContent=e.message;}
 finally{busy=false;await refresh();}
});
refresh();setInterval(refresh,30000);
