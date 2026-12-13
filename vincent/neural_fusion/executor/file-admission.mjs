const HEX = /^[a-f0-9]{64}$/;
const COMMIT = /^[a-f0-9]{40}$/;
const KINDS = Object.freeze({py:'python',ipynb:'notebook',json:'config',yaml:'config',yml:'config'});
const deny = message => { throw new Error(message); };
export const digestHex = async (algorithm, value) => Array.from(new Uint8Array(await crypto.subtle.digest(algorithm, typeof value==='string'?new TextEncoder().encode(value):value)), byte=>byte.toString(16).padStart(2,'0')).join('');
const decoder = new TextDecoder('utf-8', {fatal:true});
const repoName = /^[A-Za-z0-9_-]+\/[A-Za-z0-9_.-]+$/;
const segments = path => typeof path==='string' && path.length<=240 &&
  path.split('/').every(part=>/^[A-Za-z0-9_][A-Za-z0-9_.-]*$/.test(part));
const kindOf = path => KINDS[path.split('.').at(-1)];

function sourceAllowed(policy, source) {
  if(!repoName.test(source?.repository??'') || !COMMIT.test(source?.commit??'') ||
    !segments(source.path) || !kindOf(source.path) ||
    !policy.repositories?.[source.repository]?.some(root=>segments(root)&&source.path.startsWith(root+'/')))
    deny('Source outside authorized immutable repository scope');
}

function inspect(path, bytes) {
  const content = decoder.decode(bytes);
  if(content.includes('\0')) deny('Invalid text source');
  const kind = kindOf(path);
  if(kind==='notebook') {
    const notebook = JSON.parse(content);
    if(notebook?.nbformat!==4 || !Array.isArray(notebook.cells) || notebook.cells.length>256 ||
      !notebook.cells.some(cell=>cell?.cell_type==='code') || notebook.cells.some(cell=>
        !['code','markdown','raw'].includes(cell?.cell_type) ||
        !(typeof cell.source==='string'||(Array.isArray(cell.source)&&cell.source.every(line=>typeof line==='string'))) ||
        (cell.cell_type==='code'&&(!Array.isArray(cell.outputs)||cell.outputs.length))))
      deny('Unsupported notebook format or stored outputs');
  }
  if(path.endsWith('.json')) JSON.parse(content);
  return kind;
}

// Provider adapters may fetch via GitHub or an immutable Workspace export. They must
// return verified regular blobs from the exact requested commit, never resolve a branch again.
export async function reviewBundle({policy, entry, dependencies=[], readBlob}) {
  if(!Array.isArray(dependencies)||dependencies.length>31||typeof readBlob!=='function')deny('Dependency bound exceeded');
  sourceAllowed(policy,entry);
  const sources=[entry,...dependencies].map(source=>{
    sourceAllowed(policy,source);
    if(source.repository!==entry.repository || source.commit!==entry.commit)
      deny('Mixed source revisions are not supported');
    return {repository:source.repository,commit:source.commit,path:source.path};
  });
  if(new Set(sources.map(source=>source.path)).size!==sources.length)deny('Duplicate source path');
  let total=0;
  const files=[];
  for(const source of sources) {
    const blob=await readBlob(source);
    if(blob?.type!=='file'||blob.commit!==source.commit||!(blob.bytes instanceof Uint8Array)||
      !['100644','100755'].includes(blob.mode)||blob.bytes.byteLength>1024*1024)
      deny('Invalid immutable file response');
    total+=blob.bytes.byteLength;
    if(total>4*1024*1024)deny('Bundle size exceeded');
    files.push({...source,kind:inspect(source.path,blob.bytes),sha256:await digestHex('SHA-256',blob.bytes)});
  }
  const ordered=[files[0],...files.slice(1).sort((a,b)=>a.path<b.path?-1:1)];
  return Object.freeze({files:Object.freeze(ordered.map(Object.freeze)),digest:await digestHex('SHA-256',JSON.stringify(ordered))});
}

// The trusted policy pins reviewed executable and dependency bytes. The readiness
// adapter supplies server-side observations, never values from MCP request arguments.
export async function admitBundle({policy,bundle,request,readiness,ownerAuthorized}) {
  if(ownerAuthorized!==true||!HEX.test(bundle?.digest??'')||
    await digestHex('SHA-256',JSON.stringify(bundle.files))!==bundle.digest)deny('Missing owner or source verification');
  const approval=policy.approvals?.find(a=>a.digest===bundle.digest&&a.operation===request.operation&&a.platform===request.platform);
  if(!approval||!['validate','train','resume'].includes(request.operation)||
    !['cpu','a10g','rtx6000'].includes(request.platform)||bundle.files[0].kind==='config'||
    !Number.isSafeInteger(request.timeoutSeconds)||request.timeoutSeconds<60||
    request.timeoutSeconds>Math.min(approval.maxSeconds,14400))deny('Request exceeds standing approval');
  if(readiness?.platform!==request.platform||readiness.resourceVerified!==true||
    readiness.runnerVerified!==true||
    readiness.storageVerified!==true||readiness.sharedLeaseVerified!==true)deny('Live readiness evidence missing');
  if(readiness.zeroCostVerified!==true) {
    const budget=approval.maxCostMicros;
    const rate=readiness.maxRateMicrosPerHour;
    if(approval.paidCompute!==true||readiness.paidBudgetEnforced!==true||
      approval.currency!==readiness.currency||
      !/^[A-Z]{3}$/.test(approval.currency??'')||
      !Number.isSafeInteger(budget)||budget<=0||
      !Number.isSafeInteger(rate)||rate<=0||
      BigInt(rate)*BigInt(request.timeoutSeconds)>BigInt(budget)*3600n)
      deny('Paid compute budget not verified');
  }
  if(request.operation==='resume'&&(!HEX.test(approval.checkpointDigest??'')||
    readiness.checkpointDigest!==approval.checkpointDigest))deny('Checkpoint identity mismatch');
  return Object.freeze({bundleDigest:bundle.digest,entry:bundle.files[0],operation:request.operation,
    platform:request.platform,timeoutSeconds:request.timeoutSeconds,checkpointDigest:approval.checkpointDigest??null});
}
