import test from 'node:test';
import assert from 'node:assert/strict';
import {GPU_SOURCE,CPU_SOURCE,STREAM_SOURCE,PLANS,verifiedGpu,submitPilot} from './glm5-frontier-pilot.mjs';
import {spawnSync} from 'node:child_process';
test('notebooks compile; bounded immutable transfer',()=>{
 for(const source of [GPU_SOURCE,CPU_SOURCE,STREAM_SOURCE]){
  const r=spawnSync('python3',['-c','import sys; compile(sys.stdin.read(),"<notebook>","exec")'],{input:source,encoding:'utf8'});
  assert.equal(r.status,0,r.stderr);
 }
 assert.equal(PLANS.gpu.timeout,300);assert.equal(PLANS.cpu.timeout,1200);
 assert.match(CPU_SOURCE,/LIMIT=8_000_000_000/);
 assert.match(CPU_SOURCE,/Durable shard readback mismatch/);
 assert.doesNotMatch(CPU_SOURCE,/snapshot_download|trust_remote_code|from_pretrained/);
});
test('GPU evidence strict and independent of caller authorization',async()=>{
 const good={result:'SUCCESS',report:{cuda_math_verified:true,gpu_volume_roundtrip:true,gpu_name:'NVIDIA RTX PRO 6000',vram_bytes:98000000000,marker:'gpu_'+'a'.repeat(32)+'.json',marker_sha256:'b'.repeat(64)}};
 assert.equal(verifiedGpu(good),true);
 for(const k of Object.keys(good.report)){const r={...good,report:{...good.report}};delete r.report[k];assert.equal(verifiedGpu(r),false,k);}
 assert.deepEqual(await submitPilot({env:{},kind:'gpu'}),{status:'HOLD_OWNER'});
});

test('shard benchmark is bounded and reports limitations',()=>{assert.equal(PLANS.stream.timeout,600);assert.match(STREAM_SOURCE,/1962582048/);assert.match(STREAM_SOURCE,/Shard checksum mismatch/);assert.match(STREAM_SOURCE,/simulated_per_row_symmetric_not_packed_kernel/);assert.match(STREAM_SOURCE,/full_model_feasibility_verified":False/);assert.doesNotMatch(STREAM_SOURCE,/urlopen|snapshot_download|from_pretrained/);});
