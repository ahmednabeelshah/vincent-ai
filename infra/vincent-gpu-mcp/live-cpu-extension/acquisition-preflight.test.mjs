import test from 'node:test';
import assert from 'node:assert/strict';
import {acquisitionPreflight as check} from './acquisition-preflight.mjs';
const ready={files:[{path:'model-00001.safetensors',bytes:5360000000}],freeBytes:12000000000,creditVerified:true,sharedStorageVerified:true,connectivityVerified:true,activeCount:0};
test('bounded shard with verified evidence',()=>assert.equal(check(ready).ready,true));
test('no evidence means hold',()=>assert.equal(check().ready,false));
for(const key of ['creditVerified','sharedStorageVerified','connectivityVerified'])test('unknown '+key,()=>assert.equal(check({...ready,[key]:undefined}).ready,false));
test('active or unknown jobs hold',()=>{for(const n of [1,null,undefined])assert.equal(check({...ready,activeCount:n}).ready,false);});
test('storage margin',()=>assert.equal(check({...ready,freeBytes:10000000000}).ready,false));
test('duplicate paths and oversized batch',()=>{assert.equal(check({...ready,files:[...ready.files,...ready.files]}).ready,false);assert.equal(check({...ready,files:[{path:'large',bytes:10000000001}]}).ready,false);});
test('reject traversal and invalid sizes',()=>{for(const path of ['../a','/a','a\\b'])assert.equal(check({...ready,files:[{path,bytes:1}]}).ready,false);assert.equal(check({...ready,files:[{path:'a',bytes:NaN}]}).ready,false);});

import {GLM5,glmMetadata,probeGlmMetadata} from './acquisition-preflight.mjs';
const metadata={sha:GLM5.revision,private:false,gated:false,cardData:{license:'mit'},siblings:[{rfilename:'config.json',size:100,blobId:'a'.repeat(40)},{rfilename:'a.safetensors',size:5360000000,lfs:{sha256:'b'.repeat(64)}},{rfilename:'b.safetensors',size:5360000000,lfs:{sha256:'c'.repeat(64)}}]};
test('pinned model partitions without exceeding cap',()=>{const x=glmMetadata(metadata);assert.equal(x.batches.length,2);assert.equal(x.totalBytes,10720000100);});
test('reject identity, gating, license and unsafe paths',()=>{for(const changes of [{sha:'other'},{gated:true},{cardData:{license:'other'}},{siblings:[...metadata.siblings,{rfilename:'../escape',size:1,blobId:'a'.repeat(40)}]}])assert.throws(()=>glmMetadata({...metadata,...changes}));});
test('worker HF evidence does not establish Databricks egress',async()=>{const x=await probeGlmMetadata(async()=>({ok:true,body:null}),async()=>JSON.stringify(metadata));assert.equal(x.status,'METADATA_VERIFIED');assert.equal(x.databricks_egress_verified,false);});
test('HF failure holds',async()=>assert.equal((await probeGlmMetadata(async()=>{throw Error('network');},async()=>'' )).status,'HOLD_HF_METADATA'));

import {probeVolumeDirectory,inspectVolume,ACQUISITION_DIRECTORY} from './acquisition-preflight.mjs';
test('directory HEAD only, visibility does not establish capacity or write access',async()=>{const x=await probeVolumeDirectory(async(url,req)=>{assert.equal(url,'https://example.invalid/api/2.0/fs/directories'+ACQUISITION_DIRECTORY);assert.equal(req.method,'HEAD');assert.equal(req.redirect,'error');return {ok:true,status:200,body:null};},'https://example.invalid','test');assert.equal(x.directory_readable,true);assert.equal(x.capacity_verified,false);assert.equal(x.write_verified,false);assert.equal(x.compute_mount_verified,false);});
test('directory access denied and unavailable fail closed',async()=>{const denied=await probeVolumeDirectory(async()=>({ok:false,status:403}), 'https://example.invalid','test');assert.equal(denied.status,'ACCESS_DENIED');assert.equal(denied.directory_readable,false);assert.equal((await inspectVolume({})).status,'UNAVAILABLE');});
