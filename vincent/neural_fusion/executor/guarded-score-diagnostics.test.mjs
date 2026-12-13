import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {diagnoseGuardedScores} from './guarded-score-diagnostics.mjs';
const journals={};
for(const arm of ['base','candidate']) {
 const lines=[JSON.stringify({type:'meta'})];
 for(let i=0;i<480;i++)lines.push(JSON.stringify({type:'result',item:String(i),item_sha256:i.toString(16).padStart(64,'0'),
  family:i<60?'funding':i<120?'risk':'other',correct:arm==='base'||i%60!==0,error_class:'sign'}));
 journals[arm+'/journal.jsonl']=lines.join('\n')+'\n';
}
const manifest={source_run:796271048415010,checkpoint_step:900,files:Object.fromEntries(Object.entries(journals).map(([path,s])=>[path,createHash('sha256').update(s).digest('hex')]))};
test('reports only aggregate error classes from hashed, paired immutable journals',async()=>{
 const evidence=await diagnoseGuardedScores({manifest,read:async path=>journals[path]});
 assert.equal(evidence.paired_rows,480);
 assert.deepEqual(evidence.guarded.funding.lost_error_classes,{sign:1});
 assert.equal(evidence.guarded.risk.retained,59);
 assert.equal(Object.hasOwn(evidence,'item'),false);
 await assert.rejects(()=>diagnoseGuardedScores({manifest,read:async path=>journals[path]+' '}),/digest/);
});
