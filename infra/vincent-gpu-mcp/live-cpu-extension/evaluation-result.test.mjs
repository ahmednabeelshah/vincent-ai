import test from 'node:test';
import assert from 'node:assert/strict';
import {evaluationReport} from './evaluation-plan.mjs';
test('terminal report exposes metrics and withholds raw replies and secrets',()=>{
 const r=evaluationReport({notebook_output:{result:JSON.stringify({verdict:'GATE_EVALUATED',quality_gate:{status:'ran',result:{promotable:false,accuracy:0.45,raw:'secret',replies:['private']}},stages:{evaluation_progress:{'base_replies.jsonl':480}}})}});
 assert.equal(r.verdict,'GATE_EVALUATED');
 assert.deepEqual(r.quality_gate.result,{promotable:false,accuracy:0.45});
 assert.equal(r.progress['base_replies.jsonl'],480);
 assert.deepEqual(evaluationReport({notebook_output:{truncated:true,result:'test'}}),{status:'TRUNCATED'});
});
