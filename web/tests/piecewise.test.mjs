import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {predictStates,piecewiseFeatures} from '../model.js';

const model=JSON.parse(await readFile(new URL('../data/model.json',import.meta.url),'utf8'));
const available=model.kind==='piecewise_risk_net_v1';
test('deployed competing-risk ensemble matches exported Python probabilities', {skip:!available}, async()=>{
 const reference=JSON.parse(await readFile(new URL('./piecewise-reference.json',import.meta.url),'utf8'));
 assert.equal(reference.provenance.fully_synthetic_inputs,true);
 assert.equal(reference.provenance.source_records_used,0);
 assert.equal(model.research_only,true);
 assert.equal(model.label_source,'final_state_update_time_proxy');
 assert.equal(model.ensemble_rule,'arithmetic_mean_of_joint_probabilities');
 assert.equal(reference.inputs.length,20);
 let maximum=0;
 reference.inputs.forEach((row,i)=>{
  const vector=piecewiseFeatures(row,model);
  assert.equal(vector.length,model.members[0].layers[0].weight[0].length);
  const actual=predictStates(row,model,reference.horizons);
  actual.forEach((states,j)=>{
   assert.ok(Math.abs(states.reduce((s,x)=>s+x,0)-1)<1e-10);
   states.forEach((value,k)=>{
    maximum=Math.max(maximum,Math.abs(value-reference.probabilities[i][j][k]));
    assert.ok(Number.isFinite(value)&&value>=0&&value<=1);
    if(j){assert.ok(k===0?value<=actual[j-1][k]:value>=actual[j-1][k]);}
   });
  });
 });
 assert.ok(maximum<2e-6,`maximum JavaScript/Python absolute difference: ${maximum}`);
});
