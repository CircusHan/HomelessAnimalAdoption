import test from 'node:test';
import assert from 'node:assert/strict';
import {normalizePlan,planKey,missingInformation,reviewRows,reviewCSV,predictStates,piecewiseFeatures} from '../model.js';

const rows=[
 {id:'A',animal_type:'개',breed:'믹스',intake_time:'2025-01-01',sido:'서울',age_years:'',weight_kg:'',sex:'Q',neuter:'U',care_name:'보호소'},
 {id:'B',animal_type:'고양이',breed:'한국 고양이',intake_time:'2025-02-01',sido:'경기',age_years:2,weight_kg:4,sex:'F',neuter:'Y',care_name:'보호소'},
];
test('plans preserve sample/upload namespaces and migrate old records without claiming completion',()=>{
 assert.equal(planKey(rows[0]),'sample:A');
 assert.equal(planKey({...rows[0],imported:true}),'upload:A');
 assert.equal(normalizePlan('지원 완료').status,'검토 중');
 assert.equal(normalizePlan('홍보 준비').action,'홍보 자료 준비');
 assert.equal(normalizePlan({verifiedCurrent:'true'}).verifiedCurrent,false);
 assert.equal(normalizePlan({owner:'x'.repeat(60)}).owner.length,40);
});
test('daily review selection, missing info, responsible person and status filter independently of model scores',()=>{
 const plans={'sample:A':{reviewDate:'2026-12-20',owner:'홍보 A',status:'검토 중'},'sample:B':{reviewDate:'2026-12-19',status:'완료'}};
 assert.deepEqual(missingInformation(rows[0]),['나이','체중','성별','중성화']);
 assert.deepEqual(reviewRows(rows,plans,{scope:'today',date:'2026-12-20'}).map(r=>r.id),['A']);
 assert.equal(reviewRows(rows,plans,{scope:'today',date:'2026-12-21'}).length,0);
 assert.equal(reviewRows(rows,plans,{species:'고양이',scope:'missing'}).length,0);
 assert.deepEqual(reviewRows(rows,plans,{query:'홍보 A',status:'검토 중'}).map(r=>r.id),['A']);
 assert.equal(rows[0].id,'A');
});
test('CSV carries follow-up facts and protects text formulas including notes',()=>{
 const plans={'sample:A':{owner:'=2+2',note:'확인, 예정\n다음 단계',status:'검토 중',reviewDate:'2026-12-20',dueDate:'2026-12-22',verifiedCurrent:true}};
 const csv=reviewCSV([rows[0]],plans,'2026-12-20');
 assert.ok(csv.startsWith('\uFEFF'));
 assert.ok(csv.includes('"\'=2+2"'));
 assert.ok(csv.includes('"확인, 예정\n다음 단계"'));
 assert.ok(csv.includes('"확인함"'));
 assert.ok(!csv.includes('위험'));
});
const toy={kind:'piecewise_risk_net_v1',edges:[0,1,3],zero_padding:0,feature_state:{median:[1,1,0,0,0,0],mean:[0,0,0,0,0,0],scale:[1,1,1,1,1,1],categories:Object.fromEntries(['animal_type','breed','color','sex','neuter','sido'].map(k=>[k,[]]))},members:[{layers:[{weight:Array.from({length:12},()=>Array(24).fill(0)),bias:Array(12).fill(-4),activation:'softplus'}],calibration_factors:Array(6).fill(1)}]};
test('competing risks retain mass, monotonic CIF and missing-value masks',()=>{
 const row={...rows[0],under_60d:0};
 const vec=piecewiseFeatures(row,toy);
 assert.equal(vec[6],1);assert.equal(vec[7],1);
 const probs=predictStates(row,toy,[0,1,3]);
 assert.deepEqual(probs[0],[1,0,0,0,0,0,0]);
 for(const p of probs){assert.ok(Math.abs(p.reduce((s,x)=>s+x,0)-1)<1e-12);assert.ok(p.every(x=>x>=0&&x<=1));}
 assert.ok(probs[2][1]>probs[1][1]);
 assert.ok(probs[2][0]<probs[1][0]);
 assert.throws(()=>predictStates(row,toy,[4]),/범위/);
});
test('ensemble averages state probabilities rather than rates',()=>{
 const row={...rows[1],under_60d:0};
 const second={...toy.members[0],calibration_factors:[3,1,1,1,1,1]};
 const both=predictStates(row,{...toy,members:[toy.members[0],second]},[3])[0];
 const a=predictStates(row,toy,[3])[0],b=predictStates(row,{...toy,members:[second]},[3])[0];
 both.forEach((v,i)=>assert.ok(Math.abs(v-(a[i]+b[i])/2)<1e-12));
});
