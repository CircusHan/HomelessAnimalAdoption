import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { features, predict, parseCSV, csvCell, REQUIRED, riskScore, rankForReview, filterSpecies } from '../model.js';
const json = path => readFile(new URL(path, import.meta.url),'utf8').then(JSON.parse);
const [model,animals,reference] = await Promise.all([json('./fixtures/legacy-model.json'),json('../data/animals.json'),json('./model-reference.json')]);
test('legacy fixture: 20 samples match Python features and single-cause transforms', () => {
 animals.forEach((row,i) => {
  features(row,model).forEach((value,j)=>assert.ok(Math.abs(value-reference.features[i][j])<1e-12,`feature ${i}/${j}`));
  predict(row,model).forEach((value,j)=>assert.ok(Math.abs(value-reference.probabilities[i][j])<1e-12,`probability ${i}/${j}`));
 });
});
test('legacy single-cause transforms stay bounded and grow over time',()=>{
 for(const row of animals) {const values=predict(row,model,[0,30,90,180,365]);assert.equal(values[0],0);for(let i=1;i<values.length;i++){assert.ok(values[i]>=0 && values[i]<=1);assert.ok(values[i]>=values[i-1]);}}
});
const encode = rows => '\uFEFF'+[REQUIRED,...rows.map(row=>REQUIRED.map(k=>row[k]??''))].map(r=>r.map(csvCell).join(',')).join('\r\n');
test('CSV supports BOM, quoted comma, escaped quotes and embedded newline',()=>{
 const row={...animals[0],care_name:'이름, "보호소"\n두 번째 줄'};
 const parsed=parseCSV(encode([row]));assert.equal(parsed[0].care_name,row.care_name);assert.equal(parsed[0].animal_id,row.animal_id);
});
test('CSV rejects malformed records with useful row errors',()=>{
 assert.throws(()=>parseCSV('animal_id\n1'),/필수 열/);
 assert.throws(()=>parseCSV(encode([animals[0],animals[0]])),/3행.*중복/);
 assert.throws(()=>parseCSV(encode([{...animals[0],intake_time:'2025-02-30'}])),/2행.*접수일/);
 assert.throws(()=>parseCSV(encode([{...animals[0],weight_kg:'abc'}])),/weight_kg/);
 assert.throws(()=>parseCSV(encode([{...animals[0],weight_kg:'80.1'}])),/weight_kg/);
 assert.throws(()=>parseCSV(encode([{...animals[0],weight_kg:'0'}])),/weight_kg/);
 assert.throws(()=>parseCSV(encode([{...animals[0],age_years:'40.1'}])),/age_years/);
 assert.throws(()=>parseCSV(encode([{...animals[0],animal_type:'토끼'}])),/개 또는 고양이/);
 assert.throws(()=>parseCSV(encode([{...animals[0],sex:'unknown'}])),/성별/);
 assert.throws(()=>parseCSV('"never closed'),/따옴표/);
 assert.throws(()=>parseCSV(encode([animals[0]])+',extra'),/열 개수/);
 assert.throws(()=>parseCSV(encode(Array.from({length:1001},(_,i)=>({...animals[0],animal_id:String(i)})))),/1,000/);
});
test('missing age and weight follow Python defaults',()=>{
 const row={...animals[0],age_years:'',weight_kg:''};const f=features(row,model);assert.equal(f[model.names.indexOf('age_1y')],1);assert.equal(f[model.names.indexOf('w_missing')],1);assert.ok(predict(row,model).every(Number.isFinite));
});
test('CSV export neutralizes spreadsheet formula prefixes',()=>{
 for(const value of ['=SUM(1,2)','+1','-1','@a','  =HYPERLINK("test")'])assert.ok(csvCell(value).startsWith('"\''));
 assert.equal(csvCell('보호소 "곁"'),'"보호소 ""곁"""');
});
test('review ordering uses relative scores, preserves ties, and does not mutate records',()=>{
 const rows=[{id:'c',score:2},{id:'b',score:1},{id:'a',score:1}];
 const ranked=rankForReview(rows);assert.deepEqual(ranked.map(a=>[a.id,a.rank]),[['a',1],['b',1],['c',3]]);
 assert.equal(rows[0].id,'c');assert.equal(rows[0].rank,undefined);
 assert.equal(ranked.filter(a=>a.rank<=0).length,0);
});
test('workspace species filter accepts dog label and dataset value',()=>{
 for(const species of ['개','강아지']) {const rows=filterSpecies(animals,species);assert.ok(rows.length>0);assert.ok(rows.every(a=>a.animal_type==='개'));}
 assert.equal(filterSpecies(animals).length,animals.length);
 assert.ok(filterSpecies(animals,'고양이').every(a=>a.animal_type==='고양이'));
 assert.throws(()=>filterSpecies(animals,'unknown'));
});
test('relative score has exactly the legacy model ordering without a probability claim',()=>{
 const rows=animals.map((a,i)=>({id:String(i),score:riskScore(a,model),p:predict(a,model)[0]}));
 const sorted=rankForReview(rows);assert.ok(sorted.every((a,i)=>i===0||a.p>=sorted[i-1].p));
});
