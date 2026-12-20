// Faithful inference port of src/features_kr.py and src/models.py.
export function features(row, model) {
  if (model.kind === 'piecewise_risk_net_v1') return piecewiseFeatures(row, model);
  const f = {};
  const cat = Number(row.animal_type === '고양이');
  const age = row.age_years === '' || row.age_years == null ? 1 : Number(row.age_years);
  const weight = row.weight_kg === '' || row.weight_kg == null ? NaN : Number(row.weight_kg);
  Object.assign(f, { is_cat: cat, male: +(row.sex === 'M'), sex_unknown: +(row.sex === 'Q'), neutered: +(row.neuter === 'Y'), neuter_unknown: +(row.neuter === 'U'), under_60d: Number(row.under_60d), cat_x_under_60d: Number(row.under_60d) * cat });
  for (const [key, lo, hi] of [['age_1y',1,1],['age_2_3y',2,3],['age_4_7y',4,7],['age_8y_plus',8,99]]) {
    f[key] = +(age >= lo && age <= hi); f['cat_x_' + key] = f[key] * cat;
  }
  for (const [key,lo,hi] of [['w_3_7kg',3,7],['w_7_15kg',7,15],['w_15kg_plus',15,999]]) f[key] = +(weight >= lo && weight < hi);
  f.w_missing = +Number.isNaN(weight);
  const month = Number(row.intake_time.slice(5,7));
  f.month_sin = Math.sin(2 * Math.PI * month / 12); f.month_cos = Math.cos(2 * Math.PI * month / 12);
  for (const breed of model.meta.breeds) f['breed_' + breed] = +(row.breed === breed);
  for (const [key, regex] of Object.entries({c_white:/흰|백/,c_black:/검/,c_brown:/갈|황|베이지|크림|레몬/,c_gray:/회|고등어/,c_tricolor:/삼색|치즈|노랑|줄무늬/})) f[key] = +regex.test(row.color || '');
  for (const sido of model.meta.sidos) f['sido_' + sido] = +(row.sido === sido);
  f.care_is_clinic = +(row.care_name || '').includes('병원');
  return model.names.map(name => { if (!(name in f)) throw new Error('지원하지 않는 모델 특징: ' + name); return f[name]; });
}
export function predict(row, model, days = [30,90,180]) {
  if (model.kind === 'piecewise_risk_net_v1') return predictStates(row,model,days).map(state=>state[1]);
  const vector = features(row, model);
  const risk = Math.exp(vector.reduce((n, x, i) => n + x * model.w[i], 0));
  return days.map(day => {
    let lo = 0, hi = model.times.length;
    while (lo < hi) { const mid = (lo + hi) >>> 1; if (model.times[mid] <= day) lo = mid + 1; else hi = mid; }
    return 1 - Math.exp(-risk * (lo ? model.H0[lo - 1] : 0));
  });
}
// Legacy cause-specific log hazard. It is not an adoption CIF or a care score.
export function riskScore(row, model) {
  if (model.kind === 'piecewise_risk_net_v1') return predictStates(row,model,[90])[0][1];
  return features(row, model).reduce((sum, value, i) => sum + value * model.w[i], 0);
}

// Inference parity with research/cpu_survival.py: [unresolved, six competing causes].
// These are probabilities of proxy-labelled records, not verified adoption dates.
export function piecewiseFeatures(row, model) {
  const state=model.feature_state;
  const number=value=>value===''||value==null?NaN:Number(value);
  let age=number(row.age_years),weight=number(row.weight_kg);
  if(age<0||age>40)age=NaN;
  if(weight<.05||weight>80)weight=NaN;
  const month=Number(String(row.intake_time).slice(5,7));
  const numeric=[age,Math.log1p(weight),number(row.under_60d),Math.sin(2*Math.PI*month/12),Math.cos(2*Math.PI*month/12),+(row.care_name||'').includes('병원')];
  const vector=numeric.map((v,i)=>((Number.isNaN(v)?state.median[i]:v)-state.mean[i])/state.scale[i]);
  vector.push(...numeric.map(v=>+Number.isNaN(v)));
  for(const key of ['animal_type','breed','color','sex','neuter','sido']){
    const values=state.categories[key],raw=String(row[key]??'');
    vector.push(...values.map(v=>+(raw===v)),+(raw===''),+(raw!==''&&!values.includes(raw)));
  }
  vector.push(...Array(model.zero_padding||0).fill(0));
  if(!vector.every(Number.isFinite))throw new Error('모델 입력값을 확인해 주세요.');
  return vector.map(Math.fround);
}
export function predictStates(row, model, days=[30,90,180]) {
  if(model.kind!=='piecewise_risk_net_v1')throw new Error('7개 상태 추정은 경쟁위험 모델에서만 지원합니다.');
  if(days.some(day=>!Number.isFinite(day)||day<0||day>model.edges.at(-1)))throw new Error('학습 범위 밖의 예측 기간입니다.');
  const input=piecewiseFeatures(row,model), members=model.members||[{layers:model.layers,calibration_factors:model.calibration_factors}];
  const combined=days.map(()=>Array(7).fill(0));
  for(const member of members){
    let vector=input;
    for(const layer of member.layers){
      vector=layer.weight.map((weights,i)=>{
        const z=weights.reduce((sum,w,j)=>sum+w*vector[j],layer.bias[i]);
        if(layer.activation==='silu')return z/(1+Math.exp(-z));
        if(layer.activation==='softplus')return (z>20?z:Math.log1p(Math.exp(z)))+1e-8;
        return z;
      });
    }
    const factors=member.calibration_factors||Array(6).fill(1);
    const rates=Array.from({length:model.edges.length-1},(_,j)=>vector.slice(j*6,j*6+6).map((x,k)=>x*factors[k]));
    days.forEach((day,i)=>{
      let survival=1;const cumulative=Array(6).fill(0);
      rates.forEach((r,j)=>{
        const width=Math.min(Math.max(day-model.edges[j],0),model.edges[j+1]-model.edges[j]);
        const total=r.reduce((sum,x)=>sum+x,0),mass=survival*(-Math.expm1(-total*width));
        r.forEach((x,k)=>cumulative[k]+=mass*x/total);
        survival*=Math.exp(-total*width);
      });
      [survival,...cumulative].forEach((x,k)=>combined[i][k]+=x/members.length);
    });
  }
  return combined;
}
export function rankForReview(rows) {
  const ordered = [...rows].sort((a,b) => a.score-b.score || a.id.localeCompare(b.id));
  let rank = 1;
  return ordered.map((row,i) => {
    if (i && row.score !== ordered[i-1].score) rank = i+1;
    return {...row, rank};
  });
}
export function filterSpecies(rows, species = 'all') {
  const canonical = species === '강아지' ? '개' : species;
  if (!['all','개','고양이'].includes(canonical)) throw new Error('지원하지 않는 동물 종류');
  return rows.filter(row => canonical === 'all' || row.animal_type === canonical);
}
export const REQUIRED = ['animal_id','intake_time','animal_type','breed','color','sex','neuter','age_years','under_60d','weight_kg','sido','care_name'];
export function parseCSV(text) {
  text = text.replace(/^\uFEFF/, '');
  const rows = []; let row = [], cell = '', quoted = false, closed = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) { if (c === '"') { if (text[i+1] === '"') { cell += '"'; i++; } else { quoted = false; closed = true; } } else cell += c; }
    else if (c === '"') { if (cell || closed) throw new Error('CSV의 따옴표 형식을 확인해 주세요.'); quoted = true; }
    else if (c === ',' || c === '\n' || c === '\r') {
      row.push(cell); cell = ''; closed = false;
      if (c !== ',') { if (row.some(x => x !== '')) rows.push(row); row = []; if (c === '\r' && text[i+1] === '\n') i++; }
    } else { if (closed) throw new Error('CSV의 닫는 따옴표 뒤에 잘못된 문자가 있습니다.'); cell += c; }
  }
  if (quoted) throw new Error('CSV의 닫히지 않은 따옴표를 확인해 주세요.');
  row.push(cell); if (row.some(x => x !== '')) rows.push(row);
  if (rows.length < 2) throw new Error('헤더와 동물 기록이 최소 한 건 필요합니다.');
  const headers = rows.shift().map(x => x.trim());
  if (new Set(headers).size !== headers.length) throw new Error('중복된 열 이름이 있습니다.');
  const missing = REQUIRED.filter(x => !headers.includes(x));
  if (missing.length) throw new Error('필수 열이 없습니다: ' + missing.join(', '));
  if (rows.length > 1000) throw new Error('한 번에 최대 1,000건까지 분석할 수 있습니다.');
  const ids = new Set();
  return rows.map((cells, i) => {
    const fail = message => { throw new Error(`${i + 2}행: ${message}`); };
    if (cells.length !== headers.length) fail('열 개수가 헤더와 다릅니다.');
    const record = Object.fromEntries(REQUIRED.map(key => [key, cells[headers.indexOf(key)].trim()]));
    if (!record.animal_id || ids.has(record.animal_id)) fail('공고 ID가 비어 있거나 중복되었습니다.');
    if (record.animal_id.length > 100) fail('공고 ID가 너무 깁니다.');
    ids.add(record.animal_id);
    if (!['개','고양이'].includes(record.animal_type)) fail('동물 종류는 개 또는 고양이여야 합니다.');
    if (!['M','F','Q'].includes(record.sex) || !['Y','N','U'].includes(record.neuter)) fail('성별(M/F/Q) 또는 중성화(Y/N/U)를 확인해 주세요.');
    if (!/^\d{4}-\d{2}-\d{2}$/.test(record.intake_time) || !Number.isFinite(Date.parse(record.intake_time)) || new Date(record.intake_time).toISOString().slice(0,10) !== record.intake_time) fail('접수일은 유효한 YYYY-MM-DD 형식이어야 합니다.');
    for (const key of ['age_years','weight_kg']) {
      const min=key==='age_years'?0:.05,max=key==='age_years'?40:80;
      if (record[key] !== '' && (!Number.isFinite(Number(record[key])) || Number(record[key]) < min || Number(record[key]) > max)) fail(`${key}는 ${min}~${max} 범위의 숫자 또는 빈칸이어야 합니다.`);
    }
    if (!['0','1'].includes(record.under_60d)) fail('under_60d는 0 또는 1이어야 합니다.');
    if (!record.sido || !record.breed) fail('지역과 품종을 입력해 주세요.');
    return record;
  });
}
export function csvCell(value) {
  let text = String(value ?? '');
  if (/^[\s]*[=+@-]/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

export const REVIEW_STATUSES = ['계획 전','검토 중','실행 준비','완료','보류'];
export const REVIEW_ACTIONS = ['공고·상태 확인','홍보 자료 준비','임시보호 가능성 확인','건강·행동 정보 요청','후속 확인'];
// Migrate earlier status-only records without treating them as completed actions.
export function normalizePlan(value) {
  const old = typeof value === 'string' ? value : '';
  const input = value && typeof value === 'object' && !Array.isArray(value) ? value : {};
  const text = (key, limit) => String(input[key] ?? '').slice(0, limit);
  const date = key => {
    const value=text(key,10);
    return /^\d{4}-\d{2}-\d{2}$/.test(value)&&Number.isFinite(Date.parse(value))&&new Date(value).toISOString().slice(0,10)===value?value:'';
  };
  return {
    status: REVIEW_STATUSES.includes(input.status) ? input.status : old && old !== '계획 전' ? '검토 중' : '계획 전',
    action: REVIEW_ACTIONS.includes(input.action) ? input.action : old === '홍보 준비' ? '홍보 자료 준비' : old === '임시보호 연결' ? '임시보호 가능성 확인' : '공고·상태 확인',
    owner: text('owner',40), dueDate: date('dueDate'), reviewDate: date('reviewDate'),
    note: text('note',600), verifiedCurrent: input.verifiedCurrent === true,
    updatedAt: text('updatedAt',30), verifiedAt: text('verifiedAt',30)
  };
}
export function planKey(row) { return `${row.imported ? 'upload' : 'sample'}:${row.id || row.animal_id}`; }
export function missingInformation(row) {
  const missing = [];
  if (row.age_years === '' || row.age_years == null) missing.push('나이');
  if (row.weight_kg === '' || row.weight_kg == null) missing.push('체중');
  if (!row.sex || row.sex === 'Q') missing.push('성별');
  if (!row.neuter || row.neuter === 'U') missing.push('중성화');
  if (!row.care_name) missing.push('보호기관');
  return missing;
}
export function reviewRows(rows, plans, options = {}) {
  const {species='all',status='all',scope='all',query='',sort='intake',date=''} = options;
  const needle = query.trim().toLowerCase();
  const filtered = filterSpecies(rows,species).filter(row => {
    const plan = normalizePlan(plans[planKey(row)]);
    return (status==='all' || plan.status===status)
      && (scope!=='today' || plan.reviewDate===date)
      && (scope!=='missing' || missingInformation(row).length>0)
      && (scope!=='unverified' || !plan.verifiedCurrent)
      && (!needle || [row.id,row.animal_id,row.breed,row.sido,plan.owner].some(v=>String(v??'').toLowerCase().includes(needle)));
  });
  return filtered.sort((a,b) => {
    if (sort==='missing') return missingInformation(b).length-missingInformation(a).length || a.intake_time.localeCompare(b.intake_time);
    if (sort==='due') return (normalizePlan(plans[planKey(a)]).dueDate||'9999').localeCompare(normalizePlan(plans[planKey(b)]).dueDate||'9999') || a.id.localeCompare(b.id);
    return a.intake_time.localeCompare(b.intake_time) || a.id.localeCompare(b.id);
  });
}
export function reviewCSV(rows, plans, date) {
  const headers=['공고 ID','종류','품종','지역','기록 접수일','검토일','오늘 검토 목록','담당자','검토 업무','예정일','상태','공고 확인 기록(담당자 입력)','공고 확인 기록 시각','누락 정보','메모','수정 시각','자료 유형'];
  const values=rows.map(row=>{const p=normalizePlan(plans[planKey(row)]);return [row.id,row.animal_type,row.breed,row.sido,row.intake_time,p.reviewDate,p.reviewDate===date?'포함':'미포함',p.owner,p.action,p.dueDate,p.status,p.verifiedCurrent?'확인함':'미확인',p.verifiedAt,missingInformation(row).join(' / '),p.note,p.updatedAt,row.imported?'사용자 업로드':'과거 연구 표본'];});
  return '\uFEFF'+[headers,...values].map(row=>row.map(csvCell).join(',')).join('\r\n');
}
