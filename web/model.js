// Faithful inference port of src/features_kr.py and src/models.py.
export function features(row, model) {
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
  return features(row, model).reduce((sum, value, i) => sum + value * model.w[i], 0);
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
    for (const key of ['age_years','weight_kg']) { const max = key === 'age_years' ? 99 : 998; if (record[key] !== '' && (!Number.isFinite(Number(record[key])) || Number(record[key]) < 0 || Number(record[key]) > max)) fail(key + ' 값의 범위를 확인해 주세요.'); }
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
