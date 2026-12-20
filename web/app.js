import { filterSpecies, parseCSV, csvCell, REQUIRED, REVIEW_STATUSES, REVIEW_ACTIONS, normalizePlan, planKey, missingInformation, reviewRows, reviewCSV } from './model.js';

const EMBED = globalThis.__GYEOT_EMBED__;
const asset = path => EMBED?.assets[path] || path;
let embeddedRoute = EMBED?.initialRoute || 'home';

const paths = {
 heart:'M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z',
 paw:'M8 14c-1 2-4 3-3 5 1 3 4 1 7 1s6 2 7-1c1-2-2-3-3-5-2-3-6-3-8 0ZM7 9C5 11 2 8 3 6s4 0 4 3Zm4-3c0 3-4 3-4 0s4-4 4 0Zm6 0c0 3-4 3-4 0s4-4 4 0Zm4 0c1 2-2 5-4 3 0-3 3-5 4-3Z',
 grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
 leaf:'M20 3c-9-1-16 2-16 9a7 7 0 0 0 7 7c7 0 9-7 9-16ZM4 21 16 9',
 pin:'M20 10c0 6-8 11-8 11S4 16 4 10a8 8 0 1 1 16 0ZM15 10a3 3 0 1 1-6 0 3 3 0 0 1 6 0',
 info:'M12 8h.01M12 11v6M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0',
 search:'M21 21l-5-5M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0',
 chevron:'m9 5 7 7-7 7',
 home:'m3 10 9-7 9 7v11h-7v-7h-4v7H3V10Z',
 share:'M18 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM6 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM18 22a3 3 0 1 0 0-6 3 3 0 0 0 0 6ZM9 11l6-5M9 14l6 5',
 hands:'m2 12 4-6 5 1 4-2 7 7-5 7-5 2-7-5-3-4Zm5-4 4 4 4-4M12 21l-4-5m8 3-4-5',
 chart:'M4 3v18h17M8 16v-4m5 4V8m5 8V5',
 shield:'M12 3 3 7v5c0 6 9 10 9 10s9-4 9-10V7l-9-4Zm-4 9 3 3 5-6',
 close:'m6 6 12 12M6 18 18 6',
 upload:'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5',
 download:'M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4',
 check:'m5 12 4 4L19 6',
 clock:'M12 6v6l4 2M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0',
 dog:'m5 7-3 4 3 4V7l4-3h6l4 3v8l3-4-3-4M5 15v3c3 4 11 4 14 0v-3M9 11h.01M15 11h.01M10 15h4l-2 2-2-2Z',
 cat:'M4 12V3l5 4h6l5-4v9c3 12-19 12-16 0ZM8 12h.01M16 12h.01M10 16l2 1 2-1M2 15l5 1m10 0 5-1M2 19l5-1m10 0 5 1',
 spark:'m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5L12 3Z',
 list:'M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01'
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${paths[name] || paths.paw}"/></svg>`;
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
const $ = selector => document.querySelector(selector);
const main = $('#main');
const dialog = $('#detail-dialog');
const readStore = (key, fallback) => { try { const value = JSON.parse(localStorage.getItem('gyeot-' + key)); return value ?? fallback; } catch { return fallback; } };
const savedValues = readStore('saved', []);
let saved = new Set(Array.isArray(savedValues) ? savedValues.filter(x => typeof x === 'string') : []);
let plans = readStore('plans', {}); if (!plans || typeof plans !== 'object' || Array.isArray(plans)) plans = {};
let checks = readStore('checks', {}); if (!checks || typeof checks !== 'object' || Array.isArray(checks)) checks = {};
let model, animals = [], workspace = [], uploaded = false, route = 'home', helpTab = 'adopt';
let filters = {species:'all',query:'',region:'all',priority:false,sort:'recent'};
const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth()+1).padStart(2,'0')}-${String(d.getDate()).padStart(2,'0')}`; };
let workFilters = {species:'all',status:'all',scope:'all',query:'',sort:'intake'};
let detailAnimal = null;
let lifecycleSummary = null;
let v2Summary = null;
let toastTimer;
const names = ['보리','두부','나비','모모','콩이','여름','구름','밤이','해리','달이','우유','호두','봄이','마루','별이','토리','누리','소금','하루','루이'];
const statusOptions = REVIEW_STATUSES;
const writeStore = (key,value) => { try { localStorage.setItem('gyeot-' + key, JSON.stringify(value)); return true; } catch { toast('이 브라우저에서는 저장할 수 없습니다. 현재 화면에서만 유지됩니다.'); return false; } };
const pct = n => `${Math.round(n * 100)}%`;
const ageLabel = row => row.under_60d == 1 ? '2개월 미만' : row.age_years === '' || row.age_years == null ? '나이 미상' : Number(row.age_years) < 1 ? '1살 미만' : `${Number(row.age_years)}살`;
const sexLabel = sex => ({M:'남아',F:'여아',Q:'성별 미상'}[sex]);
const shortRegion = region => ({'경상남도':'경남','경상북도':'경북','충청남도':'충남','충청북도':'충북','전라남도':'전남','전라북도':'전북','경기도':'경기'}[region] || region.replace('특별자치도','').replace('특별시','').replace('광역시',''));
function toast(message) { clearTimeout(toastTimer); $('#toast').textContent = message; $('#toast').classList.add('visible'); toastTimer = setTimeout(() => $('#toast').classList.remove('visible'), 3200); }
function enrich(rows, imported = false) { return rows.map((row,i) => ({...row, id:row.animal_id, name:imported ? `공고 ${row.animal_id.slice(-5)}` : names[i % names.length], photo:asset(`assets/${row.animal_type === '고양이' ? 'cat-' + (i % 2 + 1) : 'dog-' + (i % 3 + 1)}.jpg`), imported})); }
function updateSavedCount() { $('.saved-count').textContent = saved.size || ''; $('.saved-link').setAttribute('aria-label', `관심 동물 ${saved.size}마리`); }
function toggleSave(id) { if (saved.has(id)) saved.delete(id); else saved.add(id); writeStore('saved',[...saved]); updateSavedCount(); document.querySelectorAll('[data-save]').forEach(button => {const active = saved.has(button.dataset.save); button.classList.toggle('saved',active);button.setAttribute('aria-pressed',String(active));button.setAttribute('aria-label', active ? '관심 동물에서 해제' : '관심 동물로 저장'); if(button.classList.contains('detail-save')) button.innerHTML = icon('heart') + (active ? '관심 저장됨' : '관심 저장');}); if(route === 'saved') renderAnimalResults(); }
function sampleNotice() { return `<div class="demo-banner">${icon('info')}<span>연구 표본 20건으로 체험하는 서비스입니다. 사진·이름은 이해를 돕기 위한 예시이며, 현재 보호 여부와 입양 가능 상태는 실제 공고에서 확인해 주세요.</span></div>`; }
function card(animal) {
 return `<article class="animal-card"><button class="animal-image-button" data-detail="${esc(animal.id)}" aria-label="${esc(animal.name)} 연구 표본 자세히 보기"><img src="${animal.photo}" alt="${animal.animal_type} 예시 사진. 해당 공고의 실제 사진이 아닙니다." loading="lazy" width="320" height="260"><span class="priority-tag">${icon('leaf')}알아가는 데 필요한 기록</span><span class="photo-label">예시 사진</span></button><button class="heart-button ${saved.has(animal.id)?'saved':''}" data-save="${esc(animal.id)}" aria-label="${saved.has(animal.id)?'관심 동물에서 해제':'관심 동물로 저장'}" aria-pressed="${saved.has(animal.id)}">${icon('heart')}</button><div class="animal-body"><div class="animal-title"><button data-detail="${esc(animal.id)}">${esc(animal.name)}</button><span>${esc(sexLabel(animal.sex))}</span></div><p class="animal-meta">${esc(animal.breed)} · ${ageLabel(animal)} · ${esc(animal.weight_kg || '미상')}${animal.weight_kg?'kg':''}</p><p class="animal-location">${icon('pin')}${esc(shortRegion(animal.sido))}</p><div class="animal-card-bottom"><span>과거 연구 표본 · 가칭</span><button data-detail="${esc(animal.id)}">기록 살펴보기</button></div></div></article>`;
}
function speciesChips(scope = 'explore') { return `<div class="segmented" role="group" aria-label="동물 종류 선택">${[['all','모든 친구','paw'],['개','강아지','dog'],['고양이','고양이','cat']].map(([key,label,glyph]) => `<button class="chip ${filters.species===key?'active':''}" data-species="${key}" data-scope="${scope}" aria-pressed="${filters.species===key}">${icon(glyph)}${label}</button>`).join('')}</div>`; }
function chart() { return `<div class="mission-visual workflow-visual"><div class="mini-chart-label">담당자의 하루에 맞춘 세 단계</div>${[['01','빠짐없이 살펴보기','접수 기록과 누락 정보를 확인하고 오늘 검토할 목록을 직접 선택합니다.'],['02','사실 확인과 역할 나누기','공식 공고를 확인하고 홍보·임시보호 검토·정보 요청의 담당자를 정합니다.'],['03','다음 행동을 남기기','예정일과 진행 상태를 저장하고 CSV로 내보내 인계에 활용합니다.']].map(([n,h,p])=>`<div class="workflow-step"><span>${n}</span><div><strong>${h}</strong><p>${p}</p></div></div>`).join('')}<p class="chart-note">입양률 개선 효과는 아직 검증하지 않았습니다. 먼저 검토 누락과 업무 인계의 불편을 줄이는 도구를 만듭니다.</p></div>`; }
function homePage() {
 return `<div class="container page-enter"><section class="hero" aria-labelledby="hero-title"><div class="hero-copy"><div class="eyebrow"><span class="line"></span>EVERY RECORD, A CHANCE TO CARE</div><h1 id="hero-title">놓치는 기록 없이,<br><em>돌봄의 다음 행동</em>으로.</h1><p class="hero-description">많은 공고 속에서 오늘 살펴볼 동물을 찾고,<br>확인할 정보와 담당자를 함께 기록합니다.<br>보호소의 홍보·임시보호 검토를 돕는 작은 업무 공간.</p><div class="hero-buttons"><a class="btn btn-primary" href="#shelter">${icon('grid')}오늘의 검토 시작하기</a><a class="btn btn-outline" href="#animals">연구 표본 살펴보기</a></div><p class="hero-footnote">${icon('leaf')}현장의 관찰과 공식 공고 확인이 먼저입니다.</p></div><div class="hero-visual"><div class="hero-photo-wrap"><img class="hero-photo" src="${asset('assets/hero-dog.jpg')}" alt="초록빛 자연을 배경으로 바라보는 강아지. 서비스 소개용 예시 사진." width="700" height="700" fetchpriority="high"><div class="photo-caption"><span>관심이 다음 행동으로 이어지도록</span><span>예시 사진</span></div></div><div class="hero-stamp">${icon('paw')}<span>EVERY LIFE MATTERS</span></div><div class="floating-note"><div class="note-icon">${icon('list')}</div><div><strong>확인할 것, 함께할 사람, 다음 날짜</strong><small>담당자가 만드는 일일 검토 목록</small></div></div></div></section><section class="trust-strip" aria-label="곁의 업무 흐름"><div class="trust-intro">${icon('hands')}<span>보호소 실무자와 봉사자가<br><strong>다음 행동을 함께 준비합니다.</strong></span></div><div class="trust-stat"><strong>확인</strong><span>누락 정보 · 현재 공고</span></div><div class="trust-stat"><strong>기록</strong><span>담당자 · 업무 · 예정일</span></div><div class="trust-stat"><strong>인계</strong><span>진행 상태 · CSV 내보내기</span></div></section></div><section class="mission"><div class="container mission-inner"><div><div class="section-label">WHY THIS WORK MATTERS</div><h2>공고를 모으는 데서,<br>실행할 일을 남기는 데까지.</h2><p>동물의 기록이 많을수록 확인할 정보와 후속 업무가 흩어지기 쉽습니다. 곁은 검토 대상을 직접 고르고 역할과 다음 날짜를 남기도록 돕습니다. 모든 동물에게 필요한 돌봄을 유지하며, 최종 판단은 담당자가 합니다.</p><a href="#research" class="text-link">데이터의 가능성과 한계 ${icon('chevron')}</a></div>${chart()}</div></section><div class="container"><section class="section"><div class="section-heading"><div><div class="section-label">GET TO KNOW THE RECORDS</div><h2>한 마리의 기록부터, 차근차근.</h2><p>연구 표본으로 검토와 기록 흐름을 체험해 보세요.</p></div><a class="text-link" href="#animals">표본 모두 보기 ${icon('chevron')}</a></div><div class="filter-bar">${speciesChips('home')}<span class="sort-label">과거 기록 · 사진과 이름은 예시</span></div><div id="home-animals" class="animal-grid">${homeAnimals()}</div>${sampleNotice()}</section><section class="closing-banner"><div><h2>공유 전에는 현재 상태를, 만남 전에는 충분한 준비를.</h2><p>입양·임시보호·공고 공유를 준비하는 체크리스트를 제공합니다.</p></div><a class="btn btn-white" href="#help">${icon('hands')}함께 돕는 방법</a></section></div>`;
}
function homeAnimals() { return animals.filter(a => filters.species==='all' || a.animal_type===filters.species).slice(0,4).map(card).join(''); }
function animalsPage(isSaved = false) {
 return `<div class="container bottom-space page-enter"><div class="page-top"><div class="eyebrow"><span class="line"></span>${isSaved?'SAVED RECORDS':'MEET THE RECORDS'}</div><h1>${isSaved?'마음에 담아 둔 기록':'한 마리씩, 알아가는 것부터.'}</h1><p>${isSaved?'다시 살펴볼 표본을 이 브라우저에 모아 두었어요.':'과거 공고를 살펴보며 확인할 정보와 다음 행동을 기록해 보세요.'}</p></div>${sampleNotice()}<section class="explore-controls" aria-label="동물 검색"><div class="search-row"><label class="search-field">${icon('search')}<span class="sr-only">이름, 품종, 공고 번호 검색</span><input id="animal-search" type="search" placeholder="이름, 품종, 공고 번호로 검색" value="${esc(filters.query)}"></label><label><span class="sr-only">지역</span><select id="region-filter"><option value="all">전국 모든 지역</option>${[...new Set(animals.map(a=>a.sido))].sort().map(s=>`<option ${filters.region===s?'selected':''}>${esc(s)}</option>`).join('')}</select></label></div><div class="filter-bar" style="margin-bottom:0">${speciesChips()}</div></section><div class="results-info"><span id="result-count" role="status"></span><label><span class="sr-only">정렬 기준</span><select id="animal-sort"><option value="recent" ${filters.sort==='recent'?'selected':''}>기록 접수일 최신순</option><option value="age" ${filters.sort==='age'?'selected':''}>나이가 어린 순</option></select></label></div><div id="animal-results" class="animal-grid"></div><p class="sample-note">${icon('info')}이 표본은 현재 입양 가능한 동물 목록이 아닙니다. 건강·행동·입양 적합성은 보호소와 직접 확인해야 합니다.</p></div>`;
}
function renderAnimalResults() {
 const root = $('#animal-results'); if(!root)return;
 const query = filters.query.trim().toLowerCase();
 let rows = animals.filter(a=>(route!=='saved'||saved.has(a.id))&&(filters.species==='all'||a.animal_type===filters.species)&&(filters.region==='all'||a.sido===filters.region)&&(!query||[a.name,a.breed,a.id,a.sido].some(v=>v.toLowerCase().includes(query))));
 if(filters.sort==='recent')rows.sort((a,b)=>b.intake_time.localeCompare(a.intake_time));
 if(filters.sort==='age')rows.sort((a,b)=>Number(a.age_years)-Number(b.age_years));
 $('#result-count').innerHTML = `함께 알아갈 친구 <strong>${rows.length}</strong>마리`;
 root.innerHTML = rows.length ? rows.map(card).join('') : `<div class="empty-state">${icon('search')}<h2>${route==='saved' && !saved.size?'아직 마음에 담은 친구가 없어요':'조건에 맞는 친구가 없어요'}</h2><p>${route==='saved'&&!saved.size?'친구의 하트를 눌러 관심 목록에 저장해 보세요.':'검색어나 지역을 바꾸어 더 많은 친구를 만나 보세요.'}</p>${route==='saved'&&!saved.size?'<a class="btn btn-primary" href="#animals">친구 만나러 가기</a>':'<button class="btn btn-outline" data-reset-filters>검색 조건 초기화</button>'}</div>`;
}
const checklists = {
 adopt:{title:'함께 살기 전, 여섯 가지 약속',description:'체크는 준비 상황을 돌아보기 위한 도구입니다. 입양 가능 여부를 판정하지 않습니다.',items:[['가족 모두와 충분히 이야기했어요','함께 사는 구성원의 동의와 알레르기 여부를 확인해요.'],['반려동물과 살 수 있는 집인지 확인했어요','주거 계약과 생활 공간, 이웃과의 관계를 살펴봐요.'],['매일의 돌봄 시간을 마련할 수 있어요','산책, 놀이, 청소와 혼자 있는 시간을 계획해요.'],['정기적인 비용과 예상 밖의 지출을 준비해요','사료·용품·진료 비용을 감당할 계획을 세워요.'],['건강과 행동에 대해 보호소에 질문할 준비가 됐어요','알려진 병력, 예방접종, 생활 습관을 직접 확인해요.'],['충분히 적응할 시간과 평생의 책임을 생각했어요','이사나 생활 변화가 생겼을 때의 돌봄도 함께 의논해요.']],aside:'설렘 다음에는, 충분한 대화.',asideText:'이 서비스의 표본은 과거 연구 자료입니다. 실제 만남은 현재 공고를 확인한 뒤 해당 보호소와 상담해 주세요. 연구 표본의 이름이나 사진으로 상담을 요청하지 마세요.'},
 foster:{title:'잠시의 곁도, 충분히 따뜻하니까',description:'임시보호 조건은 기관마다 다릅니다. 실제 공고와 보호소의 안내를 먼저 확인해 주세요.',items:[['함께 지낼 수 있는 기간을 정했어요','시작일과 종료일, 연장 가능 여부를 보호소와 의논해요.'],['다른 동물과 분리할 공간을 마련했어요','초기 적응과 건강 확인을 위한 안전한 공간을 준비해요.'],['진료와 용품 비용의 담당을 확인했어요','예방접종, 응급 진료, 사료 지원 범위를 미리 확인해요.'],['연락 담당자와 이동 방법을 정했어요','응급 상황의 연락처와 인계 일정을 확인해요.'],['사진과 생활 기록을 남길 수 있어요','입양 상담에 도움이 되도록 관찰한 사실을 공유해요.']],aside:'먼저, 현재 모집 중인지 확인해요.',asideText:'보호소별 임시보호 모집과 조건을 직접 확인하세요. 이 화면은 신청서를 접수하거나 기관에 정보를 보내지 않습니다.'},
 share:{title:'좋은 공유는, 정확한 정보에서',description:'지금 입양 가능한 실제 공고를 확인하고, 정보를 최신 상태로 전해 주세요.',items:[['공식 출처의 현재 공고를 확인했어요','보호 상태와 공고 날짜가 최신인지 살펴봐요.'],['공고의 원본 링크를 함께 남겨요','예시 사진이나 가칭 대신 실제 공고 정보를 사용해요.'],['사진과 게시 내용의 이용 조건을 확인했어요','개인 연락처와 불필요한 개인정보는 다시 게시하지 않아요.'],['건강·성격에 대한 추측을 쓰지 않아요','확인된 사실만 전달하고 궁금한 점은 보호소에 물어요.'],['입양 완료나 상태 변경 시 게시글을 수정해요','오래된 정보로 불필요한 문의가 생기지 않도록 살펴봐요.']],aside:'한 번의 공유에도, 정확함을 담아.',asideText:'이 웹사이트의 카드 공유는 프로젝트 소개 용도입니다. 실제 입양 홍보에는 국가동물보호정보시스템에서 확인한 원본 공고 링크를 사용하세요.'}
};
function helpPage() {
 const c = checklists[helpTab];
 return `<div class="container bottom-space page-enter"><div class="page-top"><div class="eyebrow"><span class="line"></span>A LITTLE HELP, A BIG DIFFERENCE</div><h1>당신만의 방식으로, 곁이 되어 주세요.</h1><p>입양부터 임시보호, 정확한 정보 공유까지. 지금 할 수 있는 작은 행동부터 시작해요.</p></div><section class="support-intro"><img src="${asset('assets/dog-3.jpg')}" width="650" height="400" alt="따뜻한 시선으로 바라보는 강아지 예시 사진" loading="lazy"><div><div class="section-label">SMALL ACTS OF KINDNESS</div><h2>큰 결심이 아니어도,<br>변화는 시작될 수 있어요.</h2><p>한 생명의 가족이 되는 일에는 충분한 준비가 필요합니다.<br>지금 입양이 어렵다면, 잠시의 집이나 한 번의 정확한 공유도<br>새로운 인연을 만드는 시작이 될 수 있어요.</p><a class="text-link" href="#animals">어떤 친구들이 있는지 알아보기 ${icon('chevron')}</a></div></section><div class="step-tabs" role="group" aria-label="도움 방법">${[['adopt','입양 준비하기'],['foster','임시보호 준비하기'],['share','공유 준비하기']].map(([key,label])=>`<button class="${helpTab===key?'active':''}" data-help-tab="${key}" aria-pressed="${helpTab===key}">${label}</button>`).join('')}</div><div class="checklist-layout"><section class="panel"><h2>${c.title}</h2><p>${c.description}</p><div class="progress-line" aria-hidden="true"><div id="check-progress-bar"></div></div><p id="check-progress" class="progress-copy" role="status"></p>${c.items.map(([title,body],i)=>`<label class="check-item"><input type="checkbox" data-check="${helpTab}-${i}" ${checks[`${helpTab}-${i}`]?'checked':''}><span>${title}<small>${body}</small></span></label>`).join('')}<p class="sample-note">체크한 내용은 이 브라우저에만 저장됩니다. ${c.items.length}개를 모두 체크해도 입양이나 임시보호가 신청되지는 않습니다.</p></section><aside><div class="action-guide"><div class="help-icon">${icon(helpTab==='share'?'share':'home')}</div><h3 style="margin-top:20px">${c.aside}</h3><p>${c.asideText}</p><a class="btn btn-primary" href="https://www.animal.go.kr" target="_blank" rel="noopener noreferrer">공식 공고 확인하기 ↗</a><small>국가동물보호정보시스템으로 이동합니다.<br>곁은 입양 신청·후원금·개인 연락처를 수집하지 않습니다.</small></div></aside></div></div>`;
}
function updateCheckProgress() { const total=checklists[helpTab].items.length;const done=checklists[helpTab].items.filter((_,i)=>checks[`${helpTab}-${i}`]).length;$('#check-progress').textContent=`${total}가지 중 ${done}가지를 확인했어요${done===total?' · 이제 보호소와 충분히 상담해 보세요.':''}`;$('#check-progress-bar').style.width=`${done/total*100}%`; }


function v2Metrics() {
 if(!v2Summary?.splits?.length)return '<p class="metric-note">최종 모형의 검증 수치를 불러오지 못했습니다. 결과 전망 페이지와 최종 보고서를 참고해 주세요.</p>';
 const f=(v,n=3)=>v!=null&&Number.isFinite(Number(v))?Number(v).toFixed(n):'—',num=v=>Number(v||0).toLocaleString('ko-KR'),pct=v=>f(100*v,0)+'%';
 const tables=v2Summary.splits.map((s,i)=>`<details ${i===0?'open':''}><summary>${esc(s.label)} · ${num(s.n)}건 · 보호소 ${num(s.agencies)}곳</summary><div class="table-wrap"><table><caption class="sr-only">입양 누적발생확률의 시험 성능. Brier와 ECE는 낮을수록, AUC는 높을수록 좋습니다.</caption><thead><tr><th>모형</th><th>Brier 30일 ↓</th><th>Brier 90일 ↓</th><th>Brier 180일 ↓</th><th>AUC 90일 ↑</th><th>ECE 90일 ↓</th></tr></thead><tbody>${s.rows.map(r=>`<tr><td>${r.model===v2Summary.model?'<strong>'+esc(r.label)+'</strong>':esc(r.label)}</td><td>${f(r.brier30)}</td><td>${f(r.brier90)}</td><td>${f(r.brier180)}</td><td>${f(r.auc90)}</td><td>${f(r.ece90)}</td></tr>`).join('')}</tbody></table></div><p class="metric-note">채택 모형 − 집단 기준선의 90일 Brier 차이: ${f(s.gbm_vs_aj_90.delta,4)} · 보호소 단위 재표집 95% 구간 [${f(s.gbm_vs_aj_90.lo,4)}, ${f(s.gbm_vs_aj_90.hi,4)}]. 90일 안락사 위험 상위 20%를 선별하면 실제 안락사 기록의 ${pct(s.euthanasia_top20.recall)}가 포함되고 정밀도는 ${pct(s.euthanasia_top20.precision)}입니다(기저율 ${pct(s.euthanasia_top20.base_rate)}).</p></details>`).join('');
 return `<h3 class="research-results-heading">최종 모형의 검증 결과</h3><p class="metric-note">실험 버전: ${esc(v2Summary.version)} · 원자료 ${num(v2Summary.dataset.rows)}건 가운데 수정일이 일괄 갱신된 ${num(v2Summary.dataset.excluded)}건을 제외한 ${num(v2Summary.dataset.eligible)}건을 분석했습니다. ${esc(v2Summary.training.cutoff)} 이전 입소 ${num(v2Summary.training.dev)}건으로 학습하고, 이후 입소 ${num(v2Summary.training.test)}건(모두 180일 이상 추적)으로 한 번 평가했습니다.</p><p class="metric-note">Brier는 확률 오차, AUC는 입양 기록 구분 능력, ECE는 보정 오차입니다. 종료 시점은 최종 수정일로 근사한 값이며, 학습에서 제외한 보호소에서는 성능이 낮아집니다. 외부 현장 검증이나 입양 효과 검증을 뜻하지 않습니다.</p>${tables}<p><a class="btn btn-outline btn-small" href="${esc(v2Summary.page)}" target="_blank" rel="noopener noreferrer">결과 전망 페이지 열기 ↗</a></p>`;
}
function researchMetrics() {
 if(!lifecycleSummary?.metrics?.length)return '<p class="metric-note">최신 검증 실험 수치는 모델 산출물과 함께 연결합니다. 현재 모델 버전과 다른 실험의 성능을 대신 표시하지 않습니다.</p>';
 const fmt=(value,n=4)=>value!=null&&Number.isFinite(Number(value))?Number(value).toFixed(n):'—';
 const models={AJ:'집단 기준선 · AJ',logistic:'로지스틱',hist_boost:'비선형 부스팅',cause_specific_cox:'6원인 Cox',nn_tabular_raw:'정형 신경망 · 현재 연구 화면',nn_tabular_calibrated:'정형 신경망 · 별도 보정',nn_tabular_text_raw:'정형 + 설명문 신경망',nn_tabular_text_calibrated:'정형 + 설명문 · 별도 보정'};
 const names={test_seen:'후기 기록 · 학습에 포함된 기관',test_calibration_only:'후기 기록 · 보정 자료에만 등장한 기관',test_heldout:'후기 기록 · 홀드아웃 기관',test_unseen_other:'후기 기록 · 기타 미학습 기관'};
 const metrics=lifecycleSummary.metrics.filter(r=>r.horizon===90&&Object.hasOwn(models,r.model));
 const splits=[...new Set(metrics.map(r=>r.split))];
 const reliability=lifecycleSummary.calibration_bins?.find(r=>r.split==='test_heldout'&&r.model==='nn_tabular_raw'&&r.horizon===90&&r.bin===7);
 const reliabilityNote=reliability?`<div class="workspace-note"><strong>높은 추정값도 그대로 믿기 어렵습니다.</strong><br>현재 정형 신경망의 홀드아웃 기관 90일 평가에서 추정 70–80% 구간 ${Number(reliability.n)}건의 평균 추정은 ${fmt(100*reliability.predicted,1)}%, 가중 관측 입양 기록은 ${fmt(100*reliability.observed,2)}%였습니다. 이 소수 구간에서 큰 과대 추정이 나타났으며 기관 밖 확률 보정에 한계가 있습니다. 개별 동물의 입양 가능성이나 지원 효과로 해석하지 마세요.</div>`:'';
 const tables=splits.map((split,i)=>{const rows=metrics.filter(r=>r.split===split),comparison=lifecycleSummary.primary_comparison?.find(r=>r.split===split);return `<details ${i===0?'open':''}><summary>${esc(names[split]||split)} · ${Number(rows[0]?.n||0).toLocaleString('ko-KR')}건</summary><div class="table-wrap"><table><caption class="sr-only">90일 입양 기록 추정 비교. Brier는 낮을수록, AUC는 높을수록 좋습니다.</caption><thead><tr><th>모형</th><th>Brier ↓</th><th>AUC ↑</th><th>평균 추정</th><th>가중 관측</th></tr></thead><tbody>${rows.map(r=>`<tr><td>${esc(models[r.model])}</td><td>${fmt(r.brier)}</td><td>${fmt(r.auc,3)}</td><td>${fmt(100*r.predicted,1)}%</td><td>${fmt(100*r.observed,1)}%</td></tr>`).join('')}</tbody></table></div>${comparison?`<p class="metric-note">부스팅 − 집단 기준선의 Brier 차이: ${fmt(comparison.delta)} · 보호기관 단위 재표집 95% 구간 [${fmt(comparison.lo)}, ${fmt(comparison.hi)}]. 음수는 해당 지표의 감소를 뜻합니다. 기관 ${Number(comparison.clusters)}개, 가장 큰 기관의 비중 ${fmt(100*comparison.largest_cluster_fraction,1)}%. 기관 수가 적거나 한 기관에 집중되면 구간 해석에 한계가 있습니다. 탐색적 구간이며 다중 비교 보정은 하지 않았습니다.</p>`:''}</details>`;}).join('');
 return `<h3 class="research-results-heading">같은 90일 목표로 비교한 검증 결과</h3><p class="metric-note">실험 버전: ${esc(lifecycleSummary.version)} · 원자료 ${Number(lifecycleSummary.dataset?.rows||0).toLocaleString('ko-KR')}건, 분석 적격 ${Number(lifecycleSummary.dataset?.eligible||0).toLocaleString('ko-KR')}건. 아래 값은 수정일 근사 라벨을 사용한 사후 기록 실험입니다.</p><p class="metric-note">Brier는 확률 오차, AUC는 입양 기록 구분 능력입니다. 검열을 역확률 가중치로 반영합니다. 개별 동물의 실제 입양 확률 검증이나 외부 현장 검증을 뜻하지 않습니다. 모형별 탐색 예산은 동일하지 않으며 신경망 입력 비교는 같은 구조·예산으로 수행합니다. 연구 화면은 일관된 7상태 곡선을 표현하기 위해 사전 지정한 정형 앙상블을 사용하며 테스트 결과로 모형을 다시 고르지 않았습니다.</p>${reliabilityNote}${tables}`;
}
function researchPage() {
 const version=model.model_version || 'legacy_cox_62_features';
 return `<div class="container bottom-space page-enter"><div class="page-top"><div class="eyebrow"><span class="line"></span>RESEARCH & ACCOUNTABILITY</div><h1>도움이 되는 기능과, 아직 모르는 것.</h1><p>검토 업무를 정리하는 시제품과, 입소 시점의 공고 정보로 결과를 전망하는 모형을 함께 제공합니다.</p></div><section class="panel"><h2>우리가 해결하려는 문제</h2><p>많은 공고 속에서 확인할 정보와 후속 업무가 흩어집니다. 곁은 담당자가 검토 대상을 선택하고 정보 확인·업무 배정·예정일을 남기도록 돕습니다. 현재 입증한 것은 기능의 작동이며, 입양률 개선이나 보호 기간 단축 효과는 아직 현장에서 검증하지 않았습니다.</p></section><section class="panel research-block"><h2>입양 소요일과 기간별 결과, 무엇이 다른가요?</h2><p><strong>입양 소요일</strong>은 접수부터 실제 입양까지의 시간입니다. <strong>30·90·180일 이내의 결과</strong>는 정해진 시점까지 입양·반환·자연사·안락사·기증·방사 중 어떤 결과가 기록되었는지를 다룹니다. 기간별 결과는 해당 시점까지의 상태를 추적해 알 수 있다면 정확한 사건일 없이도 예측 문제로 만들 수 있습니다.</p><p>현재 자료는 최종 상태와 마지막 수정일만 남아 있어, 과거 30·90·180일 시점까지 어떤 사건이 발생했는지를 보장하지 못합니다. 마지막 수정일은 실제 입양일과 다를 수 있습니다. 최종 모형도 수정일 근사 기준의 기록 상태를 예측하며, 실제 입양 가능성이나 현재 보호 상태를 보장하지 않습니다.</p><p>공고 상태를 정기적으로 저장해 변경 구간을 남기고, 보호소의 실제 종료일을 연결해 검증해야 합니다. 특성도 처음 공고된 시점의 값인지 확인해야 합니다.</p></section><section class="panel research-block"><h2>최종 모형</h2><dl class="research-provenance"><div><dt>버전</dt><dd><code>${esc(v2Summary?.version||'v2_dtgbm')}</code></dd></div><div><dt>모형</dt><dd>이산시간 경쟁위험 그래디언트 부스팅(DT-GBM) · 입양·반환·자연사·안락사·기증의 누적발생확률</dd></div><div><dt>입력</dt><dd>입소 시점의 공고 항목 · 사진과 설명문은 사용하지 않음</dd></div><div><dt>우선순위</dt><dd>결과 전망 페이지가 위험 확률 순서를 제안 · 최종 선택은 담당자</dd></div></dl><p>결과 전망 페이지의 목록은 실제 공고가 아닌 합성 개체입니다. 낮은 입양 추정값은 지원이 필요하다는 신호로만 쓰며, 돌봄을 줄이는 근거로 쓰지 않습니다.</p>${v2Metrics()}<details><summary>이전 탐색 실험 · 정형 신경망 앙상블 (<code>${esc(version)}</code>)</summary><p class="metric-note">최종 모형을 정하기 전의 탐색 실험입니다. 분할·검열 처리·평가 건수가 최종 모형과 달라 위 표와 수치를 직접 비교할 수 없습니다. 이 워크스페이스의 표본 20건은 모델 점수로 정렬하지 않습니다.</p>${researchMetrics()}</details></section><section class="panel research-block"><h2>각 모델은 어떤 역할을 하나요?</h2><div class="table-wrap"><table><thead><tr><th>역할</th><th>쓰는 이유</th><th>해석 범위</th></tr></thead><tbody><tr><td>기준선 · 단순 모형</td><td>복잡한 모형이 실제로 나아졌는지 비교</td><td>같은 모집단·분할·지표로 평가</td></tr><tr><td>예측 모형 · 이산시간 경쟁위험 부스팅</td><td>검열과 경쟁 종료 사건을 반영해 기간별 확률을 함께 추정</td><td>수정일 근사 라벨의 연구 결과</td></tr><tr><td>생성 모형 · 합성 공고</td><td>실제 공고를 노출하지 않는 공개 데모와 재현</td><td>합성 10만 건 · 실제와의 판별기 AUC ${v2Summary?.synthetic?Number(v2Summary.synthetic.c2st_auc).toFixed(2):'0.52'} · 성능 향상에는 쓰지 않음</td></tr><tr><td>생성 모형 · 합성 이미지</td><td>입력 처리와 조건별 예시 점검 재료</td><td>합성 24장 · 관측 입양 라벨 없음 · 실증 학습·평가 제외</td></tr></tbody></table></div><p>합성 이미지는 종·연령대 묘사를 나눈 24장의 점검용 예시입니다. 실제 공고 사진이나 입양 결과를 대체하지 않습니다. 앱의 현재 예시 사진은 기존 자산이며 생성 이미지로 교체하지 않았습니다. 생성 모형은 결과 예측이나 담당자 자동 판단에 연결하지 않습니다.</p><h2>데이터와 운영의 원칙</h2><details open><summary>접수 당시 정보인지 확인되지 않았습니다</summary><p>공개 기록의 중성화·체중·설명 등이 종료 뒤 수정되었을 수 있습니다. 이 정보가 학습에 섞이면 실제 성능보다 높게 보일 수 있습니다. 접수 시점 자료를 확보해 전향적으로 평가해야 합니다.</p></details><details><summary>이미지 추가는 비교 실험으로 평가합니다</summary><p>설명문 추가 실험과 사진 추가 실험을 분리해 비교합니다. 사진 실험은 검증된 사진이 있는 동일 대상에서 정형 모델과 정형+사진 모델을 평가합니다. 사진의 누락·중복·게시 시점을 확인하고 실패한 사진의 동물 기록도 원자료와 전수 정형 실험에 유지합니다. 사진 비교에서는 양쪽 모형에 같은 포함 기준을 적용합니다. 이미지가 성능에 도움이 되는지와 공정하게 확보되었는지를 별도로 보고합니다.</p></details><details><summary>사회적 유용성은 어떻게 측정하나요?</summary><p>검토 누락 건수, 담당자 미배정 비율, 공고 확인 완료율, 검토 시간, 후속 업무 완료율을 현장에서 측정할 계획입니다. 현재는 기능 검증 단계이며 실제 사용자 실험이나 입양 효과 측정은 하지 않았습니다.</p></details><details><summary>돌봄을 제한하는 판단에 사용하지 않습니다</summary><p>모든 동물의 돌봄을 유지합니다. 예측은 가치·건강·성격을 판정하지 않으며 안락사·보호 중단·입소 거절에 사용하지 않습니다. 홍보·임시보호도 공식 공고와 현장 관찰을 확인한 뒤 검토합니다.</p></details><details><summary>저장 정보와 개인정보</summary><p>관심 목록·체크리스트·계획은 이 브라우저에만 저장됩니다. CSV는 외부 전송 없이 처리하고 원본은 새로고침 시 사라집니다. 계획은 기관에 자동 전달되지 않습니다. 공용 기기에서는 사용 후 저장 내용을 삭제하세요.</p><button class="btn btn-outline btn-small" data-clear-storage>이 브라우저의 저장 내용 삭제</button></details></section><div class="footer-ref"><a href="https://homeless.streamlit.app" target="_blank" rel="noopener noreferrer">homeless.streamlit.app</a> · <a href="https://github.com/CircusHan/HomelessAnimalAdoption" target="_blank" rel="noopener noreferrer">연구 코드와 실험 기록</a><br>공공데이터: <a href="https://www.data.go.kr/data/15098931/openapi.do" target="_blank" rel="noopener noreferrer">국가동물보호정보시스템 구조동물 조회 서비스</a> · 화면 사진: Unsplash 예시 이미지</div></div>`;
}
function getPlan(a) { return normalizePlan(plans[planKey(a)]); }
function planStatus(a) { return getPlan(a).status; }
function currentWorkRows() { return reviewRows(workspace,plans,{...workFilters,date:today()}); }

function shelterPage() {
 const selected=workspace.filter(a=>getPlan(a).reviewDate===today());
 return `<div class="container bottom-space page-enter"><div class="workspace-top"><div class="page-top"><div class="eyebrow"><span class="line"></span>SHELTER WORKSPACE · ${today()}</div><h1>오늘 확인하고, 다음 행동을 남겨요.</h1><p>목록에서 검토 대상을 선택한 뒤 상세 기록에서 담당자와 업무를 정하세요.</p></div><div class="workspace-actions"><label><input class="file-input" type="file" id="csv-upload" accept=".csv,text/csv"><span class="btn btn-primary btn-small">${icon('upload')}CSV 불러오기</span></label><button class="btn btn-outline btn-small" data-export>${icon('download')}현재 목록 내보내기</button></div></div><div class="demo-banner">${icon('info')}<span>${uploaded?'업로드 기록을 사용 중입니다. 파일은 이 브라우저에서만 처리합니다. 현재 보호·입양 가능 상태는 공식 공고에서 확인하세요.':'과거 연구 표본 20건으로 체험 중입니다. 현재 입양 가능한 동물 목록이 아니며 사진과 이름은 예시입니다.'}</span></div><div id="upload-error" role="alert"></div><div class="workspace-stats"><div class="workspace-stat"><div><span>전체 기록</span><strong>${workspace.length}<span> 건</span></strong></div>${icon('paw')}</div><div class="workspace-stat"><div><span>오늘 선택한 검토</span><strong id="today-count">${selected.length}<span> 건</span></strong></div>${icon('list')}</div><div class="workspace-stat"><div><span>오늘 목록 · 담당자 미배정</span><strong id="unassigned-count">${selected.filter(a=>!getPlan(a).owner).length}<span> 건</span></strong></div>${icon('hands')}</div></div><div class="workflow-inline"><span><b>1</b> 대상 선택</span><span><b>2</b> 공고와 누락 정보 확인</span><span><b>3</b> 담당자·일정 기록</span><span><b>4</b> CSV로 업무 인계</span></div><section class="work-filter-panel" aria-label="검토 목록 필터"><label>목록 범위<select id="workspace-scope">${[['all','전체 기록'],['today','오늘 검토 목록'],['missing','정보 누락 있음'],['unverified','공고 미확인']].map(([v,t])=>`<option value="${v}" ${workFilters.scope===v?'selected':''}>${t}</option>`).join('')}</select></label><label>동물 종류<select id="workspace-species"><option value="all">모든 종류</option><option value="개">강아지</option><option value="고양이">고양이</option></select></label><label>진행 상태<select id="workspace-status"><option value="all">모든 상태</option>${statusOptions.map(v=>`<option ${workFilters.status===v?'selected':''}>${v}</option>`).join('')}</select></label><label>정렬<select id="workspace-sort">${[['intake','기록 접수일 오래된 순'],['missing','누락 정보 많은 순'],['due','예정일 빠른 순']].map(([v,t])=>`<option value="${v}" ${workFilters.sort===v?'selected':''}>${t}</option>`).join('')}</select></label><label class="work-search">공고·품종·지역·담당자<input id="workspace-search" type="search" placeholder="목록에서 검색" value="${esc(workFilters.query)}"></label></section><div class="results-info"><span id="workspace-result-count" role="status">현재 조건 <strong>${currentWorkRows().length}</strong>건</span>${uploaded?'<button class="chip" data-restore-samples>연구 표본으로 돌아가기</button>':'<span>선택과 기록은 이 브라우저에만 저장됩니다.</span>'}</div><div class="table-wrap"><table class="review-table"><caption class="sr-only">담당자가 선택하는 일일 검토 목록과 정보 확인, 업무 계획</caption><thead><tr><th scope="col">오늘 검토</th><th scope="col">동물 기록</th><th scope="col">확인할 정보</th><th scope="col">담당자 · 다음 업무</th><th scope="col">상태 · 예정일</th><th scope="col">기록</th></tr></thead><tbody id="workspace-rows">${workspaceRows()}</tbody></table></div><p class="csv-help"><button class="text-link" data-template>CSV 예제 내려받기</button> · 최대 1,000건 / 2MB · UTF-8 · 현재 필터에 보이는 목록을 내보냅니다.<br>실제 연락처나 민감한 개인정보는 메모에 적지 마세요. 계획 저장은 기관 통보나 업무 실행을 뜻하지 않습니다.</p><div class="workspace-note"><strong>왜 이 목록이 필요한가요?</strong><br>정보가 빠진 기록과 담당자가 없는 업무를 드러내어 검토 누락과 인계의 불편을 줄이도록 설계했습니다. 접수일 정렬은 현재 보호 기간을 뜻하지 않습니다. 모델이 검토 대상을 자동 결정하지 않으며, 입양률 개선 효과는 아직 검증하지 않았습니다.</div><details><summary>CSV 형식과 처리 안내</summary><p>필수 열: <code>${REQUIRED.join(', ')}</code><br>종류는 개/고양이, 성별은 M/F/Q, 중성화는 Y/N/U, 60일 미만 여부는 0/1, 접수일은 YYYY-MM-DD입니다. 나이는 0~40세, 체중은 0.05~80kg의 숫자 또는 빈칸을 사용하세요. 공고 ID별 계획은 표본과 업로드를 구분해 저장합니다. 업로드 원본은 새로고침 시 사라지므로 계획 CSV를 따로 보관하세요.</p></details></div>`;
}
function workspaceRows() {
 const list=currentWorkRows();
 return list.length?list.map(a=>{const p=getPlan(a), missing=missingInformation(a);return `<tr><td><input type="checkbox" data-review-select="${esc(a.id)}" aria-label="${esc(a.id)} 오늘 검토 목록에 포함" ${p.reviewDate===today()?'checked':''}></td><td><div class="table-animal">${a.imported?icon(a.animal_type==='개'?'dog':'cat'):`<img src="${a.photo}" alt="예시 사진" width="38" height="38">`}<div><button class="table-record" data-work-detail="${esc(a.id)}">${esc(a.breed)} · ${ageLabel(a)}</button><small>${esc(shortRegion(a.sido))} · ${esc(a.intake_time)}</small><small>${esc(a.id)}</small></div></div></td><td><span class="record-badge ${p.verifiedCurrent?'confirmed':''}">${p.verifiedCurrent?'공고 확인 기록 있음':'현재 공고 미확인'}</span><small>${missing.length?'누락: '+missing.join(' · '):'기본 항목 입력됨'}</small></td><td><strong>${esc(p.owner||'담당자 미배정')}</strong><small>${esc(p.action)}</small></td><td><span class="record-badge ${p.status==='완료'?'confirmed':''}">${esc(p.status)}</span><small>${p.dueDate?esc(p.dueDate):'예정일 미정'}</small></td><td><button class="chip" data-work-detail="${esc(a.id)}">검토·기록</button></td></tr>`;}).join(''):'<tr><td colspan="6" class="work-empty">조건에 맞는 기록이 없습니다. 전체 기록에서 오늘 검토할 대상을 선택하거나 필터를 바꾸세요.</td></tr>';
}
function refreshWorkspace() {
 if(route!=='shelter')return;
 const focusedSelection=document.activeElement?.dataset?.reviewSelect;
 $('#workspace-rows').innerHTML=workspaceRows();
 if(focusedSelection){[...document.querySelectorAll('[data-review-select]')].find(el=>el.dataset.reviewSelect===focusedSelection)?.focus();}
 $('#workspace-result-count').innerHTML=`현재 조건 <strong>${currentWorkRows().length}</strong>건`;
 const selected=workspace.filter(a=>getPlan(a).reviewDate===today());
 $('#today-count').innerHTML=`${selected.length}<span> 건</span>`;
 $('#unassigned-count').innerHTML=`${selected.filter(a=>!getPlan(a).owner).length}<span> 건</span>`;
}

function showDetail(id, workspaceContext=false) {
 const a=(workspaceContext?workspace:animals).find(a=>a.id===id); if(!a){toast('해당 기록을 찾지 못했습니다.');return;}
 detailAnimal=a;const p=getPlan(a),missing=missingInformation(a);
 dialog.innerHTML=`<button class="dialog-close" data-close-dialog aria-label="상세 정보 닫기">${icon('close')}</button><div class="review-detail-header"><div><div class="section-label">REVIEW & NEXT ACTION · ${a.imported?'업로드 기록':'과거 연구 표본'}</div><h2 id="dialog-title">${esc(a.imported?a.breed:a.name)}의 기록을 확인해요.</h2><p>${esc(a.breed)} · ${ageLabel(a)} · ${esc(sexLabel(a.sex))}</p></div>${a.imported?'':`<img src="${a.photo}" alt="해당 동물의 실제 사진이 아닌 예시 사진" width="100" height="100">`}</div><div class="review-detail-grid"><section class="review-evidence"><h3>먼저 확인할 근거</h3><dl class="detail-specs"><div><dt>기록 접수일</dt><dd>${esc(a.intake_time)}</dd></div><div><dt>지역</dt><dd>${esc(a.sido)}</dd></div><div><dt>체중</dt><dd>${esc(a.weight_kg||'미상')}${a.weight_kg?'kg':''}</dd></div><div><dt>중성화 기록</dt><dd>${esc({Y:'완료',N:'미완료',U:'미상'}[a.neuter]||'미상')}</dd></div><div><dt>보호기관 기록</dt><dd>${esc(a.care_name||'미상')}</dd></div><div><dt>공고 ID</dt><dd class="record-id">${esc(a.id)}</dd></div></dl><div class="detail-message"><strong>${missing.length?'추가 확인할 정보: '+missing.join(', '):'기본 항목은 입력되어 있어요.'}</strong><br>현재 건강·행동·보호 상태는 이 자료만으로 알 수 없습니다. 접수일부터 오늘까지를 실제 보호 기간으로 계산하지 않습니다.</div><a class="btn btn-primary official-link" href="https://www.animal.go.kr" target="_blank" rel="noopener noreferrer">현재 공식 공고 확인 ↗</a> <button class="btn btn-outline btn-small" data-copy-id="${esc(a.id)}">공고 ID 복사</button><p class="detail-disclaimer">공식 시스템에서 공고 ID로 확인해 주세요. ${a.imported?'':'사진과 이름은 예시이며 과거 공고는 종료되었을 수 있습니다. '}공고를 열었다고 확인 완료로 자동 기록하지 않습니다.</p><details><summary>연구 모델과 이 기록</summary><p>원인별 30·90·180일 확률은 최종 모형(<code>${esc(v2Summary?.version||'v2_dtgbm')}</code>)이 연결된 결과 전망 페이지에서 같은 특성을 입력해 확인할 수 있습니다. 수정일로 종료 시점을 근사한 자료로 학습했으며, 추정값은 지원 효과·동물의 가치·실제 보호 기간을 뜻하지 않습니다. 검토 대상과 업무는 담당자가 정합니다.</p><p><a class="btn btn-outline btn-small" href="https://homeless.streamlit.app/?page=prognosis" target="_blank" rel="noopener noreferrer">결과 전망 페이지 열기 ↗</a></p></details></section><section class="review-form-panel"><h3>다음 행동 기록</h3><p>저장은 계획을 남기는 단계입니다. 홍보나 기관 연락은 자동 실행되지 않습니다.</p><form id="review-form"><label class="review-check"><input name="selected" type="checkbox" ${p.reviewDate===today()?'checked':''}>오늘 검토 목록에 포함</label><div class="review-form-grid"><label>담당자 별칭<input name="owner" maxlength="40" placeholder="예: 홍보 담당 A" value="${esc(p.owner)}"></label><label>예정일<input name="dueDate" type="date" value="${esc(p.dueDate)}"></label><label>다음 업무<select name="action">${REVIEW_ACTIONS.map(v=>`<option ${p.action===v?'selected':''}>${v}</option>`).join('')}</select></label><label>진행 상태<select name="status">${statusOptions.map(v=>`<option ${p.status===v?'selected':''}>${v}</option>`).join('')}</select></label></div><label class="review-check"><input name="verifiedCurrent" type="checkbox" ${p.verifiedCurrent?'checked':''}>공식 공고의 현재 상태를 직접 확인했어요</label>${p.verifiedAt?`<p class="form-hint">확인 기록: ${esc(new Date(p.verifiedAt).toLocaleString('ko-KR'))} · 이후 상태는 다시 확인하세요.</p>`:''}<label>확인 내용 · 후속 메모<textarea name="note" maxlength="600" rows="3" placeholder="예: 현재 공고 확인 후, 건강·행동 정보를 담당 기관에 확인할 예정">${esc(p.note)}</textarea></label><p class="form-hint">실명·전화번호 등 민감한 개인정보는 적지 마세요.</p><button class="btn btn-primary" type="submit">${icon('check')}검토 기록 저장</button><p id="review-save-status" class="form-hint" role="status">${p.updatedAt?'마지막 저장: '+esc(new Date(p.updatedAt).toLocaleString('ko-KR')):'아직 저장한 검토 기록이 없습니다.'}</p></form></section></div>${a.imported?'':`<div class="review-detail-footer"><button class="btn btn-outline btn-small detail-save ${saved.has(id)?'saved':''}" data-save="${esc(id)}" aria-pressed="${saved.has(id)}">${icon('heart')}${saved.has(id)?'관심 저장됨':'관심 저장'}</button><button class="btn btn-outline btn-small" data-share="${esc(id)}">${icon('share')}프로젝트 공유</button><p id="share-fallback" hidden><label>프로젝트 소개 링크<input id="share-url" type="text" readonly></label></p></div>`}`;
 if(!dialog.open)dialog.showModal();
}
function download(name, content, type='text/csv;charset=utf-8') {const url=URL.createObjectURL(new Blob([content],{type}));const a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function exportPlan() {
 const rows=currentWorkRows();
 download('gyeot-review-plan-'+today()+'.csv',reviewCSV(rows,plans,today()));
 toast(`현재 목록 ${rows.length}건의 검토 계획을 내려받았습니다.`);
}
function downloadTemplate() {const sample=animals[0];download('gyeot-sample.csv','\uFEFF'+[REQUIRED,REQUIRED.map(k=>sample[k])].map(row=>row.map(csvCell).join(',')).join('\r\n'));}
async function uploadCSV(file) {
 if(!file)return;
 const error=message=>{const box=$('#upload-error');if(box){box.className='upload-error';box.textContent=message;}};
 if(file.size>2*1024*1024){error('파일 크기는 2MB 이하여야 합니다.');return;}
 try { const buffer=await file.arrayBuffer();const text=new TextDecoder('utf-8',{fatal:true}).decode(buffer);const rows=parseCSV(text);workspace=enrich(rows,true);uploaded=true;render();toast(`${rows.length}건을 검토 목록으로 불러왔습니다. 원본은 서버에 전송되지 않았습니다.`); }
 catch(e){error(e instanceof TypeError?'UTF-8 형식의 CSV 파일로 저장한 뒤 다시 올려 주세요.':e.message);}
}
function render() {
 main.innerHTML=({home:homePage,animals:()=>animalsPage(false),saved:()=>animalsPage(true),help:helpPage,research:researchPage,shelter:shelterPage}[route]||homePage)();
 document.querySelectorAll('[data-nav]').forEach(a=>{a.classList.toggle('active',a.dataset.nav===route);if(a.dataset.nav===route)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
 if(['animals','saved'].includes(route))renderAnimalResults();
 if(route==='help')updateCheckProgress();
 if(route==='shelter')$('#workspace-species').value=workFilters.species;
 document.title=({home:'곁 — 모든 기다림에, 가족을',animals:'기록 살펴보기 · 곁',saved:'관심 동물 · 곁',help:'함께 돕기 · 곁',research:'곁의 데이터',shelter:'보호소 워크스페이스 · 곁'}[route]);
}
function handleRoute() {
 const [page,arg]=(EMBED ? embeddedRoute : location.hash).replace(/^#\/?/,'').split('/');
 if(page==='main'){main.focus();return;}
 route=['home','animals','saved','help','research','shelter'].includes(page)?page:'home';
 if(route==='help'&&Object.hasOwn(checklists,arg))helpTab=arg;
 if(dialog.open)dialog.close();
 render();window.scrollTo({top:0,behavior:'instant'});
 if(route==='animals'&&arg)showDetail(decodeURIComponent(arg));
}

document.addEventListener('click',async event=>{
 const target=event.target.closest('button,a');if(!target)return;
 if(EMBED && target.tagName==='A' && target.getAttribute('href')?.startsWith('#')){event.preventDefault();embeddedRoute=target.getAttribute('href').slice(1);handleRoute();return;}
 if(target.dataset.save){toggleSave(target.dataset.save);return;}
 if(target.dataset.detail){showDetail(target.dataset.detail);return;}
 if(target.dataset.workDetail){showDetail(target.dataset.workDetail,true);return;}
 if(target.dataset.copyId){try{await navigator.clipboard.writeText(target.dataset.copyId);toast('공고 ID를 복사했습니다. 공식 시스템에서 확인해 주세요.');}catch{toast('복사가 허용되지 않았습니다. 위 공고 ID를 직접 선택해 복사해 주세요.');}return;}
 if(target.hasAttribute('data-close-dialog')){dialog.close();return;}
 if(target.dataset.species){filters.species=target.dataset.species;document.querySelectorAll('[data-species]').forEach(b=>{b.classList.toggle('active',b.dataset.species===filters.species);b.setAttribute('aria-pressed',String(b.dataset.species===filters.species));});if(route==='home')$('#home-animals').innerHTML=homeAnimals();else renderAnimalResults();return;}
 if(target.hasAttribute('data-reset-filters')){filters={species:'all',query:'',region:'all',priority:false,sort:'recent'};render();return;}
 if(target.dataset.helpTab){helpTab=target.dataset.helpTab;render();return;}
 if(target.hasAttribute('data-export')){exportPlan();return;}
 if(target.hasAttribute('data-template')){downloadTemplate();return;}
 if(target.hasAttribute('data-restore-samples')){workspace=animals;uploaded=false;render();return;}
 if(target.hasAttribute('data-clear-storage')){if(confirm('이 브라우저의 관심 동물, 준비 체크, 지원 계획을 모두 삭제할까요?')){saved.clear();checks={};plans={};for(const key of ['saved','checks','plans'])try{localStorage.removeItem('gyeot-'+key);}catch{}updateSavedCount();toast('이 브라우저의 저장 내용을 삭제했습니다.');}return;}
 if(target.dataset.share){const url=new URL(EMBED?.appUrl || location.href);if(EMBED){url.searchParams.set('animal',target.dataset.share);url.hash='';}else{url.hash=`animals/${encodeURIComponent(target.dataset.share)}`;}try{await navigator.clipboard.writeText(`곁 — 유기동물 지원 연구 프로젝트 (과거 표본·예시 사진, 실제 입양 공고 아님)\n${url.href}`);toast('연구 표본임을 표시한 소개 링크를 복사했습니다.');}catch{$('#share-fallback').hidden=false;$('#share-url').value=url.href;$('#share-url').select();toast('표시된 소개 링크를 직접 복사해 주세요.');}return;}
});
document.addEventListener('input',event=>{if(event.target.id==='animal-search'){filters.query=event.target.value;renderAnimalResults();}if(event.target.id==='workspace-search'){workFilters.query=event.target.value;refreshWorkspace();}});
document.addEventListener('submit',event=>{
 if(event.target.id!=='review-form'||!detailAnimal)return;
 event.preventDefault();
 const data=new FormData(event.target),previous=getPlan(detailAnimal);
 const selected=data.has('selected');
 const plan=normalizePlan({...previous,owner:data.get('owner').trim(),dueDate:data.get('dueDate'),action:data.get('action'),status:data.get('status'),note:data.get('note').trim(),verifiedCurrent:data.has('verifiedCurrent'),verifiedAt:data.has('verifiedCurrent')?(previous.verifiedCurrent?previous.verifiedAt:new Date().toISOString()):'',reviewDate:selected?today():(previous.reviewDate===today()?'':previous.reviewDate),updatedAt:new Date().toISOString()});
 plans[planKey(detailAnimal)]=plan;
 const persisted=writeStore('plans',plans);
 $('#review-save-status').textContent=persisted?'이 브라우저에 검토 기록을 저장했습니다. 기관에 전송되지는 않습니다.':'현재 화면에만 기록했습니다. 브라우저 저장이 불가능하므로 CSV로 보관하세요.';
 refreshWorkspace();
});
document.addEventListener('change',event=>{
 const target=event.target;
 if(target.id==='region-filter'){filters.region=target.value;renderAnimalResults();}
 if(target.id==='animal-sort'){filters.sort=target.value;renderAnimalResults();}
 if(target.dataset.check){checks[target.dataset.check]=target.checked;writeStore('checks',checks);updateCheckProgress();}
 if(target.dataset.reviewSelect){const a=workspace.find(a=>a.id===target.dataset.reviewSelect);if(a){const p=getPlan(a);plans[planKey(a)]={...p,reviewDate:target.checked?today():'',updatedAt:new Date().toISOString()};writeStore('plans',plans);refreshWorkspace();}}
 const field={'workspace-species':'species','workspace-status':'status','workspace-scope':'scope','workspace-sort':'sort'}[target.id];
 if(field){workFilters[field]=target.value;refreshWorkspace();}
 if(target.id==='csv-upload'){uploadCSV(target.files[0]);target.value='';}
});
dialog.addEventListener('click',event=>{if(event.target===dialog){const box=dialog.getBoundingClientRect();if(event.clientX<box.left||event.clientX>box.right||event.clientY<box.top||event.clientY>box.bottom)dialog.close();}});
window.addEventListener('hashchange',handleRoute);
for(const element of document.querySelectorAll('[data-icon]'))element.innerHTML=icon(element.dataset.icon);
updateSavedCount();
try {
 let data;
 if(EMBED){data=[EMBED.model,EMBED.animals];lifecycleSummary=EMBED.lifecycleSummary||null;v2Summary=EMBED.v2Summary||null;}
 else{
  const responses=await Promise.all([fetch('data/model.json'),fetch('data/animals.json')]);
  if(responses.some(r=>!r.ok))throw new Error('데이터 파일을 불러오지 못했습니다.');
  data=await Promise.all(responses.map(r=>r.json()));
  try { const summaryResponse=await fetch('data/lifecycle_summary.json');if(summaryResponse.ok)lifecycleSummary=await summaryResponse.json(); } catch {}
  try { const v2Response=await fetch('data/v2_summary.json');if(v2Response.ok)v2Summary=await v2Response.json(); } catch {}
 }
 model=data[0];animals=enrich(data[1]);workspace=animals;handleRoute();
} catch(error) {
 main.innerHTML=`<div class="container section"><div class="empty-state">${icon('info')}<h1>데이터를 불러오지 못했어요.</h1><p>페이지를 새로고침해 주세요. 파일을 직접 열었다면 안내된 로컬 서버로 접속해 주세요.</p><button class="btn btn-primary" id="retry-load">다시 불러오기</button></div></div>`;$('#retry-load').onclick=()=>location.reload();console.error(error);
}
