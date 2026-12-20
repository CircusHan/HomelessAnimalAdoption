"""곁(Gyeot) v2 — 입소 시점 결과 전망과 지원 우선순위.  실행: streamlit run v2/app/app.py
목록의 동물은 모두 합성 데이터이며 실제 공고가 아니다."""
import json, pickle, sys
from pathlib import Path
import altair as alt, numpy as np, pandas as pd, streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / 'src'))
from survival import EDGES, J, K, cif_from_hazard            # noqa: E402

CAUSES = ['입양', '반환', '자연사', '안락사', '기증·방사']
PALETTE = {'입양': '#2e9d6a', '반환': '#3b7dd8', '자연사': '#8a8f98', '안락사': '#d9534f', '기증·방사': '#9b6bd3', '보호 지속': '#e9ecef'}
LABEL = {'species': '축종', 'breed': '품종', 'sex': '성별', 'neuter': '중성화', 'sido': '시도', 'org': '관할 지자체', 'agency': '보호소',
         'age_years': '나이', 'under_60d': '60일 미만', 'weight_kg': '체중', 'color': '모색', 'month': '입소 월', 'dow': '입소 요일',
         'notice_lag': '공고 지연', 'agency_load_30d': '보호소 최근 30일 입소 수'}
st.set_page_config(page_title='곁 — 결과 전망과 지원 우선순위', layout='wide')


@st.cache_resource
def load():
    model = pickle.load(open(APP / 'model/model_gbm.pkl', 'rb'))
    opts = json.loads((APP / 'model/options.json').read_text())
    demo = pd.read_csv(APP / 'model/demo_animals.csv', dtype={'agency': str})
    return model, opts, demo


def prognosis(model, df, elapsed=None):
    """CIF per cause on the interval grid; if `elapsed` days in care are given, condition on still being in care."""
    cif, surv = cif_from_hazard(model.hazard(df))
    if elapsed is None:
        return cif, surv
    j0 = np.searchsorted(EDGES, np.asarray(elapsed), side='right')            # intervals already survived
    idx = np.arange(len(df))
    c0 = np.where((j0 > 0)[:, None], cif[idx, np.maximum(j0 - 1, 0)], 0.0)
    s0 = np.where(j0 > 0, surv[idx, np.maximum(j0 - 1, 0)], 1.0)
    cond = np.clip((cif - c0[:, None, :]) / s0[:, None, None], 0, 1)
    cond[np.arange(J)[None, :] < j0[:, None]] = 0
    return cond, np.clip(surv / s0[:, None], 0, 1)


def action(p):
    if p['자연사'] >= 0.40: return '의료 처치·수유 임시보호 연계'
    if p['안락사'] >= 0.30 and p['입양'] < 0.25: return '입양 홍보·타 기관 이송 검토'
    if p['반환'] >= 0.30: return '소유자 확인(내장칩·전단) 우선'
    if p['입양'] < 0.15: return '프로필 보강(사진·설명) 후 재공고'
    return '일반 공고 유지'


def factors(model, row):
    names = model.enc.names + ['interval']
    c = np.mean([model.contrib(row, j)[0][:-1] for j in range(4, 10)], axis=0)      # days 11-90, adoption hazard
    s = pd.Series(c, index=names).drop('interval')
    color = s[[n for n in s.index if n.startswith('color_')]].sum()
    s = s[[n for n in s.index if not n.startswith('color_')]]; s['color'] = color
    s.index = [LABEL.get(n, n) for n in s.index]
    return s.reindex(s.abs().sort_values(ascending=False).index)[:7]


model, opts, demo = load()
agencies = pd.DataFrame(opts['agencies']).sort_values(['sido', 'name'])
st.markdown('''<style>header[data-testid="stHeader"]{display:none} .block-container{padding-top:1.2rem;padding-bottom:1rem;max-width:1400px}
h1{font-size:1.7rem !important;padding-bottom:.2rem} h3{font-size:1.15rem !important;padding-top:.2rem}
div[data-testid="stMetricValue"]{font-size:1.7rem}</style>''', unsafe_allow_html=True)
st.title('곁 — 입소 시점 결과 전망과 지원 우선순위')
st.caption('공공 공고 항목만으로 입양·반환·자연사·안락사·기증의 누적발생확률을 함께 예측한다. 예측은 사람의 판단을 돕는 참고값이며, '
           '목록의 동물은 실제 공고가 아닌 합성 데이터이다.')
if st.query_params.get('page') == 'prognosis':                                   # embedded in the Gyeot site
    st.markdown('<a href="?" target="_self">← 곁 홈</a> · <a href="?page=notebook" target="_self">데이터 사이언스 노트북</a>', unsafe_allow_html=True)
VIEWS = ['① 입소 등록과 결과 전망', '② 보호소별 우선 지원 목록']
view_name = st.radio('화면', VIEWS, index=1 if st.query_params.get('view') == 'list' else 0, horizontal=True, label_visibility='collapsed')

if view_name == VIEWS[0]:
    left, right = st.columns([1, 2.2], gap='large')
    with left:
        st.subheader('입소 정보')
        sido = st.selectbox('시도', sorted(agencies.sido.unique()), index=sorted(agencies.sido.unique()).index('경기도'))
        sub = agencies[agencies.sido == sido]
        ag_name = st.selectbox('보호소', sub.name.tolist())
        ag = sub[sub.name == ag_name].iloc[0]
        c1, c2 = st.columns(2)
        species = c1.selectbox('축종', ['개', '고양이'])
        breed = c2.selectbox('품종', opts['breeds'][species])
        sex = c1.selectbox('성별', ['M', 'F', 'Q'], format_func={'M': '수컷', 'F': '암컷', 'Q': '미상'}.get)
        neuter = c2.selectbox('중성화', ['N', 'Y', 'U'], format_func={'N': '아니오', 'Y': '예', 'U': '미상'}.get)
        age = c1.number_input('나이(세)', 0, 20, 1)
        weight = c2.number_input('체중(kg)', 0.1, 60.0, float(opts['weight_median'][species]), step=0.1)
        under60 = st.checkbox('생후 60일 미만', value=False)
        colors = st.multiselect('모색', ['white', 'black', 'brown', 'yellow', 'gray', 'tricolor', 'tabby', 'spotted'], ['white', 'brown'],
                                format_func={'white': '흰색', 'black': '검정', 'brown': '갈색', 'yellow': '황색·크림', 'gray': '회색',
                                             'tricolor': '삼색', 'tabby': '고등어·줄무늬', 'spotted': '얼룩'}.get)
        date = st.date_input('입소일', pd.Timestamp('2025-03-12'))
        elapsed = st.slider('보호 경과일(0 = 입소 당일 전망)', 0, 60, 0)
    row = pd.DataFrame([{'species': species, 'breed': breed, 'sex': sex, 'neuter': neuter, 'sido': sido, 'org': ag.org, 'agency': ag.agency,
                         'age_years': float(age), 'under_60d': int(under60), 'weight_kg': weight,
                         **{f'color_{k}': int(k in colors) for k in ['white', 'black', 'brown', 'yellow', 'gray', 'tricolor', 'tabby', 'spotted']},
                         'color_n': len(colors), 'month': date.month, 'dow': pd.Timestamp(date).dayofweek, 'notice_lag': 0.0,
                         'agency_load_30d': float(ag.load)}])
    cif, surv = prognosis(model, row, np.array([elapsed]) if elapsed else None)
    with right:
        st.subheader('결과 전망' + (f' — 보호 {elapsed}일 경과 시점 조건부' if elapsed else ' — 입소 시점'))
        j30, j90, j180 = 6, 9, 11
        m = st.columns(4)
        m[0].metric('90일 내 입양', f'{cif[0, j90, 0]:.0%}', help='경쟁 사건을 반영한 누적발생확률')
        m[1].metric('90일 내 안락사', f'{cif[0, j90, 3]:.0%}')
        m[2].metric('90일 내 자연사', f'{cif[0, j90, 2]:.0%}')
        m[3].metric('180일 후에도 보호 중', f'{surv[0, j180]:.0%}')
        long = pd.DataFrame([{'일': int(EDGES[j]), '결과': CAUSES[k], '확률': float(cif[0, j, k]), 'ord': k} for j in range(J) for k in range(K)]
                            + [{'일': int(EDGES[j]), '결과': '보호 지속', '확률': float(surv[0, j]), 'ord': K} for j in range(J)])
        chart = alt.Chart(long).mark_area(interpolate='step-after').encode(
            x=alt.X('일:Q', title='입소 후 경과일', scale=alt.Scale(domain=[0, 180])),
            y=alt.Y('확률:Q', stack='normalize', title='누적 확률', axis=alt.Axis(format='%')),
            color=alt.Color('결과:N', scale=alt.Scale(domain=list(PALETTE), range=list(PALETTE.values())), legend=alt.Legend(orient='top', title=None)),
            order='ord:Q', tooltip=['일', '결과', alt.Tooltip('확률:Q', format='.1%')]).properties(height=250)
        st.altair_chart(chart, use_container_width=True)
        p90 = dict(zip(CAUSES, cif[0, j90]))
        a, b = st.columns([1, 1.2])
        with a:
            st.markdown('**권장 조치(규칙 기반)**'); st.info(action(p90))
            tbl = pd.DataFrame({'30일': cif[0, j30], '90일': cif[0, j90], '180일': cif[0, j180]}, index=CAUSES)
            st.dataframe(tbl.style.format('{:.1%}'), use_container_width=True)
        with b:
            st.markdown('**입양 위험률을 높이거나 낮춘 요인** (TreeSHAP, 11–90일 평균)')
            f = factors(model, row).reset_index(); f.columns = ['요인', '기여']
            bar = alt.Chart(f).mark_bar().encode(x=alt.X('기여:Q', title='입양 위험률 log-odds 기여'), y=alt.Y('요인:N', sort=None, title=None, axis=alt.Axis(labelOverlap=False, labelLimit=200)),
                                                 color=alt.condition(alt.datum.기여 > 0, alt.value('#2e9d6a'), alt.value('#d9534f'))).properties(height=210)
            st.altair_chart(bar, use_container_width=True)

else:
    c1, c2, c3, c4 = st.columns([1.1, 1.6, 1.3, 1])
    sido2 = c1.selectbox('시도 ', sorted(agencies.sido.unique()), index=sorted(agencies.sido.unique()).index('경기도'))
    sub2 = agencies[agencies.sido == sido2]
    name2 = c2.selectbox('보호소 ', sub2.name.tolist())
    crit = c3.selectbox('정렬 기준', ['90일 내 안락사 위험(높은 순)', '90일 내 입양 가능성(낮은 순)', '90일 내 자연사 위험(높은 순)'])
    cap = c4.number_input('이번 주 지원 가능 수', 1, 40, 8)
    code = sub2[sub2.name == name2].agency.iloc[0]
    cur = demo[demo.agency == code].reset_index(drop=True)
    cifc, survc = prognosis(model, cur, cur.days_in_care.values)
    P = pd.DataFrame(cifc[:, 9, :], columns=CAUSES)
    key = {'90일 내 안락사 위험(높은 순)': -P['안락사'], '90일 내 입양 가능성(낮은 순)': P['입양'], '90일 내 자연사 위험(높은 순)': -P['자연사']}[crit]
    view = pd.DataFrame({'관리번호': cur.tag, '축종': cur.species, '품종': cur.breed, '나이': cur.age_years, '체중(kg)': cur.weight_kg,
                         '보호 경과일': cur.days_in_care, '입양': P['입양'], '반환': P['반환'], '자연사': P['자연사'], '안락사': P['안락사'],
                         '권장 조치': [action(r) for r in P.to_dict('records')]}).assign(_k=key.values).sort_values('_k').drop(columns='_k').reset_index(drop=True)
    view.insert(0, '우선 지원', view.index < cap)
    k = st.columns(4)
    k[0].metric('현재 보호 중(합성)', f'{len(view)}마리'); k[1].metric('평균 90일 입양 확률', f'{P["입양"].mean():.0%}')
    k[2].metric('안락사 위험 30% 이상', f'{int((P["안락사"] >= 0.3).sum())}마리'); k[3].metric('자연사 위험 40% 이상', f'{int((P["자연사"] >= 0.4).sum())}마리')
    st.caption('확률은 각 동물이 현재까지 보호 중이라는 조건에서 다시 계산한 90일 시점 누적발생확률이다. 체크된 행이 이번 주 우선 지원 대상이다.')
    prog = lambda: st.column_config.ProgressColumn(format='percent', min_value=0, max_value=1)
    st.dataframe(view, use_container_width=True, height=560, hide_index=True,
                 column_config={c: prog() for c in ['입양', '반환', '자연사', '안락사']} | {'나이': st.column_config.NumberColumn(format='%d세')})
    st.download_button('우선 지원 목록 CSV 내려받기', view[view['우선 지원']].to_csv(index=False).encode('utf-8-sig'), 'priority_list.csv', 'text/csv')
