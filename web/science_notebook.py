"""Aggregate-only notebook UI; the web process never opens private source rows."""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

REPORT_PATH = Path(__file__).parent / 'data' / 'science_notebook.json'
REPO = 'https://github.com/CircusHan/HomelessAnimalAdoption'
PUBLIC_URL = 'https://homeless.streamlit.app/?page=notebook'
GREEN, GOLD = '#244d3f', '#bf8750'
FIELDS = {
    'age_years': '연령 (년)', 'weight_kg': '체중 (kg)',
    'duration_days': '수정일 기반 기간 (일)', 'animal_type': '축종',
    'sex': '성별', 'neuter': '중성화 기록', 'sido': '지역',
    'breed': '품종', 'under_60d': '60일 미만 표기', 'outcome_type': '최종 상태',
    'age_group': '연령 구간', 'weight_group': '체중 구간',
    'intake_month': '접수 월', 'intake_year': '접수 연도',
    'adopted': '최종 입양 상태', 'text_length': '설명문 길이',
}
COLS = {
    'cohort': '분석 대상', 'feature': '피처', 'count': '건수', 'missing': '결측',
    'mean': '평균', 'std': '표준편차', 'min': '최솟값', 'p25': '25%',
    'median': '중앙값', 'p75': '75%', 'max': '최댓값', 'bin': '구간',
    'value': '값', 'n': '전체 건수', 'adopted': '입양 상태 건수',
    'rate': '입양 상태 비율', 'ci_low': '95% 하한', 'ci_high': '95% 상한',
    'field': '필드', 'label': '항목', 'role': '역할', 'description': '설명',
    'before_missing': '정제 전 결측', 'after_missing': '정제 후 결측', 'total': '분모',
    'step': '단계', 'rule': '처리 규칙', 'affected': '해당 건수', 'meaning': '해석',
    'before': '정제 전 (합성 예시)', 'after': '정제 후', 'note': '설명',
    'split': '분할', 'agencies': '기관 수', 'effect_size': 'Cramér V',
    'method': '계산 방법', 'caveat': '해석 주의', 'sido': '지역',
    'excluded': '제외 건수', 'excluded_fraction': '제외 비율',
    'parsed_before_missing': '수치 해석 후 결측', 'missing_fraction': '결측 비율',
    'distinct': '고유 값 수', 'feature_x': '피처 A', 'feature_y': '피처 B', 'r': 'Spearman ρ',
}
COHORTS = {'raw': '정제 전 · 범위 검사 전 수치 해석', 'clean_all': '정제 후 · 전체 행 보존',
           'eligible': '정제 후 · 시간 분석 적격'}
SECTIONS = [
    ('source', '01', '데이터와 분석 질문'), ('explore', '02', '원본과 분포 탐색'),
    ('quality', '03', '문제점 진단'), ('cleaning', '04', '정제 과정'),
    ('comparison', '05', '정제 전후 비교'), ('relationships', '06', '통계와 피처 관계'),
    ('features', '07', '중요 피처 탐색'), ('validation', '08', '분할·사진·해석의 한계'),
    ('reproduce', '09', '코드와 재현'),
]


def load_report() -> dict:
    return json.loads(REPORT_PATH.read_text(encoding='utf-8'))


def build_notebook(report: dict) -> bytes:
    """Create an executable nbformat 4 notebook containing only public aggregates."""
    cells = []

    def markdown(source):
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': source.splitlines(True)})

    def code(source):
        cells.append({'cell_type': 'code', 'metadata': {}, 'source': source.splitlines(True),
                      'execution_count': None, 'outputs': []})

    markdown('# 곁 · 데이터 사이언스 노트북\n\n'
             '2026-12-20 재수집 고정본의 공개 집계 분석입니다. 원자료 행·설명문·연락처는 포함하지 않습니다. '
             'Run All로 아래 표와 그래프를 재현할 수 있습니다. 원자료 정제 재실행에는 로컬 비공개 자료가 필요합니다.\n\n'
             f'[웹 노트북]({PUBLIC_URL}) · [전체 집계 코드]({REPO}/blob/main/research/notebook_export.py)\n\n'
             '**최종 입양 상태 비율은 미래 입양 확률이 아니며, 수정일 기반 기간은 검증된 실제 입양 소요시간이 아닙니다.**')
    code('import json\nimport pandas as pd\nimport matplotlib.pyplot as plt\n'
         'from IPython.display import display\n\n'
         'report = json.loads(' + repr(json.dumps(report, ensure_ascii=False, allow_nan=False)) + ')\n'
         "display(pd.Series(report['meta'], name='value').to_frame())")
    markdown('## 1. 원본 구조와 분포\n공개 집계는 전체 고정본과 시간 분석 적격 집합을 구분합니다.')
    code("display(pd.DataFrame(report['dictionary']))\n"
         "display(pd.DataFrame(report['descriptive']))\n"
         "categorical = pd.DataFrame(report['categorical'])\ndisplay(categorical)\n"
         "if not categorical.empty:\n"
         "    sample = categorical[(categorical['cohort'] == categorical.iloc[0]['cohort']) & "
         "(categorical['feature'] == categorical.iloc[0]['feature'])]\n"
         "    sample.set_index('value')['count'].plot.bar(title='Category counts')\n    plt.show()")
    markdown('## 2. 품질 진단과 정제\n건수는 규칙별로 중복될 수 있습니다. 정제 예시는 실제 개별 기록이 아닌 합성 예시입니다.')
    code("display(pd.DataFrame(report['quality']))\n"
         "display(pd.DataFrame(report['cleaning_steps']))\n"
         "display(pd.DataFrame(report['examples']))")
    markdown('## 3. 정제 전후 비교\n결측으로 바꾸는 것은 정보의 복원이 아닙니다. 같은 원자료 행에서의 값 정제와 시간 분석 적격성 제외를 구분하세요.')
    code("display(pd.DataFrame(report['missingness']))\n"
         "display(pd.DataFrame(report['descriptive']))\n"
         "display(pd.DataFrame(report['region_exclusions']))")
    markdown('## 4. 그룹 통계와 수치형 관계\n95% Wilson 구간은 이항 비율의 단순 불확실성 요약입니다. '
             '보호기관 군집·관측기간 차이·교란·다중비교를 보정하지 않았습니다.')
    code("display(pd.DataFrame(report['associations']))\n"
         "display(pd.DataFrame(report['correlations']))")
    markdown('## 5. 중요 피처 탐색\nCramér V는 단변량 연관 강도입니다. 모델의 예측 중요도나 인과효과가 아닙니다. '
             '검증된 입소 시점 특징을 확보한 뒤 시간·기관을 분리한 검증에서 피처 기여를 평가해야 합니다.')
    code("ranking = pd.DataFrame(report['feature_ranking']).sort_values('effect_size', ascending=False)\n"
         "display(ranking)\n"
         "if not ranking.empty:\n"
         "    ranking.set_index('feature')['effect_size'].sort_values().plot.barh(title='Cramer V association')\n    plt.show()")
    markdown('## 6. 검증 분할과 한계')
    code("display(pd.DataFrame(report['splits']))\n"
         "display(pd.json_normalize(report['photos']))\n"
         "for limitation in report['limitations']:\n    print('-', limitation)")
    markdown('## 7. 원자료 처리 코드\n다음은 집계 생성기의 실제 처리 코드입니다. '
             '이 공개 노트북에서 원자료를 대신 생성하거나 가공하지 않습니다. 전체 코드는 저장소를 참고하세요.')
    for item in report.get('code', []):
        markdown(f"### {item['title']}\n```python\n{item['source']}\n```")
    notebook = {'nbformat': 4, 'nbformat_minor': 4, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.13'},
    }, 'cells': cells}
    return json.dumps(notebook, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def _table(rows, **kwargs):
    frame = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if frame.empty:
        st.info('이 고정본에 해당 집계가 없습니다.')
        return
    for col in ('feature', 'field'):
        if col in frame:
            frame[col] = frame[col].map(lambda x: FIELDS.get(x, x))
    if 'cohort' in frame:
        frame['cohort'] = frame['cohort'].map(lambda x: COHORTS.get(x, x))
    st.dataframe(frame.rename(columns=COLS), hide_index=True, width='stretch', **kwargs)


def _section(anchor, number, title, subtitle):
    st.divider()
    st.caption(f'NOTEBOOK / {number}')
    st.header(title, anchor=anchor)
    st.write(subtitle)


def _bar(frame, category, value='count', horizontal=False):
    if frame.empty:
        st.info('선택한 조건에 해당하는 집계가 없습니다.')
        return
    labels = {'count': '건수', 'value': '범주', 'bin': '구간', 'label': '항목',
              'effect_size': 'Cramér V', 'rate': '최종 입양 상태 비율'}
    if horizontal:
        enc = dict(y=alt.Y(f'{category}:N', sort='-x', title=None),
                   x=alt.X(f'{value}:Q', title=labels.get(value, value)))
    else:
        enc = dict(x=alt.X(f'{category}:N', sort=None, title=labels.get(category, category)),
                   y=alt.Y(f'{value}:Q', title=labels.get(value, value)))
    chart = alt.Chart(frame).mark_bar(color=GREEN, cornerRadiusEnd=3).encode(
        **enc, tooltip=[alt.Tooltip(category, title=labels.get(category, category)),
                        alt.Tooltip(value, title=labels.get(value, value), format=',.3f' if value != 'count' else ',.0f')],
    ).properties(height=300)
    st.altair_chart(chart, width='stretch')


def render_notebook():
    st.html('''<style>
    [data-testid="stMainBlockContainer"]{max-width:1200px;padding-top:2.4rem;padding-bottom:5rem}
    h1{letter-spacing:-.06em!important;line-height:1.2!important;word-break:keep-all!important}
    @media(max-width:640px){h1{font-size:2rem!important}}
    h2{letter-spacing:-.035em!important} [data-testid="stMetric"]{background:#eaf0e7;padding:20px;border-radius:12px}
    [data-testid="stCaptionContainer"]{letter-spacing:.03em}
    [data-testid="stSidebar"]{border-right:1px solid #e0e7db}
    </style>''')
    try:
        report = load_report()
    except (OSError, ValueError):
        st.error('공개 분석 파일을 불러오지 못했습니다. 잠시 후 새로고침해 주세요.')
        st.link_button('곁으로 돌아가기', '?')
        return
    meta = report['meta']
    with st.sidebar:
        st.markdown('### 곁 · 분석 노트북')
        st.caption('한 데이터가 분석 결과가 되기까지')
        for anchor, number, title in SECTIONS:
            st.markdown(f'[{number}　{title}](#{anchor})')
        st.divider()
        st.link_button('← 곁 홈페이지', '?')
        st.caption('2026-12-20 수집 고정본 · 공개 집계')
        st.download_button('Jupyter 노트북 받기', build_notebook(report),
                           'gyeot_data_science.ipynb', 'application/x-ipynb+json', key='sidebar_notebook')

    st.caption('GYEOT RESEARCH　/　DATA SCIENCE NOTEBOOK')
    st.title('데이터를 이해하는 모든 과정')
    st.markdown('**원본을 살펴보고, 문제를 찾고, 정제하고, 중요한 피처를 탐색합니다.**  \n'
                '2026년 12월 20일 다시 수집한 국내 유기동물 자료를 실제 집계한 분석 노트북입니다.')
    a, b, c, d = st.columns(4)
    total, eligible, excluded = meta['source_rows'], meta['eligible_rows'], meta['excluded_rows']
    a.metric('전체 원자료', f'{total:,}건')
    b.metric('시간 분석 적격', f'{eligible:,}건')
    c.metric('시간 분석 제외', f'{excluded:,}건')
    d.metric('원자료 보존', f"{meta['clean_rows'] / total:.0%}" if total else '—')
    st.caption('원자료 전체를 정제 마스터에 보존합니다. 시간 분석에서 제외한 기록도 정적 상태·지역 편중 분석에는 남깁니다.')
    st.info('이 자료는 과거 기록의 최종 상태와 수정일을 관측한 고정본입니다. '
            '‘입양 상태 비율’은 미래 입양 확률이 아니고, ‘기간’은 실제 입양일이 검증된 소요시간이 아닙니다.')
    flags = {row['flag']: row['count'] for row in report['quality']}
    strongest = max(report['feature_ranking'], key=lambda row: row['effect_size'])
    with st.container(border=True):
        st.markdown('**이번 데이터에서 확인한 핵심**')
        st.write(f"미래 출생 연도 {flags.get('age_invalid_future', 0):,}건과 복수 숫자 체중 {flags.get('weight_ambiguous', 0):,}건을 발견했습니다. "
                 f"전체의 {excluded / total:.1%}는 시간 분석에서 제외했지만 원본 행은 보존했습니다.")
        st.write(f"최종 입양 상태와의 단변량 연관은 {strongest['label']}에서 가장 컸습니다 "
                 f"(보정 Cramér V = {strongest['effect_size']:.3f}). 피처 간 교란을 보정한 예측 중요도는 아닙니다.")

    _section(*SECTIONS[0], '무엇을 받았고, 무엇을 알 수 있을까요?')
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('**이번 분석에서 확인할 질문**\n\n'
                    '- 어떤 동물이 언제, 어느 지역에서 기록되었나요?\n'
                    '- 결측·이상값·일괄 수정은 얼마나 있나요?\n'
                    '- 정제 규칙을 적용하면 값과 분석 대상이 어떻게 달라지나요?\n'
                    '- 최종 입양 상태와 관련이 큰 피처는 무엇인가요?')
    with right:
        st.markdown('**데이터 이력**')
        st.write(f"접수 기간: {meta['intake_start']} ~ {meta['intake_end']}")
        st.write(f"관측 시작: {meta.get('observed_start', '—')}")
        st.write(f"관측 종료: {meta.get('observed_end', '—')}")
        st.caption('관측 시각은 원본의 시간대 표기를 따릅니다. +00:00은 UTC이며 한국시각은 9시간을 더합니다.')
        st.write(f"자료 버전: {meta.get('source_version', 'lifecycle-v1')}")
    with st.expander('전체 컬럼 사전 · 원본 필드와 분석 역할'):
        _table(report['dictionary'])
    with st.expander('수집·생성 메타데이터'):
        st.json(meta)
    st.caption('공개 화면은 전체 행을 계산한 집계입니다. 연락처·설명문·개별 식별자·이미지 URL은 포함하지 않습니다.')

    _section(*SECTIONS[1], '범주와 수치 분포를 직접 바꾸어 보세요. 그래프와 표는 같은 고정본에서 계산했습니다.')
    monthly = pd.DataFrame(report.get('monthly', []))
    if not monthly.empty:
        st.subheader('월별 접수 기록')
        st.altair_chart(alt.Chart(monthly).mark_line(point=True).encode(
            x=alt.X('month:N', title='접수 월', sort=None), y=alt.Y('count:Q', title='건수'),
            color=alt.Color('animal_type:N', title='축종', scale=alt.Scale(range=[GREEN, GOLD])),
            tooltip=['month:N', 'animal_type:N', 'count:Q'],
        ).properties(height=260), width='stretch')
        st.caption('2025년은 9월까지만 포함됩니다. 부분 연도와 전체 연도의 총량을 직접 비교하지 않습니다.')
    categories = pd.DataFrame(report['categorical'])
    col1, col2 = st.columns(2)
    cohort = col1.selectbox('분포의 분석 대상', categories['cohort'].drop_duplicates().tolist(), format_func=lambda x: COHORTS.get(x, x), key='category_cohort')
    available = categories[categories.cohort == cohort]
    feature = col2.selectbox('범주형 피처', available.feature.drop_duplicates().tolist(),
                             format_func=lambda x: FIELDS.get(x, x), key='category_feature')
    counts = available[available.feature == feature].copy()
    _bar(counts.head(35), 'value', horizontal=feature not in {'intake_month', 'intake_year'})
    if len(counts) > 35:
        st.caption('그래프는 최대 35개 범주를 표시합니다. 전체 집계는 아래 표에서 확인할 수 있습니다.')
    with st.expander('범주별 집계표'):
        _table(counts)
    numeric = pd.DataFrame(report['distributions'])
    n1, n2 = st.columns(2)
    nc = n1.selectbox('수치 분포의 분석 대상', numeric.cohort.drop_duplicates().tolist(), format_func=lambda x: COHORTS.get(x, x), key='numeric_cohort')
    subset = numeric[numeric.cohort == nc]
    nf = n2.selectbox('수치형 피처', subset.feature.drop_duplicates().tolist(), format_func=lambda x: FIELDS.get(x, x), key='numeric_feature')
    _bar(subset[subset.feature == nf], 'bin')
    st.caption('구간별 건수입니다. 결측·범위 밖 값은 별도 구간 또는 품질 진단에 표시합니다.')
    with st.expander('전체 기술통계 · 평균·표준편차·중앙값·사분위수'):
        _table(report['descriptive'])

    _section(*SECTIONS[2], '문제점을 먼저 수치로 확인합니다. 같은 기록이 여러 문제에 해당할 수 있으므로 건수를 단순 합산하지 않습니다.')
    quality = pd.DataFrame(report['quality']).sort_values('count', ascending=False)
    quality = quality[quality.flag != 'text_available']
    _bar(quality.head(15), 'label', horizontal=True)
    _table(quality[['label', 'count', 'description']])
    st.caption(f"고유 공고 ID {meta.get('unique_episode_ids', total):,}개 · "
               f"마스터 중복 ID {meta.get('duplicate_episode_ids', 0):,}건. "
               f"전체 축종 API 총계와 수집 관측행의 차이 {meta.get('provider_count_difference', '미확인')}건은 별도 수집 감사 항목입니다.")
    st.warning('일괄 수정은 실제 사건 시각과 다른 기록일 수 있습니다. 이를 제외해도 개별 수정일이 실제 종료일임을 보장하지는 않습니다.')

    _section(*SECTIONS[3], '값을 조용히 덮어쓰지 않고, 원자료·정제값·품질 플래그를 함께 남깁니다.')
    _table(report['cleaning_steps'])
    st.subheader('한눈에 보는 정제 전 → 후')
    st.caption('아래는 규칙을 설명하기 위해 만든 합성 예시이며, 실제 개별 공고를 공개한 표가 아닙니다.')
    _table(report['examples'])
    st.markdown('**결측 처리와 결측 대체는 다른 단계입니다.** 해석 불가능한 값은 결측으로 표시합니다. '
                '모델 학습에서 중앙값 대체·범주 사전·표준화가 필요하면 학습 집합에만 적합해야 합니다.')

    _section(*SECTIONS[4], '값 정제에 따른 변화와, 시간 분석 제외에 따른 모집단 변화를 따로 확인합니다.')
    missing = pd.DataFrame(report['missingness'])
    if not missing.empty:
        mm = missing.melt(id_vars=['label'], value_vars=['before_missing', 'after_missing'],
                          var_name='시점', value_name='결측 건수')
        mm['시점'] = mm['시점'].map({'before_missing': '정제 전', 'after_missing': '정제 후'})
        chart = alt.Chart(mm).mark_bar().encode(
            x=alt.X('label:N', title=None), y=alt.Y('결측 건수:Q'), xOffset='시점:N',
            color=alt.Color('시점:N', scale=alt.Scale(domain=['정제 전', '정제 후'], range=[GOLD, GREEN])),
            tooltip=['label:N', '시점:N', '결측 건수:Q'],
        ).properties(height=290)
        st.altair_chart(chart, width='stretch')
        _table(missing)
    st.caption('결측 비교는 같은 전체 마스터 행이 분모입니다. 원자료의 빈칸과 정제 후 해석 불가능한 결측을 비교합니다. '
               '오류를 결측으로 바꾸면 결측률은 높아져도 해석의 정확성은 개선됩니다.')
    stats = pd.DataFrame(report['descriptive'])
    sf = st.selectbox('정제 전후 기술통계 비교', stats.feature.drop_duplicates().tolist(), format_func=lambda x: FIELDS.get(x, x))
    _table(stats[stats.feature == sf])
    st.subheader('제외가 지역 구성에 미치는 영향')
    _table(report['region_exclusions'])
    st.caption('지역 표기는 수집 시점의 원자료 명칭입니다. 제외율이 높은 지역은 정제 자료에서 대표성이 크게 달라질 수 있습니다.')

    _section(*SECTIONS[5], '비율에는 분모와 불확실성을, 상관에는 계산에 사용한 관측 수를 함께 표시합니다.')
    associations = pd.DataFrame(report['associations'])
    af = st.selectbox('입양 상태와 비교할 피처', associations.feature.drop_duplicates().tolist(),
                      format_func=lambda x: FIELDS.get(x, x), key='association_feature')
    minimum = st.select_slider('표시할 그룹의 최소 표본 수', options=[30, 100, 500, 1000], value=30)
    groups = associations[(associations.feature == af) & (associations.n >= minimum)].copy()
    if not groups.empty:
        base = alt.Chart(groups).encode(y=alt.Y('value:N', title=None, sort='-x'))
        whisker = base.mark_rule(color=GREEN).encode(x=alt.X('ci_low:Q', title='최종 입양 상태 비율', scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format='%')), x2='ci_high:Q')
        points = base.mark_circle(size=75, color=GREEN).encode(x='rate:Q',
            tooltip=[alt.Tooltip('value:N', title='범주'), alt.Tooltip('n:Q', title='전체 건수', format=','),
                     alt.Tooltip('adopted:Q', title='입양 상태 건수', format=','), alt.Tooltip('rate:Q', title='비율', format='.1%'),
                     alt.Tooltip('ci_low:Q', title='95% 하한', format='.1%'), alt.Tooltip('ci_high:Q', title='95% 상한', format='.1%')])
        st.altair_chart((whisker + points).properties(height=max(220, min(680, len(groups) * 30))), width='stretch')
    _table(groups)
    st.caption('전체 정제 마스터의 최종 입양 상태 / 해당 그룹 전체 기록. 보호중·경쟁 종료 상태도 분모에 포함합니다. '
               '선은 95% Wilson 구간이며 기관 군집·관측기간·교란변수·다중비교를 보정하지 않았습니다. 지역·피처 간 차이는 인과효과가 아닙니다.')
    st.caption('30건 미만 범주는 통합하거나 생략합니다. 공개 집계에는 개별 행이 포함되지 않습니다.')
    st.subheader('수치형 피처의 Spearman 순위 상관')
    st.caption(report['meta'].get('correlation_population', '수치형 두 피처가 모두 있는 행만 사용한 순위 상관입니다.'))
    correlations = pd.DataFrame(report['correlations'])
    if not correlations.empty:
        heat = correlations.copy()
        for axis in ('feature_x', 'feature_y'):
            heat[axis] = heat[axis].map(lambda x: FIELDS.get(x, x))
        chart = alt.Chart(heat).mark_rect().encode(
            x=alt.X('feature_x:N', title=None), y=alt.Y('feature_y:N', title=None),
            color=alt.Color('r:Q', title='Spearman ρ', scale=alt.Scale(domain=[-1, 1], scheme='redblue')),
            tooltip=['feature_x:N', 'feature_y:N', alt.Tooltip('r:Q', format='.3f'), 'n:Q'],
        ).properties(height=280)
        st.altair_chart(chart, width='stretch')
        with st.expander('상관계수와 유효 관측 수'):
            _table(correlations)

    _section(*SECTIONS[6], '최종 입양 상태와의 연관 강도를 이용해 다음에 검증할 피처를 찾습니다.')
    ranking = pd.DataFrame(report['feature_ranking']).sort_values('effect_size', ascending=False)
    _bar(ranking, 'label', 'effect_size', horizontal=True)
    _table(ranking)
    st.warning('여기서 ‘중요’는 Cramér V로 측정한 단변량 연관 강도입니다. 모델의 예측 중요도·인과효과·입양 촉진 효과가 아닙니다. '
               '중성화·연령·체중도 입소 당시 정보인지 검증되지 않았고, 다른 피처나 지역 차이의 영향을 받을 수 있습니다.')
    st.markdown('**다음 검증 단계**: 입소 시점에 이용 가능했던 피처를 확정하고, '
                '학습 집합에서만 전처리를 적합한 뒤, 시간·보호기관을 분리한 평가에서 permutation importance와 '
                '피처 제거 실험을 함께 확인합니다. 설명문·사진은 결과 이후 수정 여부부터 확인해야 합니다.')

    _section(*SECTIONS[7], '분석의 신뢰도를 좌우하는 시점·기관·누락 조건도 결과와 함께 공개합니다.')
    _table(report['splits'])
    st.caption('시간 구간과 기관 그룹을 분리한 고정 분할입니다. 이미 살펴본 과거 기간의 재사용이며 독립 전향 검증은 아닙니다.')
    with st.expander('사진 확보 상태 · 고정본 기준'):
        st.write('사진 manifest를 고정한 당시의 집계입니다. 실시간 다운로드 진행률이 아니며, 미처리 기록을 사진 없음으로 간주하지 않습니다.')
        photo_counts = report['photos'].get('statuses', {})
        p1, p2, p3 = st.columns(3)
        p1.metric('다운로드 성공', f"{photo_counts.get('downloaded', 0):,}")
        p2.metric('다운로드 실패', f"{photo_counts.get('failed', 0):,}")
        p3.metric('URL 없음', f"{photo_counts.get('missing', 0):,}")
        _table(report['photos'].get('coverage_by_split', []))
        st.json(report['photos'])
    st.markdown('**해석할 때 남는 한계**')
    for limitation in report['limitations']:
        st.markdown(f'- {limitation}')

    _section(*SECTIONS[8], '표만 보는 데서 끝나지 않도록, 계산 코드와 같은 고정본을 함께 제공합니다.')
    if meta.get('raw_reproduce'):
        with st.expander('로컬 원자료부터 정제·집계 다시 실행하기'):
            st.code(meta['raw_reproduce'], language='bash')
    for item in report.get('code', []):
        with st.expander(item['title']):
            st.code(item['source'], language='python')
    col1, col2, col3 = st.columns(3)
    col1.download_button('Jupyter 노트북 (.ipynb)', build_notebook(report), 'gyeot_data_science.ipynb', 'application/x-ipynb+json')
    col2.download_button('공개 집계 (.json)', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                         'gyeot_science_aggregates.json', 'application/json')
    col3.link_button('전체 분석 소스 ↗', f'{REPO}/blob/main/research/notebook_export.py')
    st.caption('Jupyter 파일은 공개 집계를 내장해 원자료 없이 표·그래프를 재현합니다. 원자료부터 정제를 다시 실행하려면 저장소의 분석 코드와 로컬 비공개 수집본이 필요합니다.')
    st.text_input('공유 링크', PUBLIC_URL)
    st.markdown(f'[국가동물보호정보시스템 공공데이터](https://www.data.go.kr/data/15098931/openapi.do) · '
                f'[프로젝트 저장소]({REPO}) · [곁 홈페이지](?)')
