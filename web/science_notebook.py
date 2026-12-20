"""Aggregate-only notebook UI; the web process never opens private source rows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from web.notebook_design import inject_design, render_hero, render_summary, render_sidebar, section_heading, polish_chart, reading_guide, FOREST, PALETTE
from web.notebook_models import render_model_sections, append_model_notebook_cells
from web.notebook_findings import render_project_context, render_conclusions, project_context_markdown, conclusion_markdown
from web.notebook_review import render_review, review_markdown

REPORT_PATH = Path(__file__).parent / 'data' / 'science_notebook.json'
REPO = 'https://github.com/CircusHan/HomelessAnimalAdoption'
PUBLIC_URL = 'https://homeless.streamlit.app/?page=notebook'
GREEN, GOLD = FOREST, PALETTE[1]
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
    ('features', '07', '피처 연관도 탐색'),
    ('training', '08', '모델 학습 과정'), ('model-comparison', '09', '같은 조건에서 모델 성능 비교'),
    ('predictive-features', '10', '실제 예측에 중요한 피처'),
    ('validation', '11', '설계 검토와 검증 근거'), ('reproduce', '12', '코드와 재현'),
    ('conclusions', '13', '핵심 발견과 다음 개선'),
]


def load_report() -> dict:
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    models = json.loads(REPORT_PATH.with_name('science_models.json').read_text(encoding='utf-8'))
    if models['meta']['data_sha256'] != report['meta']['master_sha256']:
        raise ValueError('EDA and model artifacts use different source snapshots')
    report['models'] = models
    review = json.loads(REPORT_PATH.with_name('science_review.json').read_text(encoding='utf-8'))
    model_hash = hashlib.sha256(REPORT_PATH.with_name('science_models.json').read_bytes()).hexdigest()
    if (review['meta']['data_sha256'] != models['meta']['data_sha256']
            or review['meta']['manifest_sha256'] != models['meta']['manifest_sha256']
            or review['meta']['models_sha256'] != model_hash):
        raise ValueError('Methodological review and model evidence use different snapshots')
    report['review'] = review
    sensitivity = json.loads(REPORT_PATH.with_name('science_sensitivity.json').read_text(encoding='utf-8'))
    if (sensitivity['meta']['data_sha256'] != models['meta']['data_sha256']
            or sensitivity['meta']['manifest_sha256'] != models['meta']['manifest_sha256']
            or any(sensitivity['meta']['source_sha256'].get(path) != digest
                   for path, digest in models['run']['source_sha256'].items())):
        raise ValueError('Sensitivity diagnostic and original experiment use different sources')
    report['sensitivity'] = sensitivity
    return report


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
    markdown(project_context_markdown(report))
    code('import json\nimport pandas as pd\nimport matplotlib.pyplot as plt\n'
         'from IPython.display import display\n\n'
         'report = json.loads(' + repr(json.dumps(report, ensure_ascii=False, allow_nan=False)) + ')\n'
         "display(pd.Series(report['meta'], name='value').to_frame())")
    markdown('## 1. 원본 구조와 분포\n공개 집계는 전체 고정본과 시간 분석 적격 집합을 구분합니다.')
    markdown('**읽는 법:** 범주 막대는 기록 수, 월별 선은 시간에 따른 기록량을 나타냅니다. 빈도가 높은 범주가 더 잘 입양된다는 뜻은 아닙니다. 수치 분포는 값의 구간별 건수입니다. 평균은 극단값에 민감하므로 중앙값·사분위수와 함께 확인합니다. 2025년은 9월까지의 부분 연도입니다.')
    code("display(pd.DataFrame(report['dictionary']))\n"
         "display(pd.DataFrame(report['descriptive']))\n"
         "categorical = pd.DataFrame(report['categorical'])\ndisplay(categorical)\n"
         "if not categorical.empty:\n"
         "    sample = categorical[(categorical['cohort'] == categorical.iloc[0]['cohort']) & "
         "(categorical['feature'] == categorical.iloc[0]['feature'])]\n"
         "    sample.set_index('value')['count'].plot.bar(title='Category counts')\n    plt.show()")
    code("monthly = pd.DataFrame(report['monthly'])\n"
         "monthly.pivot(index='month', columns='animal_type', values='count').plot(title='Monthly intake records', figsize=(10, 4))\n"
         "plt.ylabel('Records')\nplt.tight_layout()\nplt.show()\n"
         "distribution = pd.DataFrame(report['distributions'])\n"
         "display(distribution)\n"
         "print('Example: raw age distribution; change cohort and feature to explore other inputs.')")
    markdown('## 2. 품질 진단과 정제\n건수는 규칙별로 중복될 수 있습니다. 정제 예시는 실제 개별 기록이 아닌 합성 예시입니다.')
    markdown('**읽는 법:** 품질 진단의 막대는 규칙에 걸린 건수입니다. 한 기록이 여러 규칙에 걸릴 수 있으므로 합계를 전체 오류 수로 사용하지 않습니다. 경고는 추가 점검 신호이며 자동으로 오류가 확정된다는 뜻은 아닙니다. 현실 데이터에서는 빈칸뿐 아니라 잘못 입력된 값·사후 수정·결과 정보의 누수도 다뤄야 합니다.')
    code("display(pd.DataFrame(report['quality']))\n"
         "display(pd.DataFrame(report['cleaning_steps']))\n"
         "display(pd.DataFrame(report['examples']))")
    markdown('## 3. 정제 전후 비교\n결측으로 바꾸는 것은 정보의 복원이 아닙니다. 같은 원자료 행에서의 값 정제와 시간 분석 적격성 제외를 구분하세요.')
    markdown('**읽는 법:** 원문 빈칸 → 수치 해석 후 → 범위 검사 후의 세 단계를 같은 전체 기록에서 비교합니다. 모든 단계의 0건도 숫자로 표시합니다. 정제 후 결측 증가는 쓸 수 없는 값을 발견한 결과일 수 있습니다. 관측기간에 결측이 없어도 실제 사건일이 정확하다는 뜻은 아닙니다.')
    code("display(pd.DataFrame(report['missingness']))\n"
         "display(pd.DataFrame(report['descriptive']))\n"
         "display(pd.DataFrame(report['region_exclusions']))")
    code("missing = pd.DataFrame(report['missingness']).set_index('field')\n"
         "stages = missing[['before_missing', 'parsed_before_missing', 'after_missing']].rename(columns={\n"
         "    'before_missing':'Blank source', 'parsed_before_missing':'After parsing', 'after_missing':'After range checks'})\n"
         "ax = stages.plot.barh(figsize=(9, 4.5), color=['#a7b2c4', '#64748b', '#245dc1'], title='Missing values through three checks')\n"
         "for bars in ax.containers:\n    ax.bar_label(bars, padding=3, fmt='%g')\n"
         "ax.set_xlim(0, max(1, stages.to_numpy().max()) * 1.22)\n"
         "ax.set_xlabel('Missing records (same population at every stage)')\n"
         "plt.tight_layout()\nplt.show()")
    markdown('## 4. 그룹 통계와 수치형 관계\n95% Wilson 구간은 이항 비율의 단순 불확실성 요약입니다. '
             '보호기관 군집·관측기간 차이·교란·다중비교를 보정하지 않았습니다.')
    markdown('**읽는 법:** 입양 상태 비율은 입양 상태 건수 ÷ 해당 그룹 전체 기록입니다. 점이 오른쪽일수록 비율이 높고 가로 구간이 길수록 추정이 덜 정밀합니다. Spearman 상관은 −1~+1로 순위가 함께 움직이는 방향과 정도를 나타내며 대각선 1은 자기 자신입니다. 둘 다 원인이나 개별 미래 입양 확률을 뜻하지 않습니다.')
    code("display(pd.DataFrame(report['associations']))\n"
         "display(pd.DataFrame(report['correlations']))")
    markdown('## 5. 피처 연관도 탐색\nCramér V는 단변량 연관 강도입니다. 모델의 예측 중요도나 인과효과가 아닙니다. '
             '아래 모델 실험은 예측 중요도를 별도로 제공합니다. 입소 시점 피처의 유효성 검증은 남은 과제입니다.')
    markdown('**읽는 법:** Cramér V는 0~1의 범주형 연관 강도입니다. 막대가 길면 상대적으로 연관이 크지만 증가·감소 방향이나 인과효과를 알려주지는 않습니다. 가장 높은 순위라고 강한 예측력이 입증된 것은 아닙니다.')
    code("ranking = pd.DataFrame(report['feature_ranking']).sort_values('effect_size', ascending=False)\n"
         "display(ranking)\n"
         "if not ranking.empty:\n"
         "    ranking.set_index('feature')['effect_size'].sort_values().plot.barh(title='Cramer V association')\n    plt.show()")
    append_model_notebook_cells(report['models'], markdown, code)
    markdown('## 7. 설계 검토와 검증 근거')
    markdown(review_markdown(report))
    code("review = report['review']\n"
         "display(pd.DataFrame(review['split_accounting']))\n"
         "display(pd.DataFrame(review['horizon_diagnostics']))\n"
         "display(pd.DataFrame(review['pairwise_comparisons']))\n"
         "display(pd.DataFrame(report['sensitivity']['performance']))")
    code("display(pd.DataFrame(report['splits']))\n"
         "display(pd.json_normalize(report['photos']))\n"
         "for limitation in report['limitations']:\n    print('-', limitation)")
    markdown('## 8. 원자료 처리 코드\n다음은 집계 생성기의 실제 처리 코드입니다. '
             '이 공개 노트북에서 원자료를 대신 생성하거나 가공하지 않습니다. 전체 코드는 저장소를 참고하세요.')
    for item in report.get('code', []):
        markdown(f"### {item['title']}\n```python\n{item['source']}\n```")
    markdown('## 핵심 발견과 다음 개선\n\n' + conclusion_markdown(report))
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
    formats = {}
    for col in frame.select_dtypes(include='number').columns:
        format_string = ('percent' if col in {'rate', 'ci_low', 'ci_high', 'excluded_fraction', 'missing_fraction'}
                         else '%.4f' if col in {'effect_size', 'r'}
                         else '%.2f' if col in {'mean', 'std', 'min', 'max', 'p25', 'median', 'p75'}
                         else 'localized')
        formats[COLS.get(col, col)] = st.column_config.NumberColumn(format=format_string)
    st.dataframe(frame.rename(columns=COLS), hide_index=True, width='stretch', column_config=formats, **kwargs)


def _section(anchor, number, title, subtitle):
    section_heading(anchor, number, title, subtitle)


def _chart(chart, **kwargs):
    st.altair_chart(polish_chart(chart), theme=None, **kwargs)


MISSING_STAGES = {'before_missing': '1 · 원문 빈칸', 'parsed_before_missing': '2 · 수치 해석 후', 'after_missing': '3 · 범위 검사 후'}


def missingness_comparison_data(rows):
    """Keep every field/stage, including true zeros, on the same population."""
    frame = pd.DataFrame(rows).melt(id_vars=['field', 'label', 'total'], value_vars=list(MISSING_STAGES),
                                    var_name='stage_key', value_name='count')
    frame['stage'] = frame.stage_key.map(MISSING_STAGES)
    frame['field_label'] = frame.field.map({'age_years': '연령', 'weight_kg': '체중', 'duration_days': '관측기간'})
    return frame


def missingness_summary(rows):
    names = {'age_years': '연령', 'weight_kg': '체중', 'duration_days': '관측기간'}
    return ' / '.join(f"{names[r['field']]} {r['before_missing']:,} → {r['parsed_before_missing']:,} → {r['after_missing']:,}건" for r in rows)


def build_missingness_chart(rows):
    frame = missingness_comparison_data(rows)
    order = list(MISSING_STAGES.values())
    base = alt.Chart(frame).encode(
        y=alt.Y('field_label:N', title=None, sort=['연령', '체중', '관측기간']),
        yOffset=alt.YOffset('stage:N', sort=order),
        x=alt.X('count:Q', title='결측 건수', scale=alt.Scale(domain=[0, max(1, frame['count'].max()) * 1.22])),
        color=alt.Color('stage:N', title='검사 단계', sort=order,
                        scale=alt.Scale(domain=order, range=['#a7b2c4', '#64748b', FOREST]),
                        legend=alt.Legend(orient='top', direction='vertical')),
        tooltip=[alt.Tooltip('field_label:N', title='항목'), alt.Tooltip('stage:N', title='검사 단계'),
                 alt.Tooltip('count:Q', title='결측 건수', format=','), alt.Tooltip('total:Q', title='같은 전체 기록 수', format=',')],
    )
    bars = base.mark_bar(cornerRadiusEnd=2)
    zeros = base.transform_filter(alt.datum.count == 0).mark_point(filled=True, size=35)
    numbers = base.mark_text(align='left', dx=6, fontSize=11).encode(text=alt.Text('count:Q', format=','))
    return (bars + zeros + numbers).properties(height=290)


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
    _chart(chart, width='stretch')


def render_notebook():
    inject_design()
    try:
        report = load_report()
    except (OSError, ValueError):
        st.error('공개 분석 파일을 불러오지 못했습니다. 잠시 후 새로고침해 주세요.')
        st.link_button('곁으로 돌아가기', '?')
        return
    meta = report['meta']
    render_sidebar(SECTIONS, build_notebook(report))
    total, eligible, excluded = meta['source_rows'], meta['eligible_rows'], meta['excluded_rows']
    render_hero(report)
    st.info('이 노트북은 최종 모형을 정하기 전의 탐색 분석입니다. 최종 모형(이산시간 경쟁위험 부스팅)과 검증 수치는 '
            '[결과 전망 페이지](?page=prognosis)와 최종 보고서를 따르며, 분할과 평가 건수가 달라 아래 수치와 직접 비교할 수 없습니다.')
    render_summary(report)

    _section(*SECTIONS[0], '무엇을 받았고, 무엇을 알 수 있을까요?')
    render_project_context(report)
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('**이번 분석에서 확인할 질문**\n\n'
                    '- 어떤 동물이 언제, 어느 지역에서 기록되었나요?\n'
                    '- 결측·이상값·일괄 수정은 얼마나 있나요?\n'
                    '- 정제 규칙을 적용하면 값과 분석 대상이 어떻게 달라지나요?\n'
                    '- 최종 입양 상태와 관련이 큰 피처는 무엇인가요?\n'
                    '- 모델별 예측 성능과 실제 예측에 기여한 피처는 무엇인가요?')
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
        _chart(alt.Chart(monthly).mark_line(point=True).encode(
            x=alt.X('month:N', title='접수 월', sort=None), y=alt.Y('count:Q', title='건수'),
            color=alt.Color('animal_type:N', title='축종', scale=alt.Scale(range=[GREEN, GOLD])),
            tooltip=['month:N', 'animal_type:N', 'count:Q'],
        ).properties(height=260), width='stretch')
        st.caption('2025년은 9월까지만 포함됩니다. 부분 연도와 전체 연도의 총량을 직접 비교하지 않습니다.')
        peaks = monthly.loc[monthly.groupby('animal_type')['count'].idxmax()]
        reading_guide('가로축은 접수 월, 세로축은 기록 수입니다. 같은 색의 선을 따라가면 월별 변화를, 같은 달의 두 색을 비교하면 축종별 기록량 차이를 볼 수 있습니다.',
                      '이 고정본에서 축종별 기록이 가장 많은 달은 ' + ' / '.join(f"{r.animal_type}: {r.month} ({r['count']:,}건)" for _, r in peaks.iterrows()) + '입니다.',
                      '기록량 차이만으로 실제 유기 발생률이나 특정 원인을 단정하지 않습니다. 수집 범위와 부분 연도도 영향을 줍니다.')
    categories = pd.DataFrame(report['categorical'])
    col1, col2 = st.columns(2)
    cohort = col1.selectbox('분포의 분석 대상', categories['cohort'].drop_duplicates().tolist(), format_func=lambda x: COHORTS.get(x, x), key='category_cohort')
    available = categories[categories.cohort == cohort]
    feature = col2.selectbox('범주형 피처', available.feature.drop_duplicates().tolist(),
                             format_func=lambda x: FIELDS.get(x, x), key='category_feature')
    counts = available[available.feature == feature].copy()
    _bar(counts.head(35), 'value', horizontal=feature not in {'intake_month', 'intake_year'})
    dominant = counts.loc[counts['count'].idxmax()]
    reading_guide('막대가 길수록 해당 범주의 기록이 많습니다. 분석 대상과 피처를 바꾸면 같은 방식으로 다른 분포를 확인할 수 있습니다.',
                  f"선택한 집계에서 가장 많은 범주는 ‘{dominant['value']}’로 {dominant['count']:,}건입니다. 전체 범주 집계 {counts['count'].sum():,}건 중 {dominant['count']/counts['count'].sum():.1%}입니다.",
                  '많이 관측된 범주가 더 잘 입양된다는 뜻은 아닙니다. 입양 상태와의 관계는 6장에서 따로 비교합니다.')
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
    distribution = subset[subset.feature == nf]
    peak = distribution.loc[distribution['count'].idxmax()]
    reading_guide('가로축은 값의 구간, 세로축은 그 구간에 속한 기록 수입니다. 막대가 몰린 곳과 멀리 떨어진 극단 구간을 함께 살펴보세요.',
                  f"선택한 {FIELDS.get(nf, nf)}의 가장 많은 구간은 ‘{peak['bin']}’ ({peak['count']:,}건)입니다.",
                  '막대 높이는 빈도이며 값의 크기 자체가 아닙니다. 연령은 출생 연도로 계산한 근사값이고, 수정일 기반 기간은 실제 입양 소요시간이 아닙니다.')
    with st.expander('전체 기술통계 · 평균·표준편차·중앙값·사분위수'):
        _table(report['descriptive'])

    _section(*SECTIONS[2], '문제점을 먼저 수치로 확인합니다. 같은 기록이 여러 문제에 해당할 수 있으므로 건수를 단순 합산하지 않습니다.')
    quality = pd.DataFrame(report['quality']).sort_values('count', ascending=False)
    quality = quality[quality.flag != 'text_available']
    _bar(quality.head(15), 'label', horizontal=True)
    largest = quality.iloc[0]
    reading_guide('각 막대는 서로 다른 점검 규칙에 걸린 기록 수입니다. 길이가 긴 항목부터 처리 근거와 영향 범위를 확인합니다.',
                  f"가장 많이 표시된 문제는 ‘{largest['label']}’ {largest['count']:,}건입니다. 자동 점검 결과는 확인이 필요한 신호이며 모든 기록이 틀렸다고 확정하는 판정은 아닙니다.",
                  '한 기록에 여러 문제가 함께 있을 수 있으므로 막대의 건수를 더해 전체 오류 기록 수로 쓰면 안 됩니다.')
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
        _chart(build_missingness_chart(report['missingness']), width='stretch')
        _table(missing)
    reading_guide(
        '세 막대는 같은 기록을 원문 빈칸 → 숫자 해석 → 범위 검사 순서로 점검한 결측 건수입니다. 길이 0인 막대도 점과 숫자 0으로 표시합니다.',
        missingness_summary(report['missingness']) + '. 정제 전 값이 없었던 것이 아니라, 있던 값 중 사용하기 어려운 값을 찾아냈습니다.',
        f'새로 생긴 결측은 오류를 감추지 않고 표시한 결과입니다. 관측기간의 결측 0건도 수정일이 실제 입양일이라는 뜻은 아닙니다. 각 단계의 분모는 같은 전체 {total:,}건입니다.')
    stats = pd.DataFrame(report['descriptive'])
    sf = st.selectbox('정제 전후 기술통계 비교', stats.feature.drop_duplicates().tolist(), format_func=lambda x: FIELDS.get(x, x))
    _table(stats[stats.feature == sf])
    before_stat = stats[(stats.feature == sf) & (stats.cohort == 'raw')].iloc[0]
    after_stat = stats[(stats.feature == sf) & (stats.cohort == 'clean_all')].iloc[0]
    reading_guide('평균은 값을 모두 더해 나눈 값이고, 중앙값은 순서대로 놓았을 때 가운데 값입니다. 평균은 몇 개의 극단값에 크게 흔들릴 수 있습니다. 사분위수는 아래쪽 25%·위쪽 75% 위치입니다.',
                  f"{FIELDS.get(sf, sf)}의 정제 전후 평균은 {before_stat['mean']:,.2f} → {after_stat['mean']:,.2f}, 중앙값은 {before_stat['median']:,.2f} → {after_stat['median']:,.2f}입니다.",
                  '여기서는 같은 전체 행의 값 정제를 비교합니다. 시간 분석 적격 집합의 차이는 행 제외에 따른 구성 변화까지 포함합니다.')
    st.subheader('제외가 지역 구성에 미치는 영향')
    _table(report['region_exclusions'])
    st.caption('지역 표기는 수집 시점의 원자료 명칭입니다. 제외율이 높은 지역은 정제 자료에서 대표성이 크게 달라질 수 있습니다.')
    most_excluded = max(report['region_exclusions'], key=lambda r: r['excluded_fraction'])
    reading_guide('제외 비율은 해당 지역 전체 기록 중 시간 분석에서 제외한 비중입니다. 건수뿐 아니라 지역 내 비율을 봐야 영향을 비교할 수 있습니다.',
                  f"원자료 지역명 ‘{most_excluded['sido']}’에서는 {most_excluded['total']:,}건 중 {most_excluded['excluded']:,}건({most_excluded['excluded_fraction']:.1%})이 제외됐습니다.",
                  '지역의 동물 상태가 나쁘다는 뜻이 아닙니다. 기록 방식과 날짜 품질 때문에 분석에 남는 지역 구성이 달라진 것입니다.')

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
        _chart((whisker + points).properties(height=max(220, min(680, len(groups) * 30))), width='stretch')
        largest_rate = groups.loc[groups.rate.idxmax()]
        reading_guide('점은 그룹의 최종 입양 상태 비율이고 가로선은 95% Wilson 구간입니다. 점이 오른쪽일수록 비율이 높고, 선이 길수록 표본 비율의 추정이 덜 정밀합니다.',
                      f"현재 표시한 그룹 중 ‘{largest_rate['value']}’의 입양 상태 비율이 가장 높습니다: {largest_rate['adopted']:,} / {largest_rate['n']:,}건 = {largest_rate['rate']:.1%}.",
                      '그룹별 관측기간·지역·연령 등 다른 조건을 맞춘 비교가 아닙니다. 이 비율이 개별 동물의 미래 입양 확률이라는 뜻도 아닙니다.')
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
        _chart(chart, width='stretch')
        pairs = correlations[correlations.feature_x != correlations.feature_y]
        strongest_pair = pairs.loc[pairs.r.abs().idxmax()]
        reading_guide('상관계수는 −1에서 +1 사이입니다. 양수는 두 값의 순위가 함께 커지는 경향, 음수는 반대 방향, 0 근처는 뚜렷한 단조 관계가 약함을 뜻합니다. 대각선의 1은 자기 자신과의 비교입니다.',
                      f"서로 다른 피처 중 가장 큰 절댓값은 {FIELDS.get(strongest_pair['feature_x'], strongest_pair['feature_x'])}–{FIELDS.get(strongest_pair['feature_y'], strongest_pair['feature_y'])}의 {strongest_pair['r']:.3f}입니다 (두 값이 모두 있는 {strongest_pair['n']:,}건).",
                      '예를 들어 연령과 체중의 관계에는 축종·성장 단계 등이 함께 작용할 수 있습니다. 상관만으로 인과나 모델의 중요도를 판단하지 않습니다.')
        with st.expander('상관계수와 유효 관측 수'):
            _table(correlations)

    _section(*SECTIONS[6], '최종 입양 상태와의 연관 강도를 이용해 다음에 검증할 피처를 찾습니다.')
    ranking = pd.DataFrame(report['feature_ranking']).sort_values('effect_size', ascending=False)
    _bar(ranking, 'label', 'effect_size', horizontal=True)
    strongest = ranking.iloc[0]
    reading_guide('Cramér V는 범주와 입양 상태가 함께 달라지는 정도를 0~1로 요약합니다. 길이가 길수록 단변량 연관이 크지만, 증가·감소 방향을 알려주지는 않습니다.',
                  f"이 표에서는 ‘{strongest['label']}’이 {strongest['effect_size']:.3f}로 가장 큽니다. 순위는 후속 검증 대상을 찾는 출발점입니다.",
                  '가장 크다는 것이 강한 예측력이나 원인임을 뜻하지 않습니다. 뒤의 순열 중요도는 다른 피처도 함께 사용하는 학습 모델에서 별도로 측정합니다.')
    _table(ranking)
    st.warning('Cramér V는 단변량 연관 강도입니다. 모델의 예측 중요도·인과효과·입양 촉진 효과가 아닙니다. '
               '중성화·연령·체중도 입소 당시 정보인지 검증되지 않았고, 다른 피처나 지역 차이의 영향을 받을 수 있습니다.')
    st.markdown('아래에서는 같은 고정본의 정형 피처로 모델을 학습하고, 시험 집합의 순열 중요도를 확인합니다. '
                '입소 시점 정보의 확정과 피처 제거 실험은 후속 검증 과제로 남습니다.')

    render_model_sections(report['models'], _section)

    _section(*SECTIONS[10], '분석의 신뢰도를 좌우하는 시점·기관·누락 조건도 결과와 함께 공개합니다.')
    render_review(report)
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
        st.markdown('- ' + limitation.replace('피처 순위는 단변량', '7장의 Cramér V 순위는 단변량'))

    _section(*SECTIONS[11], '표만 보는 데서 끝나지 않도록, 계산 코드와 같은 고정본을 함께 제공합니다.')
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
    st.markdown(f'[모델 학습·평가·중요도 소스]({REPO}/blob/main/research/notebook_model_export.py) · '
                f'[학습 환경]({REPO}/blob/main/requirements-notebook-models.txt)')
    st.caption('Jupyter 파일은 공개 집계를 내장해 원자료 없이 표·그래프를 재현합니다. 원자료부터 정제·모델 학습을 다시 실행하려면 저장소의 분석 코드와 로컬 비공개 수집본이 필요합니다.')
    _section(*SECTIONS[12], '무엇을 발견했고, 무엇을 검증했으며, 다음에는 무엇부터 개선해야 할까요?')
    render_conclusions(report)
    st.text_input('공유 링크', PUBLIC_URL)
    st.markdown(f'[국가동물보호정보시스템 공공데이터](https://www.data.go.kr/data/15098931/openapi.do) · '
                f'[프로젝트 저장소]({REPO}) · [곁 홈페이지](?)')
