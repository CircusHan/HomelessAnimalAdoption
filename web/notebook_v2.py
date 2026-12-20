"""Model, evaluation and validation chapters of the notebook, drawn from the final (v2) experiment.

Everything shown here is read from ``web/data/v2_notebook.json`` (aggregates exported by
``v2/src/export_web.py``); no number is typed into the prose by hand.
"""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from web.notebook_design import polish_chart, reading_guide, FOREST, PALETTE

REPO = 'https://github.com/CircusHan/HomelessAnimalAdoption'
MODELS = {
    'AJ': '집단 기준선 · AJ', 'DT-Logit': '가법 로짓 위험률 · DT-Logit', 'DT-MLP': '신경망 위험률 · DT-MLP',
    'DT-GBM': '부스팅 위험률 · DT-GBM (채택)', 'Binary-GBM (complete)': '이진 분류 · 완전관측만',
    'Binary-GBM (naive)': '이진 분류 · 미종료=음성',
}
ROLES = [
    ('AJ', '공변량 없음, 구간별 경험적 위험률', '특징을 쓰는 것의 가치를 재는 기준선'),
    ('DT-Logit', '가법 다항 로짓 위험률(원-핫, 구간 더미)', 'Cox 회귀의 이산시간 대응 · 비선형성의 기여 분리'),
    ('DT-GBM', '그래디언트 부스팅 다항 위험률, 구간 번호를 입력에 포함', '비선형·시간가변 효과, 범주가 많은 품종·보호소'),
    ('DT-MLP', '범주 임베딩 + 2층 MLP 다항 위험률', '같은 우도에서의 신경망 대안'),
    ('Binary-GBM (complete)', 'h일 내 입양 여부 · 결과가 확정된 기록만 학습', '검열 표본을 버리는 구조의 손실'),
    ('Binary-GBM (naive)', 'h일 내 입양 여부 · 미종료를 음성으로 간주', '검열을 무시하는 구조의 편향'),
]
SPLITS = {'test_seen': '2025년 입소 · 학습에 포함된 보호소', 'test_unseen': '2025년 입소 · 학습에서 제외한 보호소'}
SPLIT_ROWS = {'train': '학습 · 2024년 6월까지 입소', 'valid': '검증 · 2024년 7–12월 입소', 'test_seen': '시험 · 2025년 1–9월, 기존 보호소',
              'test_unseen': '시험 · 2025년 1–9월, 제외 보호소', 'unused': '미사용 · 제외 보호소의 2024년 이전 기록', 'excluded': '시간 분석 제외 · 일괄 수정'}
STRUCTURES = {'hazard': '위험률 모형 · 검열 반영', 'naive': '이진 분류 · 미종료=음성', 'complete': '이진 분류 · 완전관측만'}
ABLATIONS = [
    ('animal only', '보호소·지역·입소 시기 모두 제거(개체 특성만)'), ('no geography', '보호소·관할·시도 제거'),
    ('no agency id', '보호소 식별자만 제거'), ('no shelter-process', '공고 지연·보호소 입소량 제거'),
    ('no neuter', '중성화 기록 제거'), ('no breed', '품종·모색·체중·연령 제거'), ('+ text', '특징 설명문 추가'),
]
LIMITATIONS = [
    '종료 시점은 최종 수정일로 근사한 값입니다. 종료 뒤 기록이 다시 수정되면 실제보다 늦게 잡힙니다.',
    '하루에 일괄 수정된 기록을 제외했고, 제외가 전남·광주와 인천에 집중되어 이 지역에는 결과를 그대로 적용하기 어렵습니다.',
    '학습에서 제외한 보호소에서는 판별력과 보정이 뚜렷이 낮아집니다. 새 보호소에는 해당 기관의 자료로 다시 학습해야 합니다.',
    '입력 항목이 입소 당시의 값인지 확인되지 않았습니다. 설명문과 사진은 입소 뒤 교체될 수 있어 주 모형에 넣지 않았습니다.',
    '시험 기간은 2025년 1–9월의 9개월이며, 운영 정책이 바뀌면 다시 학습하고 보정을 점검해야 합니다.',
    '예측의 선별력만 평가했습니다. 선별에 따른 지원이 실제 결과를 개선하는지는 현장 시험으로 확인해야 합니다.',
]


def _chart(chart, **kwargs):
    st.altair_chart(polish_chart(chart), theme=None, **kwargs)


def _show(frame, formats=None):
    config = {name: st.column_config.NumberColumn(format=fmt) for name, fmt in (formats or {}).items()}
    st.dataframe(frame, hide_index=True, width='stretch', column_config=config)


def _ci(pair, digits=4):
    return f'[{pair[0]:+.{digits}f}, {pair[1]:+.{digits}f}]'


def _ablation_key(v2, prefix):
    return next(key for key in v2['ablation'] if key.startswith(prefix))


def performance_frame(v2, split, horizon):
    block = v2['metrics'][split]['adoption'][str(horizon)]
    rows = []
    for model, label in MODELS.items():
        r = block[model]; diff = r.get('gbm_minus_this')
        rows.append({'모형': label, 'Brier': r['brier'], 'Brier 95% 구간': f"[{r['brier_ci'][0]:.4f}, {r['brier_ci'][1]:.4f}]",
                     'AUC': r['auc'], 'ECE': r['ece'],
                     '채택 모형 − 이 모형 (Brier)': diff['brier'] if diff else None,
                     '차이의 95% 구간': _ci(diff['brier_ci']) if diff else '—'})
    return pd.DataFrame(rows)


def performance_summary(v2, split, horizon):
    block = v2['metrics'][split]['adoption'][str(horizon)]
    gbm, aj = block['DT-GBM'], block['AJ']
    best = min(MODELS, key=lambda m: block[m]['brier'])
    return (f"{SPLITS[split]} {v2['metrics'][split]['n']:,}건의 {horizon}일 Brier는 채택 모형 {gbm['brier']:.4f}, 집단 기준선 {aj['brier']:.4f}입니다. "
            f"기준선 대비 {1 - gbm['brier'] / aj['brier']:.1%} 낮고, 차이의 95% 구간은 {_ci(aj['gbm_minus_this']['brier_ci'])}입니다. "
            f"이 조건에서 Brier가 가장 낮은 모형은 ‘{MODELS[best]}’입니다.")


def structure_frame(v2, horizon):
    rows = []
    for window in sorted(v2['structure'], key=int):
        block = v2['structure'][window]
        for key, label in STRUCTURES.items():
            trained = key != 'complete' or block['info'][f'n_complete@{horizon}'] >= 500
            rows.append({'months': int(window), '학습 이력(개월)': f'{window}개월', '학습 구조': label, 'Brier': block[str(horizon)][key]['brier'],
                         '학습 건수': block['info']['n'] if key != 'complete' else block['info'][f'n_complete@{horizon}'],
                         '검열 비율': block['info']['censored_share'], '학습 가능': trained})
    return pd.DataFrame(rows)


def ablation_frame(v2, split, horizon=90):
    rows = []
    for prefix, label in ABLATIONS:
        r = v2['ablation'][_ablation_key(v2, prefix)][split][str(horizon)]
        rows.append({'변경': label, 'Brier 변화': r['d_brier_point'], 'lo': r['d_brier_ci'][0], 'hi': r['d_brier_ci'][1],
                     '95% 구간': _ci(r['d_brier_ci']), 'Brier': r['brier'], 'AUC': r['auc']})
    return pd.DataFrame(rows)


def utility_frame(v2):
    rows = []
    for key, label in (('real', '실제 행으로 학습'), ('synthetic', '합성 행으로 학습')):
        for n, runs in v2['synthetic']['utility'][key].items():
            rows.append({'학습 행 수': int(n), '학습 자료': label, '90일 Brier': sum(r['90']['brier'] for r in runs) / len(runs), '반복': len(runs)})
    return pd.DataFrame(rows).sort_values(['학습 자료', '학습 행 수'])


def fidelity_frame(v2):
    names = {'synthetic': '합성 · 순차 조건부 생성기', 'independent marginals': '독립 주변분포 표집 · 하한 기준', 'real (second sample)': '실제 자료의 다른 표본 · 상한 기준'}
    utility = v2['synthetic']['utility']; n = str(v2['synthetic']['n_generator_train'])
    tstr = {'synthetic': utility['synthetic'][n], 'independent marginals': utility['independent'][n], 'real (second sample)': utility['real'][n]}
    return pd.DataFrame([{'비교 대상': label, '주변분포 TV': f['marginal_tv_mean'], '쌍별 결합 TV': f['pairwise_tv_mean'], 'C2ST AUC': f['c2st_auc'],
                          '하위집단 입양률 오차': f['subgroup_adopt90_mae'], 'TSTR 90일 Brier': sum(r['90']['brier'] for r in tstr[key]) / len(tstr[key])}
                         for key, label in names.items() for f in [v2['synthetic']['fidelity'][key]]])


def render_training(v2):
    sel, audit = v2['selection'], v2['audit']
    st.markdown(
        '**왜 생존 분석인가.** 최근 입소한 동물은 결과가 아직 관측되지 않았고(검열), 입양은 반환·자연사·안락사·기증과 경쟁하는 종료 사건입니다. '
        '입소 후 경과일을 12개 구간(경계 0, 3, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180일)으로 나누고, 각 구간에서 원인별로 종료될 조건부 확률(위험률)을 추정한 뒤 '
        '누적발생확률로 바꿉니다. 이렇게 하면 30·90·180일 확률이 한 모형에서 나오고, 시간에 따른 단조성과 원인별 확률의 합이 구성상 보장됩니다.')
    st.markdown('**후보 모형.** 위험률 모형 네 개는 같은 우도와 같은 입력을 쓰고 함수 공간만 다릅니다. 이진 분류기 두 개는 검열을 반영하지 않는 학습 구조의 대조군입니다.')
    _show(pd.DataFrame([{'모형': MODELS[m], '함수 공간과 학습 목표': space, '비교에서의 역할': role} for m, space, role in ROLES]))
    a, b, c, d = st.columns(4)
    a.metric('학습·검증 기록', f"{sel['n']['dev']:,}건")
    b.metric('전개한 구간 행', f"{sel['person_period_rows_dev']:,}개")
    c.metric('180일 미만 관측', f"{sel['dev_follow_lt_180_share']:.1%}")
    d.metric('시험 기록', f"{sel['n']['test']:,}건")
    st.markdown(f"**기준 시점과 분할.** 예측 기준 시점을 {sel['T0']}로 두고, 그 이전 입소 기록의 결과는 그 시점에 알 수 있었던 범위로 다시 검열했습니다. "
                '끝까지 관측된 구간만 우도에 넣어 위험률의 과대 추정을 막았습니다. 시험 기록은 모두 180일 이상 추적되어 결과가 완전히 관측됩니다. '
                '보호소의 약 20%는 코드 해시로 골라 학습·검증에서 완전히 제외했습니다.')
    _show(pd.DataFrame([{'분할': label, '기록 수': audit['split_rows'][key], '보호소 수': audit['split_agencies'][key]} for key, label in SPLIT_ROWS.items()]),
          {'기록 수': 'localized'})
    st.subheader('검증 집합에서의 설정 선택')
    grid = pd.DataFrame(sel['gbm']['grid']).rename(columns={'num_leaves': '잎 수', 'min_data_in_leaf': '잎당 최소 건수', 'rounds': '부스팅 횟수', 'valid_nll': '검증 로그손실'})
    grid['선택'] = ['✓' if abs(v - sel['gbm']['chosen']['valid_nll']) < 1e-12 else '' for v in grid['검증 로그손실']]
    _show(grid, {'검증 로그손실': '%.5f'})
    nll = pd.DataFrame([{'모형': MODELS[m], '검증 로그손실': v} for m, v in sel['valid_nll'].items()])
    _chart(alt.Chart(nll).mark_circle(size=140, color=FOREST, opacity=1).encode(
        x=alt.X('검증 로그손실:Q', scale=alt.Scale(zero=False)), y=alt.Y('모형:N', sort='x', title=None),
        tooltip=['모형:N', alt.Tooltip('검증 로그손실:Q', format='.4f')]).properties(height=190), width='stretch')
    best = min(sel['valid_nll'], key=sel['valid_nll'].get)
    reading_guide('점은 검증 집합(2024년 하반기 입소)의 구간별 로그손실입니다. 왼쪽일수록 관측된 결과에 더 높은 확률을 준 모형입니다.',
                  f"검증 로그손실은 ‘{MODELS[best]}’이 {sel['valid_nll'][best]:.4f}로 가장 낮고, 채택 모형은 {sel['valid_nll']['DT-GBM']:.4f}입니다.",
                  '주 모형은 실험 전에 부스팅으로 지정했고, 검증 수치를 보고 바꾸지 않았습니다. 시험 집합에서 어느 쪽이 나은지는 다음 장에서 확인합니다.')


def render_comparison(v2):
    left, right = st.columns(2)
    split = left.selectbox('시험 집합', list(SPLITS), format_func=SPLITS.get, key='v2_split')
    horizon = right.select_slider('예측 시점(일)', options=[30, 90, 180], value=90, key='v2_horizon')
    frame = performance_frame(v2, split, horizon)
    _chart(alt.Chart(frame).mark_circle(size=140, color=FOREST, opacity=1).encode(
        x=alt.X('Brier:Q', scale=alt.Scale(zero=False), title=f'{horizon}일 Brier (낮을수록 좋음)'), y=alt.Y('모형:N', sort='x', title=None),
        tooltip=['모형:N', alt.Tooltip('Brier:Q', format='.4f'), alt.Tooltip('AUC:Q', format='.3f'), alt.Tooltip('ECE:Q', format='.3f')]).properties(height=220), width='stretch')
    _show(frame, {'Brier': '%.4f', 'AUC': '%.3f', 'ECE': '%.3f', '채택 모형 − 이 모형 (Brier)': '%+.4f'})
    reading_guide('Brier는 예측 확률과 실제 결과의 제곱 오차, AUC는 입양 기록을 구분하는 능력, ECE는 보정 오차입니다. 구간은 보호소 단위로 1,000회 다시 뽑아 구했습니다.',
                  performance_summary(v2, split, horizon),
                  '차이의 구간이 0을 포함하면 두 모형의 우열을 말할 수 없습니다. 제외한 보호소에서는 모든 모형의 성능이 낮아집니다.')
    st.subheader('한 모형이 다섯 원인을 함께 예측합니다')
    causes = v2['metrics'][split]['causes@90']
    _show(pd.DataFrame([{'종료 원인': name, '90일 관측 비율': r['rate'], 'Brier': r['brier'], '기준선 Brier': r['brier_aj'], 'AUC': r['auc'], 'ECE': r['ece']}
                        for name, r in causes.items()]), {'90일 관측 비율': 'percent', 'Brier': '%.4f', '기준선 Brier': '%.4f', 'AUC': '%.3f', 'ECE': '%.3f'})
    gap = v2['metrics'][split]['mean_cif_gap']
    st.caption(f"평균 예측 누적발생확률과 관측 누적발생률의 차이는 12개 구간·5개 원인 전체에서 최대 {100 * gap['max_abs']:.1f}%p입니다.")
    st.subheader('예측 확률은 실제 비율과 얼마나 맞나요?')
    rel = pd.DataFrame([{'시험 집합': SPLITS[key], '예측 확률': p, '관측 입양 비율': o} for key in SPLITS for p, o in v2['metrics'][key]['reliability@90']])
    diagonal = alt.Chart(pd.DataFrame({'x': [0, 0.8], 'y': [0, 0.8]})).mark_line(strokeDash=[4, 4], color='#9aa5b1').encode(x='x:Q', y=alt.Y('y:Q', title='관측 입양 비율'))
    lines = alt.Chart(rel).mark_line(point=True).encode(
        x=alt.X('예측 확률:Q', title='예측 확률(10분위 평균)', axis=alt.Axis(format='%')), y=alt.Y('관측 입양 비율:Q', axis=alt.Axis(format='%')),
        color=alt.Color('시험 집합:N', scale=alt.Scale(range=[FOREST, PALETTE[1]]), legend=alt.Legend(orient='bottom')),
        tooltip=['시험 집합:N', alt.Tooltip('예측 확률:Q', format='.1%'), alt.Tooltip('관측 입양 비율:Q', format='.1%')])
    _chart((diagonal + lines).properties(height=300), width='stretch')
    seen, unseen = (v2['metrics'][key]['adoption']['90']['DT-GBM']['ece'] for key in SPLITS)
    reading_guide('예측 확률이 낮은 순서로 열 묶음을 만들어, 묶음별 평균 예측(가로)과 실제 90일 입양 비율(세로)을 비교합니다. 점선 위에 있으면 예측과 관측이 같습니다.',
                  f'90일 입양 확률의 ECE는 기존 보호소 {seen:.3f}, 제외 보호소 {unseen:.3f}입니다.',
                  '묶음 평균의 일치이며 개별 동물의 확률이 맞다는 뜻은 아닙니다.')
    st.subheader('검열을 반영한 학습 구조는 언제 필요한가요?')
    structure = structure_frame(v2, horizon)
    shown = structure[structure['학습 가능']]
    _chart(alt.Chart(shown).mark_line(point=True).encode(
        x=alt.X('학습 이력(개월):N', sort=[f'{w}개월' for w in sorted(map(int, v2['structure']))], title='기준 시점 직전의 학습 이력 길이', axis=alt.Axis(labelAngle=0)),
        y=alt.Y('Brier:Q', scale=alt.Scale(zero=False), title=f'{horizon}일 Brier · 전체 시험 집합'),
        color=alt.Color('학습 구조:N', legend=alt.Legend(orient='bottom')),
        tooltip=['학습 구조:N', '학습 이력(개월):N', alt.Tooltip('Brier:Q', format='.4f'), alt.Tooltip('학습 건수:Q', format=',')]).properties(height=300), width='stretch')
    _show(structure.drop(columns=['months']), {'Brier': '%.4f', '검열 비율': 'percent', '학습 건수': 'localized'})
    short, long = min(v2['structure'], key=int), max(v2['structure'], key=int)
    s, l = v2['structure'][short][str(horizon)], v2['structure'][long][str(horizon)]
    reading_guide('함수 공간을 부스팅으로 고정하고 학습 목표만 바꿨습니다. 학습 이력이 짧을수록 결과가 확정되지 않은 기록의 비중이 커집니다.',
                  f"{horizon}일 Brier는 이력 {short}개월에서 위험률 {s['hazard']['brier']:.4f} 대 미종료=음성 {s['naive']['brier']:.4f}, "
                  f"이력 {long}개월에서 {l['hazard']['brier']:.4f} 대 {l['naive']['brier']:.4f}입니다.",
                  '‘학습 가능’이 꺼진 행은 결과가 확정된 기록이 500건에 못 미쳐 완전관측 이진 분류기를 학습할 수 없었던 조건입니다. 선에서는 제외했습니다.')
    triage = v2['metrics'][split]['triage']
    st.caption(f"선별 효용({SPLITS[split]}): 90일 안락사 위험 상위 20%를 고르면 실제 안락사 기록의 {triage['DT-GBM']['top20%']['recall']:.0%}가 포함되고 "
               f"정밀도는 {triage['DT-GBM']['top20%']['precision']:.0%}입니다(기저율 {triage['base_rate']:.0%}).")


def render_features(v2):
    split = st.selectbox('시험 집합', list(SPLITS), format_func=SPLITS.get, key='v2_ablation_split')
    frame = ablation_frame(v2, split)
    base = alt.Chart(frame).encode(y=alt.Y('변경:N', sort=None, title=None))
    rule = base.mark_rule(color=FOREST).encode(x=alt.X('lo:Q', title='90일 Brier 변화 (양수 = 나빠짐)'), x2='hi:Q')
    point = base.mark_circle(size=80, color=FOREST).encode(x='Brier 변화:Q', tooltip=['변경:N', alt.Tooltip('Brier 변화:Q', format='+.4f'), '95% 구간:N'])
    zero = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(strokeDash=[4, 4], color='#9aa5b1').encode(x='x:Q')
    _chart((zero + rule + point).properties(height=280), width='stretch')
    _show(frame.drop(columns=['lo', 'hi']), {'Brier 변화': '%+.4f', 'Brier': '%.4f', 'AUC': '%.3f'})
    worst = frame.loc[frame['Brier 변화'].idxmax()]
    reading_guide('입력 묶음을 빼거나 더한 뒤 같은 절차로 다시 학습해, 전체 입력을 쓴 채택 모형과의 90일 Brier 차이를 봅니다. 점은 차이, 선은 보호소 단위 95% 구간입니다.',
                  f"{SPLITS[split]}에서 가장 크게 나빠진 변경은 ‘{worst['변경']}’({worst['Brier 변화']:+.4f}, {worst['95% 구간']})입니다.",
                  '모형이 그 정보에 의존한다는 뜻이며, 해당 특성을 바꾸면 입양이 늘어난다는 뜻이 아닙니다. 개체별 기여는 결과 전망 페이지에서 확인할 수 있습니다.')
    photo = v2['ablation']['photo_matched']
    st.subheader('사진과 설명문을 더하면')
    rows = [{'입력': label, 'Brier': photo[key]['test_seen']['90']['brier'], 'AUC': photo[key]['test_seen']['90']['auc'],
             'Brier 변화': photo[key]['test_seen']['90'].get('d_brier_point'),
             '95% 구간': _ci(photo[key]['test_seen']['90']['d_brier_ci']) if 'd_brier_ci' in photo[key]['test_seen']['90'] else '—'}
            for key, label in (('tabular', '정형 입력만'), ('+ photo', '+ 사진 임베딩'), ('+ text', '+ 설명문'), ('+ photo + text', '+ 사진 + 설명문'))]
    _show(pd.DataFrame(rows), {'Brier': '%.4f', 'AUC': '%.3f', 'Brier 변화': '%+.4f'})
    st.caption(f"사진 수집이 끝난 {len(photo['regions'])}개 시도의 같은 기록(학습 {photo['n_dev']:,}건, 시험 {photo['tabular']['test_seen']['n']:,}건)에서 비교했습니다. "
               '사진은 동결한 SigLIP 2 임베딩을 32차원으로 줄여 넣었습니다. 사진과 설명문은 입소 뒤 교체될 수 있어 주 모형에는 넣지 않았습니다.')


def render_validation(v2):
    metrics, sim, syn = v2['metrics'], v2['simulation'], v2['synthetic']
    st.markdown('**구현 점검.** 단위 테스트 13건이 구간 전개의 경계 사례, 누적발생확률의 단조성과 확률 합, 검열하에서의 불편성, 공변량 없는 로짓 모형과 Aalen–Johansen 추정의 일치, '
                '분할 간 보호소·시점 격리, 기준 시점 이후 정보의 미사용을 확인합니다. '
                f"시험 집합 전체에서 누적발생확률은 단조였고(위반 {'0건' if metrics['checks']['cif_monotone'] else '있음'}), 확률 합의 최댓값은 {metrics['checks']['max_total_probability']:.6f}입니다.")
    st.subheader('참값을 아는 모의 자료에서의 복원')
    mae = sim['mae_vs_true_cif']
    _show(pd.DataFrame([{'모형': name, '30일': r['adopt@30'], '90일': r['adopt@90'], '180일': r['adopt@180']} for name, r in mae.items()]),
          {'30일': '%.4f', '90일': '%.4f', '180일': '%.4f'})
    st.caption(f"학습 {sim['n_train']:,}건, 검열 {sim['censored_share']:.0%}, 비비례 효과를 넣은 모의 자료에서 참 입양 누적발생확률과의 평균 절대오차입니다.")
    batch = v2['ablation'][_ablation_key(v2, 'sensitivity')]
    st.subheader('수정일 대리 변수에 대한 민감도')
    st.markdown(f"보호소가 하루에 30건 이상을 한꺼번에 종료 처리한 기록(학습 {batch['removed_dev']:,}건, 시험 {batch['removed_test']:,}건)을 빼고 다시 학습·평가했습니다. "
                f"기존 보호소의 90일 Brier는 {batch['test_seen']['90']['brier']:.4f}, 기준선은 {batch['aj']['test_seen']['90']['brier']:.4f}로 "
                f"개선 폭 {1 - batch['test_seen']['90']['brier'] / batch['aj']['test_seen']['90']['brier']:.1%}가 유지됐습니다.")
    st.subheader('합성 공고: 어떻게 만들었고, 실제와 얼마나 비슷한가요?')
    st.markdown('실제 공고에는 보호소 연락처와 발견 장소가 들어 있어, 공개 데모에는 합성 공고를 씁니다. 생성기는 결합분포를 조건부 분포의 곱으로 분해하고 '
                f"(보호소 → 지역 → 개체 특성 → 입소 정보 → 종료 원인 → 종료 구간, {syn['columns']}개 열), 각 조건부 분포를 부스팅 분류기로 적합한 뒤 순서대로 표집합니다. "
                f"180일 결과가 확정된 실제 기록 {syn['n_generator_train']:,}건으로 적합하고 {syn['n_real_holdout']:,}건은 비교용으로 남겼습니다.")
    _show(fidelity_frame(v2), {'주변분포 TV': '%.4f', '쌍별 결합 TV': '%.4f', 'C2ST AUC': '%.3f', '하위집단 입양률 오차': '%.3f', 'TSTR 90일 Brier': '%.3f'})
    fid = syn['fidelity']['synthetic']
    reading_guide('TV는 분포 사이의 총변동거리, C2ST는 실제와 합성을 구분하도록 학습한 판별기의 AUC(0.5면 구분 불가)입니다. 실제 자료끼리의 차이를 도달 가능한 상한으로 삼습니다.',
                  f"합성 공고의 판별기 AUC는 {fid['c2st_auc']:.3f}이고, 변수 간 관계를 끊은 독립 표집은 {syn['fidelity']['independent marginals']['c2st_auc']:.3f}입니다. "
                  f"모든 열이 학습 기록과 일치하는 합성 행은 {syn['privacy_exact_match']['synthetic_vs_train']:.2%}로, 실제 표본의 자연 중복률 {syn['privacy_exact_match']['holdout_vs_train']:.1%}보다 낮습니다.",
                  '분포가 비슷하다는 근거이며, 합성 기록이 실제 동물을 나타내는 것은 아닙니다.')
    st.subheader('합성 공고는 몇 건이면 충분한가요?')
    utility = utility_frame(v2)
    _chart(alt.Chart(utility).mark_line(point=True).encode(
        x=alt.X('학습 행 수:Q', scale=alt.Scale(type='log'), axis=alt.Axis(format='~s')), y=alt.Y('90일 Brier:Q', scale=alt.Scale(zero=False), title='실제 시험 집합의 90일 Brier'),
        color=alt.Color('학습 자료:N', scale=alt.Scale(range=['#1f2933', '#8e5bc4']), legend=alt.Legend(orient='bottom')),
        tooltip=['학습 자료:N', alt.Tooltip('학습 행 수:Q', format=','), alt.Tooltip('90일 Brier:Q', format='.4f'), '반복:Q']).properties(height=300), width='stretch')
    synth = utility[utility['학습 자료'] == '합성 행으로 학습'].set_index('학습 행 수')['90일 Brier']
    n = syn['n_generator_train']
    reading_guide('같은 모형을 실제 행 또는 합성 행 n건으로 학습해, 실제 시험 집합에서 평가했습니다. 선이 평평해지는 지점부터는 행을 늘려도 얻는 것이 없습니다.',
                  f"합성 행을 {synth.index.min():,}건에서 {n:,}건으로 늘리면 Brier가 {synth.loc[synth.index.min()]:.4f}에서 {synth.loc[n]:.4f}로 낮아지고, "
                  f"{synth.index.max():,}건에서는 {synth.loc[synth.index.max()]:.4f}입니다. 실제 학습 규모와 같은 약 10만 건을 공개본으로 정했습니다.",
                  f"실제 자료에 합성 행을 더한 증강은 {syn['utility']['real+synthetic'][0]['90']['brier']:.4f}로 이득이 없었습니다. 합성 공고는 성능 향상이 아니라 공개와 시연에만 씁니다.")
    st.markdown('**해석할 때 남는 한계**')
    for item in LIMITATIONS:
        st.markdown('- ' + item)


def summary_cards(v2):
    """(value, description) pairs for the overview cards at the top of the notebook."""
    seen = v2['metrics']['test_seen']; block = seen['adoption']['90']
    fid = v2['synthetic']['fidelity']['synthetic']
    return [
        (f"90일 Brier {block['DT-GBM']['brier']:.3f} · 기준선 {block['AJ']['brier']:.3f}",
         f"검열과 경쟁 사건을 반영한 부스팅 위험률 모형이 시험 {seen['n']:,}건에서 집단 기준선보다 {1 - block['DT-GBM']['brier'] / block['AJ']['brier']:.1%} 낮은 오차를 보였습니다."),
        (f"합성 공고 판별기 AUC {fid['c2st_auc']:.2f}",
         '공개 데모에 쓰는 합성 공고가 실제 분포와 얼마나 비슷한지, 몇 건이면 충분한지를 실제 자료끼리의 차이와 비교해 확인합니다.'),
    ]


def conclusion_points(v2):
    seen, unseen = v2['metrics']['test_seen'], v2['metrics']['test_unseen']
    g, a = seen['adoption']['90']['DT-GBM'], seen['adoption']['90']['AJ']
    mlp, sel = seen['adoption']['90']['DT-MLP'], v2['selection']['valid_nll']
    ug, ua = unseen['adoption']['90']['DT-GBM'], unseen['adoption']['90']['AJ']
    windows = v2['structure']; short = min(windows, key=int)
    s = windows[short]['180']
    geo = v2['ablation'][_ablation_key(v2, 'no geography')]['test_seen']['90']
    animal = v2['ablation'][_ablation_key(v2, 'no breed')]['test_seen']['90']
    syn = v2['synthetic']; n = str(syn['n_generator_train'])
    tstr = lambda key: sum(r['90']['brier'] for r in syn['utility'][key][n]) / len(syn['utility'][key][n])
    return [
        f"**입소 시점의 공고 항목만으로 기준선보다 나은 확률을 냅니다.** 기존 보호소 시험 {seen['n']:,}건에서 90일 Brier는 채택 모형 {g['brier']:.4f}, 집단 기준선 {a['brier']:.4f}로 "
        f"{1 - g['brier'] / a['brier']:.1%} 낮았고(95% 구간 {_ci(a['gbm_minus_this']['brier_ci'])}), AUC는 {g['auc']:.3f}, ECE는 {g['ece']:.3f}입니다.",
        f"**복잡한 모형이 항상 앞서지는 않습니다.** 신경망은 검증 로그손실이 더 낮았지만({sel['DT-MLP']:.4f} 대 {sel['DT-GBM']:.4f}) 시험에서는 부스팅이 근소하게 앞섰고"
        f"({g['brier']:.4f} 대 {mlp['brier']:.4f}), 제외한 보호소에서는 차이가 커졌습니다({ug['brier']:.4f} 대 {unseen['adoption']['90']['DT-MLP']['brier']:.4f}).",
        f"**검열을 반영한 구조는 학습 이력이 짧을수록 중요합니다.** 이력 {short}개월에서는 미종료를 음성으로 둔 분류기의 180일 Brier가 더 높았고({s['naive']['brier']:.4f} 대 위험률 모형 {s['hazard']['brier']:.4f}), "
        '결과가 확정된 기록만 쓰는 분류기는 학습할 수 없었습니다.',
        f"**보호소·지역 정보와 개체 특성이 비슷한 크기로 기여합니다.** 보호소·지역을 빼면 90일 Brier가 {geo['d_brier_point']:+.4f}, 품종·모색·체중·연령을 빼면 {animal['d_brier_point']:+.4f} 나빠졌습니다. "
        f"제외한 보호소에서는 기준선 대비 개선이 {1 - ug['brier'] / ua['brier']:.1%}로 줄어듭니다. 모형이 이 정보에 의존한다는 뜻이며, 특성을 바꾸면 입양이 늘어난다는 뜻이 아닙니다.",
        f"**합성 공고는 실제 자료와 구분되지 않고, 약 10만 건이면 충분합니다.** 판별기 AUC {syn['fidelity']['synthetic']['c2st_auc']:.3f}, "
        f"합성만으로 학습한 모형의 90일 Brier {tstr('synthetic'):.4f}(실제 학습 {tstr('real'):.4f}, 독립 표집 {tstr('independent'):.4f})입니다.",
    ]


def notebook_cells(markdown, code):
    """Cells for the downloadable notebook; they only read the embedded public aggregates."""
    markdown('## 6. 모델 학습과 평가\n\n입소 후 경과일을 12개 구간으로 나누고 구간별·원인별 위험률을 추정하는 이산시간 경쟁위험 모형입니다. '
             '후보 모형은 같은 우도와 입력에서 함수 공간만 바꾸어 비교했고, 주 모형은 부스팅(DT-GBM)으로 실험 전에 지정했습니다.')
    markdown('**읽는 법:** Brier와 ECE는 낮을수록, AUC는 높을수록 좋습니다. `gbm_minus_this`는 채택 모형 − 해당 모형의 차이이며 음수면 채택 모형이 낫습니다. 구간은 보호소 단위 재표집 95% 구간입니다.')
    code("v2 = report['v2']\n"
         "display(pd.DataFrame(v2['selection']['gbm']['grid']))\n"
         "display(pd.Series(v2['selection']['valid_nll'], name='validation_logloss').to_frame())\n"
         "for split in ('test_seen', 'test_unseen'):\n"
         "    rows = [{'split': split, 'horizon': h, 'model': m, 'brier': r['brier'], 'auc': r['auc'], 'ece': r['ece']}\n"
         "            for h, block in v2['metrics'][split]['adoption'].items() for m, r in block.items()]\n"
         "    display(pd.DataFrame(rows))\n"
         "    display(pd.DataFrame(v2['metrics'][split]['causes@90']).T)")
    code("rows = [{'window_months': int(w), 'structure': s, 'brier_180': block['180'][s]['brier']}\n"
         "        for w, block in v2['structure'].items() for s in ('hazard', 'naive', 'complete')]\n"
         "structure = pd.DataFrame(rows).pivot(index='window_months', columns='structure', values='brier_180').sort_index()\n"
         "display(structure)\n"
         "structure[['hazard', 'naive']].plot(marker='o', title='180-day Brier by training history')\nplt.show()")
    markdown('## 7. 입력 묶음의 기여와 검증 근거\n\n입력 묶음을 빼고 같은 절차로 다시 학습한 결과, 참값을 아는 모의 자료에서의 복원, 합성 공고의 유사성·수량·효용입니다.')
    code("rows = [{'change': k, 'd_brier_90_seen': r['test_seen']['90'].get('d_brier_point'), 'brier_90_seen': r['test_seen']['90']['brier']}\n"
         "        for k, r in v2['ablation'].items() if 'test_seen' in r]\n"
         "display(pd.DataFrame(rows))\n"
         "display(pd.DataFrame(v2['simulation']['mae_vs_true_cif']).T)\n"
         "display(pd.DataFrame(v2['synthetic']['fidelity']).T[['marginal_tv_mean', 'pairwise_tv_mean', 'c2st_auc', 'subgroup_adopt90_mae']])\n"
         "utility = v2['synthetic']['utility']\n"
         "curve = pd.DataFrame({k: {int(n): sum(r['90']['brier'] for r in runs) / len(runs) for n, runs in utility[k].items()} for k in ('real', 'synthetic')}).sort_index()\n"
         "display(curve)\ncurve.plot(marker='o', logx=True, title='Train on real / synthetic rows, test on real')\nplt.show()")
    markdown('**남는 한계**\n\n' + '\n'.join('- ' + item for item in LIMITATIONS))
