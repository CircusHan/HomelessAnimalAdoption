"""Executed model evidence for the public aggregate notebook."""
import altair as alt
import pandas as pd
import streamlit as st
from web.notebook_design import FOREST, PALETTE, polish_chart

SPLITS = {'test_seen': '기존 보호기관 · 16,694건', 'test_heldout': '학습에서 제외한 보호기관 · 4,810건'}
MODEL_ORDER = ['AJ', 'logistic', 'hist_boost', 'nn_tabular_raw']


def _chart(chart):
    st.altair_chart(polish_chart(chart), width='stretch', theme=None)


def _frame(frame, rename=None, **kwargs):
    data = frame if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
    if 'column_config' in kwargs and rename:
        kwargs['column_config'] = {rename.get(key, key): value for key, value in kwargs['column_config'].items()}
    st.dataframe(data.rename(columns=rename or {}), hide_index=True, width='stretch', **kwargs)


def _names(frame, labels):
    result = frame.copy()
    if 'model' in result:
        result['model_label'] = result['model'].map(labels)
    return result


def _training(models):
    meta, selected = models['meta'], models['selection']
    counts, chosen = meta['split_counts'], selected['neural']['chosen']
    st.caption(f"90일 입양 기록 예측 · 정형 입력 {meta['feature_count']}개 · {meta['experiment']}")
    st.write('앞에서 정제한 고정본과 동일한 자료·분할입니다. 입양 외 종료 상태를 함께 고려해 90일 이내 입양 기록을 예측하며, 기간은 최종 수정일을 이용한 대리값입니다.')
    flow = [('01 · 학습', counts['train'], '전처리와 후보 모델 학습'), ('02 · 검증', counts['validation'], '검증 오차로 설정·학습 횟수 선택'), ('03 · 최종 재학습', meta['final_train'], '학습+검증으로 전처리·모델 재적합'), ('04 · 고정 시험', counts['test_seen'] + counts['test_heldout'], '성능 평가와 피처 중요도 측정')]
    for column, (title, count, description) in zip(st.columns(4), flow):
        with column.container(border=True):
            st.caption(title)
            st.markdown(f'**{count:,}건**')
            st.caption(description)
    st.caption(f"시험 자료로 전처리·모델을 학습하거나 설정을 선택하지 않았습니다. 확률 보정을 적용하지 않아 calibration {counts['calibration']:,}건은 사용하지 않았습니다. 기존 CPU·텍스트·사진 실험과 합치지 않습니다.")
    st.subheader('어떤 입력을 어떻게 학습했나요?')
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('**전처리도 학습 자료 안에서**')
        st.write('수치형은 중앙값으로 결측을 채우고 평균·표준편차로 표준화합니다. 체중은 log1p, 접수 월은 sin·cos로 변환합니다. 결측 표시를 남기며 범주형은 학습 자료의 상위 범주·결측·기타를 원핫 인코딩합니다.')
        st.caption('후보 비교에서는 학습 집합만, 최종 재학습에서는 학습+검증만으로 전처리 기준을 정합니다. 개별 식별자·기관 신원·결과·기간·설명문·사진은 입력에 넣지 않습니다. 병원 여부는 기관명에서 추출한 이진값입니다.')
    with right:
        st.markdown('**신경망의 구조**')
        st.code(f"{meta['feature_count']}개 입력\n  ↓\nDense {chosen['width']} → SiLU → Dropout 0.1\n  ↓\nDense {chosen['width']} → SiLU → Dropout 0.1\n  ↓\n9개 시간 구간 × 6개 종료 원인\n  ↓ softplus 양의 발생률\n90일 입양 누적발생확률", language=None)
        st.caption('실제 관측 노출시간의 음의 로그우도(NLL)를 최소화합니다. 세 seed의 예측확률을 평균해 최종 성능을 계산합니다.')
    with st.expander('10개 피처 그룹과 변환 후 입력 수'):
        groups = pd.DataFrame(models['feature_groups'])
        groups['source_columns'] = groups['source_columns'].map(', '.join)
        _frame(groups[['label', 'source_columns', 'transformed_columns_count']], {'label': '피처 그룹', 'source_columns': '원본 필드', 'transformed_columns_count': '변환 입력 수'})
    labels = models['model_labels']
    _frame([
        {'모델': labels['AJ'], '학습 방식': '집단 Aalen–Johansen 누적발생률', '설정': '개별 입력을 사용하지 않는 기준선'},
        {'모델': labels['logistic'], '학습 방식': '90일 이진 목표 · 검열 보정 가중치', '설정': f"C {{0.1, 1}} → {selected['logistic']['selected_parameter']:g}"},
        {'모델': labels['hist_boost'], '학습 방식': '비선형 트리 부스팅 · 150회 반복', '설정': f"최대 잎 {{7, 15}} → {selected['hist_boost']['selected_parameter']}"},
        {'모델': labels['nn_tabular_raw'], '학습 방식': '시간 구간별 경쟁위험 신경망', '설정': f"너비 {{64, 128}} → {chosen['width']} · {chosen['epochs']} epoch · 3 seeds"},
    ])
    st.caption('기준 모델은 각 1회 최종 적합, 신경망은 3회 적합 후 확률 앙상블입니다. 계열별 계산 예산은 다릅니다.')
    st.subheader('실제 학습 곡선과 설정 선택')
    history = pd.DataFrame(models['history'])
    history['run_key'] = history.apply(lambda r: f"{r['phase']} / width {r['width']} / seed {r['seed']}", axis=1)
    runs = history['run_key'].drop_duplicates().tolist()
    run = st.selectbox('학습 실행 선택', runs, format_func=lambda k: k.replace('selection', '후보 검증').replace('refit', '최종 재학습').replace('width', '너비'), key='training_run')
    trace = history[history['run_key'] == run]
    losses = [name for name in ['train_nll', 'validation_nll'] if name in trace and trace[name].notna().any()]
    curve = trace.melt(id_vars=['epoch'], value_vars=losses, var_name='series', value_name='nll').dropna()
    curve['series'] = curve['series'].map({'train_nll': '학습 NLL', 'validation_nll': '검증 NLL'})
    line = alt.Chart(curve).mark_line(point=True, strokeWidth=2.4).encode(x=alt.X('epoch:Q', title='학습 반복 (epoch)', axis=alt.Axis(tickMinStep=1)), y=alt.Y('nll:Q', title='음의 로그우도 ↓', scale=alt.Scale(zero=False)), color=alt.Color('series:N', title=None, scale=alt.Scale(domain=['학습 NLL', '검증 NLL'], range=[FOREST, PALETTE[1]])), tooltip=['series:N', 'epoch:Q', alt.Tooltip('nll:Q', format='.4f')])
    if trace.iloc[0]['phase'] == 'selection':
        candidate = next(r for r in selected['neural']['candidates'] if r['width'] == int(trace.iloc[0]['width']))
        marker = alt.Chart(pd.DataFrame({'epoch': [candidate['epochs']]})).mark_rule(strokeDash=[4, 4], color='#8b947e').encode(x='epoch:Q')
        line = line + marker
        st.caption(f"점선: 검증 NLL로 선택한 {candidate['epochs']} epoch. 너비 후보 간 선택은 90일 검증 Brier로 결정했습니다.")
    else:
        st.caption('검증에서 정한 횟수만큼 재학습합니다. 시험 자료로 조기 종료하지 않으므로 검증·시험 곡선은 없습니다.')
    _chart(line.properties(height=290))
    st.caption('NLL은 신경망의 학습 손실로 아래 Brier·AUC와 다른 지표입니다. 학습 NLL은 미니배치·dropout 상태, 검증 NLL은 평가 상태에서 계산합니다.')
    with st.expander('후보별 검증 성능과 전체 학습 기록'):
        baseline = _names(pd.DataFrame(models['selection_baselines']), labels)
        baseline['parameter_name'] = baseline['model'].map({'logistic': 'C', 'hist_boost': '최대 잎 수'})
        _frame(baseline[['model_label', 'parameter_name', 'parameter', 'validation_brier', 'selected']], {'model_label': '모델', 'parameter_name': '설정', 'parameter': '값', 'validation_brier': '검증 Brier ↓', 'selected': '선택'})
        neural = pd.DataFrame(selected['neural']['candidates'])
        neural['selected'] = neural['width'].eq(chosen['width'])
        _frame(neural, {'width': '신경망 너비', 'epochs': '선택 epoch', 'validation_brier_90': '검증 Brier ↓', 'selected': '선택'})
        _frame(trace.drop(columns=['run_key']), {'train_nll': '학습 NLL', 'validation_nll': '검증 NLL', 'elapsed_seconds': '누적 초'})
    st.caption(f"실행 완료: {models['run']['completed_at']} · CPU {models['run']['threads']} threads · 전체 {models['run']['elapsed_seconds']:.1f}초")


def _comparison(models):
    labels = models['model_labels']
    split = st.selectbox('모델 성능을 비교할 시험 집합', list(SPLITS), format_func=SPLITS.get, key='model_split')
    frame = _names(pd.DataFrame(models['performance']), labels)
    frame = frame[frame['split'] == split].copy()
    frame['delta_vs_AJ'] = frame['brier'] - float(frame.loc[frame['model'] == 'AJ', 'brier'].iloc[0])
    n = int(frame.iloc[0]['n'])
    st.write(f'같은 {n:,}건, 같은 90일 목표와 검열 보정 가중치로 계산했습니다. 기존 기관에서는 시간 변화에 대한 성능을, 학습에서 제외한 기관에서는 기관 변화에 대한 성능을 확인합니다.')
    order = [labels[name] for name in MODEL_ORDER]
    for column, metric, title, domain in zip(st.columns(2), ['brier', 'auc'], ['확률 오차 · Brier ↓', '구분 성능 · ROC AUC ↑'], [[0, .25], [0, 1]]):
        with column:
            st.markdown(f'**{title}**')
            chart = alt.Chart(frame).mark_bar(color=FOREST, cornerRadiusEnd=3, size=24).encode(y=alt.Y('model_label:N', title=None, sort=order), x=alt.X(f'{metric}:Q', title=title, scale=alt.Scale(domain=domain)), tooltip=[alt.Tooltip('model_label:N', title='모델'), alt.Tooltip(f'{metric}:Q', format='.4f'), alt.Tooltip('n:Q', title='시험 건수', format=',')])
            if metric == 'auc':
                reference = alt.Chart(pd.DataFrame({'chance': [.5]})).mark_rule(strokeDash=[4, 4], color='#a2ac99').encode(x='chance:Q')
                chart = chart + reference
            _chart(chart.properties(height=215))
    _frame(frame[['model_label', 'n', 'known', 'brier', 'auc', 'logloss', 'average_precision', 'delta_vs_AJ']], {'model_label': '모델', 'n': '시험 기록', 'known': '90일 결과 관측', 'brier': 'Brier ↓', 'auc': 'ROC AUC ↑', 'logloss': 'Log loss ↓', 'average_precision': 'Average precision ↑', 'delta_vs_AJ': 'AJ 대비 ΔBrier ↓'}, column_config={k: st.column_config.NumberColumn(format='%.4f') for k in ['brier', 'auc', 'logloss', 'average_precision', 'delta_vs_AJ']})
    st.caption('Brier는 예측확률과 결과 사이의 제곱 오차, AUC는 입양 기록 사례를 더 높게 구분하는 정도입니다. AJ는 모든 개체에 같은 확률을 주어 AUC가 0.5입니다. 표의 점추정 순위만으로 통계적 우위나 배포 적합성을 확정할 수 없습니다.')
    with st.expander('평균 확률·기관 단위 불확실성·seed별 결과'):
        _frame(frame[['model_label', 'predicted', 'observed', 'effective_n']], {'model_label': '모델', 'predicted': '평균 예측확률', 'observed': '가중 관측 비율', 'effective_n': '가중 유효 표본 수'})
        bootstrap = _names(pd.DataFrame(models.get('paired_cluster_bootstrap', [])), labels)
        if not bootstrap.empty:
            bootstrap = bootstrap[bootstrap['split'] == split]
            _frame(bootstrap[['model_label', 'delta', 'lo', 'hi', 'clusters', 'repeats']], {'model_label': '모델', 'delta': 'AJ 대비 ΔBrier', 'lo': '2.5% 분위수', 'hi': '97.5% 분위수', 'clusters': '기관 수', 'repeats': '재표집 횟수'})
            st.caption('예측쌍을 유지해 기관 단위로 500회 재표집한 95% percentile 구간입니다. 고정 모델·기록된 자료에 조건부이며 모델 재학습·시점 측정오류·다중비교를 반영하지 않습니다.')
        seeds = pd.DataFrame(models.get('seed_metrics', []))
        if not seeds.empty:
            _frame(seeds[seeds['split'] == split][['seed', 'brier', 'auc', 'logloss']], {'seed': '신경망 seed', 'brier': 'Brier ↓', 'auc': 'ROC AUC ↑', 'logloss': 'Log loss ↓'})
            st.caption('앙상블은 세 모델의 확률을 먼저 평균한 뒤 평가합니다. seed별 점수의 단순 평균이 아닙니다.')
    with st.expander('예측확률이 관측 비율과 맞는지 보기'):
        bins = _names(pd.DataFrame(models.get('calibration_bins', [])), labels)
        if not bins.empty:
            bins = bins[(bins['split'] == split) & (bins['n'] >= 30)]
            diagonal = alt.Chart(pd.DataFrame({'p': [0., 1.]})).mark_line(strokeDash=[4, 4], color='#9ba691').encode(x='p:Q', y='p:Q')
            reliability = alt.Chart(bins).mark_line(point=True).encode(x=alt.X('predicted:Q', title='구간 평균 예측확률', scale=alt.Scale(domain=[0, 1])), y=alt.Y('observed:Q', title='가중 입양 기록 비율', scale=alt.Scale(domain=[0, 1])), color=alt.Color('model_label:N', title='모델'), tooltip=['model_label:N', 'n:Q', alt.Tooltip('predicted:Q', format='.3f'), alt.Tooltip('observed:Q', format='.3f')])
            _chart((diagonal + reliability).properties(height=300))
            st.caption('확률을 0.1 간격으로 나누고 30건 이상인 구간만 표시합니다. 점선에 가까울수록 평균 확률과 관측 비율이 비슷합니다. 확률 보정을 학습한 결과는 아닙니다.')


def _importance(models):
    labels = models['model_labels']
    left, right = st.columns(2)
    split = left.selectbox('예측 중요도 시험 집합', list(SPLITS), format_func=SPLITS.get, key='importance_split')
    model = right.selectbox('예측 중요도 모델', MODEL_ORDER, index=3, format_func=labels.get, key='importance_model')
    frame = pd.DataFrame(models['importance'])
    frame = frame[(frame['split'] == split) & (frame['model'] == model)].copy().sort_values('delta_mean', ascending=False)
    base, repeats, n = float(frame.iloc[0]['baseline_brier']), int(frame.iloc[0]['repeats']), int(frame.iloc[0]['n'])
    st.write('학습이 끝난 모델을 고정하고 피처 그룹 하나의 행 순서만 섞었습니다. 관련 원핫 열·수치 변환·결측 표시를 함께 이동하고, 정답과 가중치는 그대로 두었습니다.')
    st.markdown('**ΔBrier = 피처를 섞은 뒤의 오차 − 원래 오차**  \n값이 클수록 해당 정보를 잃었을 때 예측이 나빠졌다는 뜻입니다. 0 근처는 뚜렷한 변화가 없다는 뜻이며, 음수는 섞은 뒤 오차가 작아진 경우입니다.')
    frame['sd_low'], frame['sd_high'] = frame['delta_mean'] - frame['delta_std'], frame['delta_mean'] + frame['delta_std']
    base_chart = alt.Chart(frame).encode(y=alt.Y('label:N', sort=frame['label'].tolist(), title=None))
    bars = base_chart.mark_bar(cornerRadiusEnd=3, size=20).encode(x=alt.X('delta_mean:Q', title='피처 셔플 후 Brier 증가 · 클수록 예측 의존도 높음'), color=alt.condition(alt.datum.delta_mean > 0, alt.value(FOREST), alt.value('#a9b4a0')), tooltip=[alt.Tooltip('label:N', title='피처'), alt.Tooltip('delta_mean:Q', title='평균 ΔBrier', format='.5f'), alt.Tooltip('delta_std:Q', title='셔플 SD', format='.5f')])
    whisker = base_chart.mark_rule(color='#94704c', strokeWidth=2).encode(x='sd_low:Q', x2='sd_high:Q')
    zero = alt.Chart(pd.DataFrame({'zero': [0]})).mark_rule(color='#87947d').encode(x='zero:Q')
    _chart((bars + whisker + zero).properties(height=340))
    st.caption(f'같은 시험 집합 {n:,}건 · 원래 Brier {base:.5f} · 그룹마다 {repeats}회 셔플. 가로선은 평균 ± 셔플 표준편차(SD)입니다. 95% 신뢰구간이 아니며 표본·재학습 불확실성을 나타내지 않습니다.')
    if model == 'AJ':
        st.info('AJ 기준선은 개별 피처를 사용하지 않습니다. 어떤 피처를 섞어도 예측과 오차가 같아 중요도가 0입니다.')
    else:
        positive = frame[frame['delta_mean'] > 0]
        if not positive.empty:
            top = positive.iloc[0]
            st.write(f"이 모델·시험 집합에서 가장 큰 평균 오차 증가는 **{top['label']}**입니다 (ΔBrier {top['delta_mean']:+.5f}). 다른 모델과 기관 집합에서도 같은 경향인지 확인하세요.")
    _frame(frame[['label', 'delta_mean', 'delta_std', 'delta_min', 'delta_max', 'auc_drop_mean', 'repeats']], {'label': '피처 그룹', 'delta_mean': '평균 ΔBrier ↑', 'delta_std': '셔플 SD', 'delta_min': '최소 ΔBrier', 'delta_max': '최대 ΔBrier', 'auc_drop_mean': '평균 AUC 감소 ↑', 'repeats': '반복 수'}, column_config={k: st.column_config.NumberColumn(format='%.5f') for k in ['delta_mean', 'delta_std', 'delta_min', 'delta_max', 'auc_drop_mean']})
    st.warning('예측 중요도는 이 학습 모델이 사용한 정보에 대한 의존도입니다. 인과효과나 입양 촉진 효과가 아닙니다. 상관된 피처는 정보를 대신할 수 있고, 섞은 조합은 실제로 드물 수 있습니다. 시험 중요도를 보고 피처를 고르거나 모델을 재튜닝하지 않았습니다.')
    with st.expander('모델 재로딩 검증·실행 기록·실제 계산 코드'):
        verification = _names(pd.DataFrame(models['verification']), labels)
        verification['split'] = verification['split'].map(SPLITS)
        _frame(verification[['split', 'model_label', 'checked_rows', 'max_prediction_difference', 'brier_difference', 'passed']], {'split': '시험 집합', 'model_label': '모델', 'checked_rows': '대조 기록 수', 'max_prediction_difference': '최대 예측 차이', 'brier_difference': 'Brier 차이', 'passed': '통과'})
        st.caption('저장한 모델·전처리를 재로딩해 원래 모든 시험 예측과 대조한 뒤 중요도를 계산했습니다. 허용 오차: 예측 1e−7, Brier 1e−9.')
        st.json({'protocol': models['protocol'], 'run': models['run'], 'meta': models['meta']})
        for item in models.get('code', []):
            st.markdown(f"**{item['title']}**")
            st.code(item['source'], language='python')
    with st.expander('이번 모델 실험의 한계와 재실행'):
        for text in models['limitations']:
            st.markdown(f'- {text}')
        st.code(models['meta']['reproduce'], language='bash')
        st.caption('학습 재실행에는 로컬 비공개 고정본과 연구용 Python 환경이 필요합니다. 공개 웹과 다운로드 노트북은 실행 완료 집계를 사용합니다.')


def render_model_sections(models: dict, section):
    section('training', '08', '모델 학습 과정', '전처리부터 후보 선택, 최종 재학습까지 실제 실행 기록을 따라갑니다.')
    _training(models)
    section('model-comparison', '09', '같은 조건에서 모델 성능 비교', '같은 목표와 시험 데이터에서 모델이 얼마나 잘 예측했는지 비교합니다.')
    _comparison(models)
    section('predictive-features', '10', '실제 예측에 중요한 피처', '피처를 잃었을 때 고정 모델의 예측이 어떻게 달라지는지 측정합니다.')
    _importance(models)


def append_model_notebook_cells(models: dict, markdown, code):
    """Reproduce public evidence; keep private-data training sources as excerpts."""
    markdown('## 모델 학습 과정\n\n동일 lifecycle 고정본의 독립 90일 정형 실험입니다. 학습에서 전처리·후보를 적합하고 검증으로 설정을 선택한 뒤 학습+검증으로 재학습했습니다. 시험에서는 고정 모델 성능과 중요도만 계산했습니다. 아래 셀은 실행 완료 집계로 표·그래프를 재현합니다. 원자료 학습 재실행에는 비공개 고정본과 연구 환경이 필요합니다.')
    code("models = report['models']\n"
         "display(pd.DataFrame(models['feature_groups']))\n"
         "display(pd.DataFrame(models['selection_baselines']))\n"
         "display(pd.DataFrame(models['selection']['neural']['candidates']))\n"
         "history = pd.DataFrame(models['history'])\n"
         "for (phase, width, seed), trace in history.groupby(['phase', 'width', 'seed'], sort=False):\n"
         "    losses = [c for c in ['train_nll', 'validation_nll'] if c in trace and trace[c].notna().any()]\n"
         "    trace.set_index('epoch')[losses].plot(title=f'{phase} / width {width} / seed {seed}', figsize=(8, 3))\n"
         "    plt.ylabel('Negative log likelihood')\n    plt.tight_layout()\n    plt.show()\n"
         "print('Selected neural configuration:', models['selection']['neural']['chosen'])")
    markdown('## 모델별 성능 비교\n\nBrier·log loss는 낮을수록, ROC AUC·average precision은 높을수록 좋습니다. 같은 시험 집합에서 같은 90일 목표와 검열 보정 가중치를 사용합니다. 신경망은 세 seed의 예측확률 평균입니다. 점추정 순위만으로 통계적 우위나 배포 적합성을 판단하지 않습니다. 기관 bootstrap은 고정 모델에 조건부인 95% percentile 구간이며 모델 재학습·측정오류를 반영하지 않습니다.')
    code("performance = pd.DataFrame(models['performance'])\n"
         "display(performance)\n"
         "for metric in ['brier', 'auc']:\n"
         "    performance.pivot(index='model', columns='split', values=metric).plot.bar(title=f'90-day {metric}', figsize=(9, 4))\n"
         "    plt.ylabel(metric)\n    plt.tight_layout()\n    plt.show()\n"
         "display(pd.DataFrame(models.get('paired_cluster_bootstrap', [])))\n"
         "display(pd.DataFrame(models.get('seed_metrics', [])))\n"
         "display(pd.DataFrame(models.get('calibration_bins', [])))")
    markdown('## 실제 예측 중요도\n\nΔBrier = 셔플 후 오차 − 원래 오차. 관련 변환 열·결측 표시를 함께 섞고 정답·가중치는 고정했습니다. 아래 예시는 신경망의 학습에서 제외한 기관 시험입니다. `model`과 `split`을 바꾸어 다른 결과를 볼 수 있습니다. 오차막대는 5회 셔플 표준편차이며 95% 신뢰구간이 아닙니다. 인과효과도 아닙니다.')
    code("importance = pd.DataFrame(models['importance'])\n"
         "model, split = 'nn_tabular_raw', 'test_heldout'\n"
         "selected_importance = importance[(importance['model'] == model) & (importance['split'] == split)].sort_values('delta_mean')\n"
         "display(selected_importance.drop(columns=['deltas'], errors='ignore'))\n"
         "ax = selected_importance.set_index('feature')['delta_mean'].plot.barh(\n"
         "    xerr=selected_importance['delta_std'].to_numpy(), figsize=(8, 5), title=f'{model} / {split}')\n"
         "ax.axvline(0, color='grey', linewidth=1)\n"
         "ax.set_xlabel('Increase in Brier after permutation (mean +/- shuffle SD)')\n"
         "plt.tight_layout()\nplt.show()\n"
         "display(pd.DataFrame(models['verification']))\n"
         "for limitation in models['limitations']:\n    print('-', limitation)")
    markdown('## 실제 모델 학습·평가·중요도 코드\n\n학습 재실행 명령:\n```sh\n' + models['meta']['reproduce'] + '\n```\n다음은 실제 실행 코드의 발췌입니다. 공개 집계를 재현하는 위 셀과 원자료 학습 코드를 구분합니다.')
    for item in models.get('code', []):
        markdown(f"### {item['title']}\n```python\n{item['source']}\n```")
