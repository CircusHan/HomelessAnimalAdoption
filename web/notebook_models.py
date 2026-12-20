"""Executed model evidence for the public aggregate notebook."""
import altair as alt
import pandas as pd
import streamlit as st
from web.notebook_design import FOREST, PALETTE, polish_chart, reading_guide

SPLITS = {'test_seen': '기존 보호기관 · 16,694건', 'test_heldout': '학습에서 제외한 보호기관 · 4,810건'}
MODEL_ORDER = ['AJ', 'logistic', 'hist_boost', 'nn_tabular_raw']
NEUTRAL = '#8492a6'
TRAIN_READING = ('가로축 epoch는 학습 자료를 한 바퀴 본 횟수, 세로축 NLL은 관측된 종료 원인과 시간을 설명하지 못한 정도입니다. '
                 '낮을수록 좋습니다. 학습선은 연습 문제, 검증선은 설정을 고를 때 따로 둔 문제의 오차입니다. '
                 '학습선만 내려가고 검증선이 멈추거나 올라가면 과적합(연습 자료에 지나치게 맞춤)을 의심합니다.')
BRIER_READING = ('Brier는 예측확률과 실제 결과의 제곱 차이로, 막대가 짧을수록 좋습니다. '
                 '입양 확률 0.8을 예측했다면 입양 기록이 있을 때 (0.8−1)²=0.04, 없을 때 (0.8−0)²=0.64입니다. '
                 '여러 기록의 확률 오차를 모은 값이며 정답률이나 오류율이 아닙니다.')
AUC_READING = ('AUC는 입양 기록 사례와 비입양 사례를 하나씩 골랐을 때 입양 사례에 더 높은 점수를 주는 정도입니다. '
               '동점은 절반으로 세며, 0.5는 구분하지 못하는 기준, 1은 완벽한 순서입니다. 막대가 길수록 좋지만 정확도가 아닙니다.')
PI_READING = ('한 피처 그룹의 값만 기록 사이에서 뒤섞어 그 정보가 쓸모없어졌을 때를 시험합니다. '
              'ΔBrier=섞은 뒤 오차−원래 오차이므로 오른쪽으로 긴 막대일수록 이 모델이 그 정보에 더 의존합니다. '
              '0 근처는 변화가 작고, 음수는 섞은 뒤 오차가 줄었다는 뜻입니다.')
METRIC_CAUTION = ('여기서는 90일 결과를 끝까지 관측하지 못한 기록을 고려하는 IPCW 가중치를 사용합니다. '
                  '관측 중단을 보정하는 가정 아래 계산한 값이며, 단순 전체 정답률로 바꾸어 읽을 수 없습니다. '
                  '점추정 순위만으로 통계적 우위나 배포 적합성을 확정하지 않습니다.')
TRIAL_SCOPE = ('이번 실행에서는 검증 자료만으로 설정을 선택하고 시험 결과로 재튜닝하지 않았습니다. '
               '다만 평가 기간은 이전에 살펴본 과거 자료이므로 처음 보는 독립 시험이나 전향 검증은 아닙니다.')
TRAIN_CAUTION = ('NLL은 90일 Brier·AUC와 다른 학습 지표입니다. 학습 NLL은 가중치가 계속 바뀌는 미니배치의 '
                 'dropout 활성 상태 오차를 모은 값이고, 검증 NLL은 epoch 종료 시점의 한 모델을 dropout 없이 평가한 값입니다. '
                 '같은 조건의 두 추정량이 아니므로 선의 높이 차이만으로 과적합을 확정하지 않습니다.')


def _validation_assessment(models):
    """Explain family comparison from validation evidence, never test ranking."""
    selected = models['selection']
    candidates = [
        (model, min(row['validation_brier'] for row in selected[model]['candidates']))
        for model in ['logistic', 'hist_boost']
    ]
    candidates.append(('nn_tabular_raw', selected['neural']['chosen']['validation_brier_90']))
    ranked = sorted(candidates, key=lambda row: row[1])
    labels = dict(models['model_labels'], nn_tabular_raw='정형 신경망 · seed 0')
    values = ' · '.join(f"{labels[model]} {value:.6f}" for model, value in ranked)
    return (f"**검증 결과로 정당화할 수 있는 선택:** 선택된 후보들의 90일 검증 Brier는 {values}입니다. "
            f"이 제한된 비교에서는 **{labels[ranked[0][0]]}** 후보의 값이 가장 낮아 90일 예측의 우선 검토 대상입니다. "
            '신경망은 시간과 경쟁 종료 원인을 함께 표현하는 비교 모델이며, 더 복잡하다는 이유로 채택하지 않습니다. '
            '여기서 신경망 검증값은 seed 0 후보의 값입니다. 최종 3-seed 앙상블의 검증값은 기록하지 않았으므로 '
            '최종 구성끼리의 검증 우열이나 최종 채택 모델을 확정한 결과로 읽지 않습니다.')


def _comparison_scope(models):
    selected = models['selection']
    counts = [len(selected[name]['candidates']) for name in ['logistic', 'hist_boost', 'neural']]
    return (f"**비교가 답하는 범위:** 로지스틱·부스팅·신경망의 설정 후보는 각각 {counts[0]}·{counts[1]}·{counts[2]}개입니다. "
            '한 번의 시간순 검증에서 선택한 제한된 실험이며 각 모델 계열의 최적 성능을 탐색한 것은 아닙니다.\n\n'
            '| 확인할 수 있는 것 | 이 비교만으로 분리할 수 없는 것 |\n|---|---|\n'
            '| 같은 입력·90일 목표·시험 집합에서 정해진 파이프라인의 성능 | 충분한 탐색 후 모델 계열 전체의 우열 |\n'
            '| 이진 목표 모델과 시간·종료 원인을 학습하는 모델의 결과 차이 | 신경망 구조와 경쟁위험 목적함수 각각의 효과 |\n'
            '| 단일 기준 모델과 3-seed 신경망 확률 앙상블의 결과 | 앙상블 효과와 구조 효과, 동일 계산비용에서의 우열 |\n\n'
            '구조의 추가 가치를 분리하려면 같은 신경망의 이진 목표 대조, 동일 seed·예산 비교가 필요합니다. '
            '그 대조 실험은 현재 결과에 포함하지 않았습니다.')


def _censoring_context(frame):
    n = int(frame.iloc[0]['n'])
    complete = frame['known'].eq(frame['n']).all()
    equal_weights = (frame['effective_n'] - frame['n']).abs().lt(1e-7).all()
    if complete and equal_weights:
        return (f'**이번 시험에서 검열 보정은 무엇을 바꿨나요?** {n:,}건 모두 90일 목표를 관측할 수 있습니다. '
                '이 집합에서 추정한 IPCW 가중치는 모두 1이어서 Brier·AUC·AP·log loss와 평균은 일반적인 비가중 계산과 같습니다. '
                '학습 단계의 검열 처리와 구분해야 하며, 이 시험만으로 검열 모델링의 추가 이득을 입증하지는 않습니다.')
    return (f"**이번 시험의 관측 범위:** {n:,}건 중 {int(frame.iloc[0]['known']):,}건의 90일 목표를 관측할 수 있습니다. "
            'IPCW는 관측 가능한 기록에 가중치를 주며, 관측 중단의 독립성과 충분한 관측 확률을 가정합니다. '
            '가중 유효 표본 수와 원래 기록 수를 함께 확인하세요.')


def _guide(reading, finding, caution=None):
    reading_guide(reading, finding, caution)


def _training_finding(trace):
    trace = trace.sort_values('epoch')
    first, last = trace.iloc[0], trace.iloc[-1]
    result = f"학습 NLL은 {first['train_nll']:.4f}에서 {last['train_nll']:.4f}로 변했습니다. "
    valid = trace.dropna(subset=['validation_nll']) if 'validation_nll' in trace else pd.DataFrame()
    if not valid.empty:
        best = valid.loc[valid['validation_nll'].idxmin()]
        result += f"검증 NLL 최저값은 {int(best['epoch'])}회에서 {best['validation_nll']:.4f}, 마지막 값은 {last['validation_nll']:.4f}입니다. "
        result += ('마지막까지 학습한 모델보다 검증 오차가 작았던 시점의 모델을 후보로 보관했습니다.'
                   if last['validation_nll'] > best['validation_nll'] else '마지막 시점에서 가장 낮은 검증 오차를 기록했습니다.')
    else:
        result += f"검증에서 정한 {int(last['epoch'])}회만큼 최종 재학습한 실행입니다. 이 곡선만으로 새 자료에서도 잘 맞는지는 알 수 없습니다."
    return result


def _metric_finding(frame, metric):
    best = frame.loc[frame[metric].idxmin() if metric == 'brier' else frame[metric].idxmax()]
    baseline = frame.loc[frame['model'] == 'AJ'].iloc[0]
    if metric == 'brier':
        change = baseline['brier'] - best['brier']
        ratio = change / baseline['brier'] if baseline['brier'] else 0
        return (f"현재 선택한 집합의 가장 낮은 점추정은 {best['model_label']} {best['brier']:.5f}입니다. "
                f"AJ 기준 {baseline['brier']:.5f}보다 {change:.5f} 작아 상대 확률 오차가 {ratio:.1%} 감소했습니다. "
                '이는 정확도가 그만큼 올랐다는 뜻이 아닙니다.')
    return (f"현재 가장 높은 점추정은 {best['model_label']} AUC {best['auc']:.4f}입니다. "
            f"입양·비입양 사례 쌍의 순서를 약 {best['auc']:.1%} 수준으로 구분한 값이며, "
            '전체 동물 중 그 비율을 맞혔다는 뜻은 아닙니다. AJ는 같은 확률만 주어 0.5입니다.')


def _importance_finding(frame, label):
    base = float(frame.iloc[0]['baseline_brier'])
    if not (frame['delta_mean'] > 0).any():
        return f'{label}의 원래 Brier는 {base:.5f}이고, 양의 평균 오차 증가를 보인 그룹은 없습니다. AJ는 입력을 사용하지 않아 모든 중요도가 0입니다.'
    top = frame.loc[frame['delta_mean'].idxmax()]
    return (f"{label}에서는 {top['label']}을 섞었을 때 평균 오차 증가가 가장 큽니다. "
            f"Brier {base:.5f} → {base + top['delta_mean']:.5f}, ΔBrier {top['delta_mean']:+.5f}입니다. "
            f"{int(top['repeats'])}회 반복 SD는 {top['delta_std']:.5f}입니다.")


def _rationale(models):
    chosen = models['selection']['neural']['chosen']
    return [
        {'모델': 'AJ · 집단 기준선', '질문·선택 이유': '개별 특성 없이 전체 입양 발생률만 알아도 어디까지 예측할까?',
         '실제 구현': '입양 외 종료와 관측 중단을 고려한 같은 90일 확률', '가정·대가': '개별 차이를 설명하지 못함; 이후 모델이 넘어야 할 기준'},
        {'모델': '로지스틱 · 단순한 규칙', '질문·선택 이유': '피처별 효과를 더하는 단순한 관계로 충분할까?',
         '실제 구현': f"IPCW 가중 이진 학습; 검증으로 규제 설정 C={models['selection']['logistic']['selected_parameter']:g} 선택", '가정·대가': '입력 효과를 더한 뒤 확률로 변환; 복잡한 상호작용은 제한'},
        {'모델': '부스팅 · 여러 조건 규칙', '질문·선택 이유': '체중과 연령 조합처럼 굽은 관계·상호작용이 도움 될까?',
         '실제 구현': f"150개 순차 트리; 최대 잎 {models['selection']['hist_boost']['selected_parameter']}개", '가정·대가': '이전 오차를 보완; 규칙이 늘면 과적합과 해석 부담'},
        {'모델': '신경망 · 시간·종료 원인', '질문·선택 이유': '입양뿐 아니라 다른 종료 원인의 발생 시간도 함께 배울까?',
         '실제 구현': f"9개 시간 구간 × 6개 원인; 너비 {chosen['width']}, {chosen['epochs']}회, 3 seeds", '가정·대가': '구간 안 발생률 일정; 계산·가정 증가가 더 좋은 성능을 보장하지 않음'},
    ]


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
    st.caption(f"확률 보정을 적용하지 않아 calibration {counts['calibration']:,}건은 사용하지 않았습니다. 기존 CPU·텍스트·사진 실험과 합치지 않습니다. " + TRIAL_SCOPE)
    st.subheader('왜 이 모델과 학습 구조를 선택했나요?')
    st.write('복잡한 모델이 반드시 필요한지는 미리 정하지 않았습니다. 집단 기준선 → 단순한 개별 예측 → 조건의 조합 → 시간과 종료 원인을 함께 배우는 방법을 비교합니다. 단순 모델도 질문에 답하고 검증을 통과하면 적절한 선택입니다.')
    st.table(pd.DataFrame(_rationale(models)))
    st.markdown(_validation_assessment(models))
    st.markdown(_comparison_scope(models))
    _guide(
        '90일은 모델들이 같은 질문에 답하도록 미리 고정한 비교 시점입니다. 가장 좋은 기간이라고 탐색해 고른 값은 아닙니다. '
        '로지스틱·부스팅은 “90일 안에 입양 기록이 있는가”를 배우고, 신경망은 입양·자연사·안락사·반환·기증·방사와 시간을 함께 학습한 뒤 같은 90일 입양 확률을 냅니다.',
        f"후보마다 학습 자료 {counts['train']:,}건 안에서만 전처리를 정했습니다. 시간순 검증 {counts['validation']:,}건으로 설정을 고른 뒤 "
        f"{meta['final_train']:,}건으로 재학습하고, 기존 기관과 학습에서 제외한 기관을 나누어 시험합니다. 합성 데이터는 이번 4모델 실험에 사용하지 않았습니다.",
        '기관·시간 변화의 난도를 따로 보기 위한 구조입니다. 정형 입력만 사용했어도 입소 당시 값인지 검증되지는 않았으며, 기간도 실제 사건일 대신 수정일의 대리값입니다.')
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
    st.write(f"신경망에서는 검증 NLL이 가장 낮았던 학습 시점을 보관하고, 너비 후보는 90일 검증 Brier로 비교했습니다. "
             f"그 결과 너비 {chosen['width']}, {chosen['epochs']}회가 선택됐습니다. 마지막 3회 학습은 초기 무작위값(seed)을 바꾼 것으로, "
             '세 예측확률을 먼저 평균한 뒤 성능을 계산합니다. ' + TRIAL_SCOPE)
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
        marker = alt.Chart(pd.DataFrame({'epoch': [candidate['epochs']]})).mark_rule(strokeDash=[4, 4], color=NEUTRAL).encode(x='epoch:Q')
        line = line + marker
        st.caption(f"점선: 검증 NLL로 선택한 {candidate['epochs']} epoch. 너비 후보 간 선택은 90일 검증 Brier로 결정했습니다.")
    else:
        st.caption('검증에서 정한 횟수만큼 재학습합니다. 시험 자료로 조기 종료하지 않으므로 검증·시험 곡선은 없습니다.')
    _chart(line.properties(height=290))
    _guide(TRAIN_READING, _training_finding(trace), TRAIN_CAUTION)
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
    baseline = float(frame.loc[frame['model'] == 'AJ', 'brier'].iloc[0])
    frame['delta_vs_AJ'] = frame['brier'] - baseline
    frame['reduction_pct'] = (baseline - frame['brier']) / baseline * 100 if baseline else 0
    n = int(frame.iloc[0]['n'])
    st.write(f'같은 {n:,}건, 같은 90일 목표와 검열 보정 가중치로 계산했습니다. 기존 기관에서는 시간 변화에 대한 성능을, 학습에서 제외한 기관에서는 기관 변화에 대한 성능을 확인합니다.')
    st.markdown(_censoring_context(frame))
    order = [labels[name] for name in MODEL_ORDER]
    for column, metric, title, domain in zip(st.columns(2), ['brier', 'auc'], ['확률 오차 · Brier ↓', '구분 성능 · ROC AUC ↑'], [[0, .25], [0, 1]]):
        with column:
            st.markdown(f'**{title}**')
            chart = alt.Chart(frame).mark_bar(color=FOREST, cornerRadiusEnd=3, size=24).encode(y=alt.Y('model_label:N', title=None, sort=order), x=alt.X(f'{metric}:Q', title=title, scale=alt.Scale(domain=domain)), tooltip=[alt.Tooltip('model_label:N', title='모델'), alt.Tooltip(f'{metric}:Q', format='.4f'), alt.Tooltip('n:Q', title='시험 건수', format=',')])
            if metric == 'auc':
                reference = alt.Chart(pd.DataFrame({'chance': [.5]})).mark_rule(strokeDash=[4, 4], color=NEUTRAL).encode(x='chance:Q')
                chart = chart + reference
            _chart(chart.properties(height=215))
            _guide(BRIER_READING if metric == 'brier' else AUC_READING, _metric_finding(frame, metric))
    st.caption(METRIC_CAUTION)
    _frame(frame[['model_label', 'n', 'known', 'brier', 'auc', 'logloss', 'average_precision', 'delta_vs_AJ', 'reduction_pct']], {'model_label': '모델', 'n': '시험 기록', 'known': '90일 목표 관측 가능', 'brier': 'Brier ↓', 'auc': 'ROC AUC ↑', 'logloss': 'Log loss ↓', 'average_precision': 'Average precision ↑', 'delta_vs_AJ': 'AJ 대비 ΔBrier ↓', 'reduction_pct': 'AJ 대비 Brier 감소(%)'}, column_config={k: st.column_config.NumberColumn(format='%.4f') for k in ['brier', 'auc', 'logloss', 'average_precision', 'delta_vs_AJ', 'reduction_pct']})
    prevalence = float(frame.iloc[0]['observed'])
    best_ap = frame.loc[frame['average_precision'].idxmax()]
    best_log = frame.loc[frame['logloss'].idxmin()]
    _guide('표의 AP(average precision)는 높은 점수부터 살펴볼 때 입양 기록 사례를 얼마나 잘 모으는지 요약합니다. '
           '입양 비율에 영향을 받으므로 같은 집합의 기준 비율과 비교합니다. Log loss는 틀린 예측을 강하게 확신할수록 큰 벌점을 주며 낮을수록 좋습니다. '
           'AJ 대비 감소(%)는 정확도 변화가 아니라 Brier의 상대 감소입니다.',
           f"이 집합의 가중 입양 기록 비율이자 같은 점수만 주는 AP 기준은 {prevalence:.1%}입니다. "
           f"최고 AP는 {best_ap['model_label']} {best_ap['average_precision']:.4f}, 가장 낮은 log loss는 {best_log['model_label']} {best_log['logloss']:.4f}입니다.",
           '서로 다른 지표는 서로 다른 능력을 봅니다. Brier 순위가 AUC·AP 순위와 같을 필요는 없으며, AP 기준은 단순 전체 입양 비율이 아닌 IPCW 가중 비율입니다.')
    with st.expander('평균 확률·기관 단위 불확실성·seed별 결과'):
        _frame(frame[['model_label', 'predicted', 'observed', 'effective_n']], {'model_label': '모델', 'predicted': '평균 예측확률', 'observed': '가중 관측 비율', 'effective_n': '가중 유효 표본 수'})
        best = frame.loc[frame['brier'].idxmin()]
        _guide('평균 예측확률과 관측 비율이 비슷한지 먼저 봅니다. 둘 다 90일 목표를 관측할 수 있는 기록에 IPCW 가중치를 적용한 평균입니다. '
               '유효 표본 수는 가중치가 불균등할 때 정보량이 어느 정도인지 나타내는 요약값으로, 실제 동물 수와 다릅니다.',
               f"Brier가 가장 낮은 {best['model_label']}의 가중 평균 예측은 {best['predicted']:.1%}, 가중 관측 비율은 {best['observed']:.1%}입니다. "
               f"차이는 {(best['predicted']-best['observed'])*100:+.1f}%p입니다.",
               '전체 평균이 비슷해도 낮은 확률 구간과 높은 확률 구간에서 서로 반대 방향으로 틀릴 수 있습니다. 아래 확률 구간 그래프를 함께 확인합니다.')
        bootstrap = _names(pd.DataFrame(models.get('paired_cluster_bootstrap', [])), labels)
        if not bootstrap.empty:
            bootstrap = bootstrap[bootstrap['split'] == split]
            _frame(bootstrap[['model_label', 'delta', 'lo', 'hi', 'clusters', 'repeats']], {'model_label': '모델', 'delta': 'AJ 대비 ΔBrier', 'lo': '2.5% 분위수', 'hi': '97.5% 분위수', 'clusters': '기관 수', 'repeats': '재표집 횟수'})
            below = int((bootstrap['hi'] < 0).sum())
            _guide('같은 기관의 기록들이 닮을 수 있어 개별 행 대신 기관을 다시 뽑는 bootstrap을 했습니다. '
                   'ΔBrier=모델 오차−AJ 오차이므로 음수면 AJ보다 작습니다. 구간 전체가 0 아래인지, 0을 걸치는지 봅니다.',
                   f"현재 {len(bootstrap)}개 모델의 AJ 대비 구간 중 {below}개가 전체적으로 0 아래입니다. "
                   f"{int(bootstrap.iloc[0]['clusters'])}개 기관을 {int(bootstrap.iloc[0]['repeats'])}회 재표집한 95% percentile 구간입니다.",
                   '비교 대상은 각각 AJ입니다. 이 표는 신경망과 부스팅의 차이가 유의하다는 증거가 아닙니다. 고정 모델에 조건부이며 모델 재학습·시점 측정오류·다중비교를 반영하지 않습니다.')
        seeds = pd.DataFrame(models.get('seed_metrics', []))
        if not seeds.empty:
            seeds = seeds[seeds['split'] == split]
            _frame(seeds[['seed', 'brier', 'auc', 'logloss']], {'seed': '신경망 seed', 'brier': 'Brier ↓', 'auc': 'ROC AUC ↑', 'logloss': 'Log loss ↓'})
            ensemble = frame.loc[frame['model'] == 'nn_tabular_raw'].iloc[0]
            _guide('seed는 무작위 시작점을 정하는 번호입니다. 같은 설정으로 시작점만 바꾸어 학습해도 결과가 달라질 수 있습니다. '
                   '앙상블은 세 모델의 확률을 먼저 평균한 뒤 평가하며, seed별 점수의 평균과 다릅니다.',
                   f"개별 seed의 Brier 범위는 {seeds['brier'].min():.5f}–{seeds['brier'].max():.5f}, 확률 앙상블은 {ensemble['brier']:.5f}입니다.",
                   '3개 시작점만 확인한 범위이며 새 표본에 대한 신뢰구간은 아닙니다. 다른 모델은 1회 최종 학습했으므로 계산 예산도 다릅니다.')
    with st.expander('예측확률이 관측 비율과 맞는지 보기'):
        bins = _names(pd.DataFrame(models.get('calibration_bins', [])), labels)
        if not bins.empty:
            bins = bins[(bins['split'] == split) & (bins['n'] >= 30)]
            diagonal = alt.Chart(pd.DataFrame({'p': [0., 1.]})).mark_line(strokeDash=[4, 4], color=NEUTRAL).encode(x='p:Q', y='p:Q')
            reliability = alt.Chart(bins).mark_line(point=True).encode(x=alt.X('predicted:Q', title='구간 평균 예측확률', scale=alt.Scale(domain=[0, 1])), y=alt.Y('observed:Q', title='가중 입양 기록 비율', scale=alt.Scale(domain=[0, 1])), color=alt.Color('model_label:N', title='모델'), tooltip=['model_label:N', 'n:Q', alt.Tooltip('predicted:Q', format='.3f'), alt.Tooltip('observed:Q', format='.3f')])
            _chart((diagonal + reliability).properties(height=300))
            largest = bins.loc[(bins['observed']-bins['predicted']).abs().idxmax()]
            direction = '과소예측' if largest['observed'] > largest['predicted'] else '과대예측'
            _guide('가로축은 예측확률, 세로축은 그 확률 구간의 가중 관측 비율입니다. 대각선 위라면 실제 비율이 더 높아 과소예측, '
                   '아래라면 예측이 더 높아 과대예측입니다. 대각선에 가까울수록 해당 구간의 확률이 관측과 비슷합니다.',
                   f"표시된 구간 중 차이가 가장 큰 예는 {largest['model_label']}입니다. 평균 예측 {largest['predicted']:.1%}, "
                   f"가중 관측 {largest['observed']:.1%}로 {abs(largest['observed']-largest['predicted'])*100:.1f}%p {direction}했습니다 "
                   f"(관측 가능 기록 {int(largest['n']):,}건).",
                   '확률을 0.1 간격으로 나누고 관측 가능 기록 30건 이상인 구간만 표시합니다. 작은 구간은 흔들릴 수 있고 구간별 신뢰구간은 없습니다. 확률 보정을 학습한 결과는 아닙니다.')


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
    bars = base_chart.mark_bar(cornerRadiusEnd=3, size=20).encode(x=alt.X('delta_mean:Q', title='피처 셔플 후 Brier 증가 · 클수록 예측 의존도 높음'), color=alt.condition(alt.datum.delta_mean > 0, alt.value(FOREST), alt.value(NEUTRAL)), tooltip=[alt.Tooltip('label:N', title='피처'), alt.Tooltip('delta_mean:Q', title='평균 ΔBrier', format='.5f'), alt.Tooltip('delta_std:Q', title='셔플 SD', format='.5f')])
    whisker = base_chart.mark_rule(color=PALETTE[1], strokeWidth=2).encode(x='sd_low:Q', x2='sd_high:Q')
    zero = alt.Chart(pd.DataFrame({'zero': [0]})).mark_rule(color=NEUTRAL).encode(x='zero:Q')
    _chart((bars + whisker + zero).properties(height=340))
    st.caption(f'같은 시험 집합 {n:,}건 · 원래 Brier {base:.5f} · 그룹마다 {repeats}회 셔플. 가로선은 평균 ± 셔플 표준편차(SD)입니다. 95% 신뢰구간이 아니며 표본·재학습 불확실성을 나타내지 않습니다.')
    _guide(PI_READING, _importance_finding(frame, labels[model]),
           '가로선은 반복해서 섞었을 때의 변동(SD)입니다. 신뢰구간이 아니므로 겹침만으로 피처 순위의 유의성을 판단하지 않습니다. '
           '중요도가 높다고 그 특성을 바꾸면 입양이 늘어난다는 뜻은 아닙니다. 상관된 피처가 정보를 대신할 수도 있습니다.')
    if model == 'AJ':
        st.info('AJ 기준선은 개별 피처를 사용하지 않습니다. 어떤 피처를 섞어도 예측과 오차가 같아 중요도가 0입니다.')
    else:
        positive = frame[frame['delta_mean'] > 0]
        if not positive.empty:
            top = positive.iloc[0]
            st.write(f"이 모델·시험 집합에서 가장 큰 평균 오차 증가는 **{top['label']}**입니다 (ΔBrier {top['delta_mean']:+.5f}). 다른 모델과 기관 집합에서도 같은 경향인지 확인하세요.")
    _frame(frame[['label', 'delta_mean', 'delta_std', 'delta_min', 'delta_max', 'auc_drop_mean', 'repeats']], {'label': '피처 그룹', 'delta_mean': '평균 ΔBrier ↑', 'delta_std': '셔플 SD', 'delta_min': '최소 ΔBrier', 'delta_max': '최대 ΔBrier', 'auc_drop_mean': '평균 AUC 감소 ↑', 'repeats': '반복 수'}, column_config={k: st.column_config.NumberColumn(format='%.5f') for k in ['delta_mean', 'delta_std', 'delta_min', 'delta_max', 'auc_drop_mean']})
    st.warning('예측 중요도는 이 학습 모델이 사용한 정보에 대한 의존도입니다. 인과효과나 입양 촉진 효과가 아닙니다. 상관된 피처는 정보를 대신할 수 있고, 섞은 조합은 실제로 드물 수 있습니다. ' + TRIAL_SCOPE)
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
    labels = models['model_labels']
    chosen = models['selection']['neural']['chosen']
    rationale = _rationale(models)
    columns = list(rationale[0])
    markdown('## 왜 이 모델과 학습 구조인가요?\n\n복잡한 모델이 필요하다고 미리 가정하지 않았습니다. 집단 기준선, 단순한 개별 예측, 조건의 조합, 시간·종료 원인의 공동 학습을 비교합니다. 단순 모델도 질문에 답하고 검증을 통과하면 적절합니다. **합성 데이터는 이번 4모델 실험에 사용하지 않았습니다.**')
    markdown('| ' + ' | '.join(columns) + ' |\n|' + '|'.join(['---'] * len(columns)) + '|\n' +
             '\n'.join('| ' + ' | '.join(str(row[key]) for key in columns) + ' |' for row in rationale))
    markdown(_validation_assessment(models))
    markdown(_comparison_scope(models))
    markdown('90일은 같은 질문으로 비교하려고 미리 고정한 시점이며 최적 기간이라고 탐색한 값은 아닙니다. 로지스틱·부스팅은 90일 입양 여부를, 신경망은 6개 종료 원인과 시간을 배운 뒤 같은 90일 입양 확률을 냅니다. 정형 입력만 사용해도 입소 당시 값인지 검증되지는 않았고, 사건 시간도 수정일에 의존합니다.\n\n후보 전처리는 학습 자료만, 최종 전처리는 학습+검증만으로 정했습니다. 시간순 검증과 기관 분리로 기존 기관의 시간 변화·새 기관의 변화를 따로 평가합니다. 시험 결과로 설정을 다시 고르지 않았습니다.')
    markdown(TRIAL_SCOPE)
    markdown('## 모델 학습 과정\n\n동일 lifecycle 고정본의 독립 90일 정형 실험입니다. 학습에서 전처리·후보를 적합하고 검증으로 설정을 선택한 뒤 학습+검증으로 재학습했습니다. 시험에서는 고정 모델 성능과 중요도만 계산했습니다. 아래 셀은 실행 완료 집계로 표·그래프를 재현합니다. 원자료 학습 재실행에는 비공개 고정본과 연구 환경이 필요합니다.')
    markdown('**학습 곡선 읽는 법**  \n' + TRAIN_READING +
             f"\n\n검증 NLL 최소 시점의 모델을 보관한 뒤 너비는 90일 검증 Brier로 비교해 **너비 {chosen['width']}, {chosen['epochs']}회**를 선택했습니다. " + TRAIN_CAUTION + ' 최종 3개 seed는 무작위 시작점이 다른 학습이며, 확률을 먼저 평균한 뒤 평가합니다.')
    history = pd.DataFrame(models['history'])
    for (phase, width, seed), trace in history.groupby(['phase', 'width', 'seed'], sort=False):
        markdown(f"**이번 결과 · {phase} / 너비 {width} / seed {seed}**  \n" + _training_finding(trace))
    code("from IPython.display import Markdown, display\nmodels = report['models']\n"
         f"palette = {PALETTE!r}\n"
         "display(pd.DataFrame(models['feature_groups']))\n"
         "display(pd.DataFrame(models['selection_baselines']))\n"
         "display(pd.DataFrame(models['selection']['neural']['candidates']))\n"
         "history = pd.DataFrame(models['history'])\n"
         "for (phase, width, seed), trace in history.groupby(['phase', 'width', 'seed'], sort=False):\n"
         "    losses = [c for c in ['train_nll', 'validation_nll'] if c in trace and trace[c].notna().any()]\n"
         "    trace.set_index('epoch')[losses].plot(title=f'{phase} / width {width} / seed {seed}', figsize=(8, 3), color=palette)\n"
         "    plt.ylabel('Negative log likelihood')\n    plt.tight_layout()\n    plt.show()\n"
         "    first, last = trace.iloc[0], trace.iloc[-1]\n"
         "    display(Markdown(f\"**읽는 법:** epoch는 자료 한 바퀴 학습, NLL은 낮을수록 좋은 학습 오차입니다. **현재 결과:** 학습 NLL {first['train_nll']:.4f} → {last['train_nll']:.4f}.\"))\n"
         "    if 'validation_nll' in losses:\n"
         "        best = trace.loc[trace['validation_nll'].idxmin()]\n"
         "        display(Markdown(f\"검증 NLL 최저 {best['validation_nll']:.4f}는 {int(best['epoch'])}회입니다. 학습선만 하락하고 검증선이 상승하면 과적합을 의심하지만 두 계산 조건 차이도 고려합니다.\"))\n"
         "    else:\n        display(Markdown('검증에서 정한 횟수로 재학습했습니다. 이 학습선만으로 새 자료의 성능을 판단할 수 없습니다.'))\n"
         "print('Selected neural configuration:', models['selection']['neural']['chosen'])")
    markdown('## 모델별 성능 비교\n\nBrier·log loss는 낮을수록, ROC AUC·average precision은 높을수록 좋습니다. 같은 시험 집합에서 같은 90일 목표와 검열 보정 가중치를 사용합니다. 신경망은 세 seed의 예측확률 평균입니다. 점추정 순위만으로 통계적 우위나 배포 적합성을 판단하지 않습니다. 기관 bootstrap은 고정 모델에 조건부인 95% percentile 구간이며 모델 재학습·측정오류를 반영하지 않습니다.')
    markdown('**Brier 그래프 읽는 법**  \n' + BRIER_READING + '\n\n**AUC 그래프 읽는 법**  \n' + AUC_READING + '\n\n' + METRIC_CAUTION +
             '\n\n아래 그래프는 색으로 시험 집합을 구분합니다. 같은 색끼리 모델을 비교하세요. 두 집합은 난도가 달라 점수를 합치지 않습니다.')
    for split, split_label in SPLITS.items():
        frame = _names(pd.DataFrame(models['performance']), labels)
        frame = frame[frame['split'] == split].copy()
        markdown(_censoring_context(frame))
        best_ap = frame.loc[frame['average_precision'].idxmax()]
        best_log = frame.loc[frame['logloss'].idxmin()]
        markdown(f'### 이번 결과 · {split_label}\n\n' + _metric_finding(frame, 'brier') + '\n\n' + _metric_finding(frame, 'auc') +
                 f"\n\nAP는 높은 점수부터 볼 때 입양 사례를 얼마나 잘 모으는지 요약합니다. 입양 비율에 영향을 받아 이 집합의 **가중 입양 비율 {frame.iloc[0]['observed']:.1%}**를 기준으로 봅니다. 최고 AP는 {best_ap['model_label']} {best_ap['average_precision']:.4f}입니다. Log loss는 확신하고 틀린 예측에 큰 벌점을 주며, 최저는 {best_log['model_label']} {best_log['logloss']:.4f}입니다. 지표들이 같은 모델을 1위로 고를 필요는 없습니다.")
        bootstrap = pd.DataFrame(models.get('paired_cluster_bootstrap', []))
        if not bootstrap.empty:
            boot = bootstrap[bootstrap['split'] == split]
            markdown('**기관 bootstrap 표 읽는 법**  \n같은 기관 안의 기록이 닮을 수 있어 기관 단위로 다시 뽑았습니다. ΔBrier=모델−AJ이므로 음수면 AJ보다 오차가 작습니다. '
                     f"{int(boot.iloc[0]['clusters'])}개 기관을 {int(boot.iloc[0]['repeats'])}회 재표집했고 {len(boot)}개 중 {int((boot['hi'] < 0).sum())}개 구간 전체가 0 아래입니다. "
                     '각각 AJ와 비교한 95% 구간이며 신경망과 부스팅 간 유의성의 근거가 아닙니다. 재학습·측정오류·다중비교는 반영하지 않습니다.')
        seeds = pd.DataFrame(models.get('seed_metrics', []))
        if not seeds.empty:
            seeds = seeds[seeds['split'] == split]
            ensemble = frame.loc[frame['model'] == 'nn_tabular_raw'].iloc[0]
            markdown(f"**seed·평균 확률 표 읽는 법**  \n개별 신경망의 Brier는 {seeds['brier'].min():.5f}–{seeds['brier'].max():.5f}, 확률 앙상블은 {ensemble['brier']:.5f}입니다. 이 범위는 신뢰구간이 아니며, 다른 모델은 최종 1회 학습해 계산 예산이 다릅니다.\n\n관측 가능 기록에 IPCW 가중치를 적용한 신경망 평균 예측은 {ensemble['predicted']:.1%}, 가중 관측 비율은 {ensemble['observed']:.1%}입니다. 가중치가 모두 1인 현재 시험에서는 전체 산술평균과 같습니다. 평균이 비슷해도 구간별 오차가 상쇄될 수 있습니다.")
    code("performance = pd.DataFrame(models['performance'])\n"
         "aj = performance[performance['model'] == 'AJ'].set_index('split')['brier']\n"
         "performance['AJ-relative Brier reduction (%)'] = (performance['split'].map(aj)-performance['brier']) / performance['split'].map(aj) * 100\n"
         "display(performance)\n"
         "for metric in ['brier', 'auc']:\n"
         "    performance.pivot(index='model', columns='split', values=metric).plot.bar(title=f'90-day {metric}', figsize=(9, 4), color=palette)\n"
         "    plt.ylabel(metric)\n    plt.tight_layout()\n    plt.show()\n"
         "display(pd.DataFrame(models.get('paired_cluster_bootstrap', [])))\n"
         "display(pd.DataFrame(models.get('seed_metrics', [])))\n"
         "display(pd.DataFrame(models.get('calibration_bins', [])))")
    markdown('### 예측확률은 관측 비율과 맞나요?\n\n**읽는 법**  \n가로축은 구간 평균 예측확률, 세로축은 IPCW 가중 관측 비율입니다. 대각선 위는 실제 비율이 더 높아 과소예측, 아래는 예측이 더 높아 과대예측입니다. 확률 0.1 간격의 구간 중 관측 가능 기록 30건 이상만 그립니다. 작은 구간은 불안정하고 구간별 신뢰구간은 없습니다. 확률 보정을 학습한 결과도 아닙니다.')
    bins = _names(pd.DataFrame(models.get('calibration_bins', [])), labels)
    if not bins.empty:
        for split, split_label in SPLITS.items():
            chosen_bins = bins[(bins['split'] == split) & (bins['n'] >= 30)]
            if not chosen_bins.empty:
                largest = chosen_bins.loc[(chosen_bins['observed'] - chosen_bins['predicted']).abs().idxmax()]
                direction = '과소예측' if largest['observed'] > largest['predicted'] else '과대예측'
                markdown(f"**이번 결과 · {split_label}**  \n표시 구간 중 가장 큰 차이는 {largest['model_label']}: 예측 {largest['predicted']:.1%}, 관측 {largest['observed']:.1%}로 {abs(largest['observed']-largest['predicted'])*100:.1f}%p {direction}입니다 (관측 가능 {int(largest['n']):,}건).")
        code("bins = pd.DataFrame(models['calibration_bins'])\n"
             "for split, split_bins in bins[bins['n'] >= 30].groupby('split'):\n"
             "    fig, ax = plt.subplots(figsize=(6, 5))\n"
             "    ax.plot([0, 1], [0, 1], '--', color='grey')\n"
             "    for index, (model_name, group) in enumerate(split_bins.groupby('model')):\n"
             "        ax.plot(group['predicted'], group['observed'], marker='o', label=model_name, color=palette[index % len(palette)])\n"
             "    ax.set(title=split, xlabel='Mean predicted probability', ylabel='IPCW-weighted observed proportion', xlim=(0, 1), ylim=(0, 1))\n"
             "    ax.legend()\n    plt.tight_layout()\n    plt.show()")
    markdown('## 실제 예측 중요도\n\nΔBrier = 셔플 후 오차 − 원래 오차. 관련 변환 열·결측 표시를 함께 섞고 정답·가중치는 고정했습니다. 아래 예시는 신경망의 학습에서 제외한 기관 시험입니다. `model`과 `split`을 바꾸어 다른 결과를 볼 수 있습니다. 오차막대는 5회 셔플 표준편차이며 95% 신뢰구간이 아닙니다. 인과효과도 아닙니다.')
    importance = pd.DataFrame(models['importance'])
    default = importance[(importance['model'] == 'nn_tabular_raw') & (importance['split'] == 'test_heldout')]
    markdown('**읽는 법**  \n' + PI_READING + '\n\n**이번 결과 · 신경망 / 학습에서 제외한 기관**  \n' +
             _importance_finding(default, labels['nn_tabular_raw']) + '\n\n상관된 피처가 정보를 대신할 수 있고 셔플로 드문 조합이 만들어질 수 있습니다. 가로선의 겹침으로 피처 순위 유의성을 판단하지 않습니다. 중요도가 높다고 그 특성을 바꾸면 입양이 늘어난다는 뜻은 아닙니다.')
    code("importance = pd.DataFrame(models['importance'])\n"
         "model, split = 'nn_tabular_raw', 'test_heldout'\n"
         "selected_importance = importance[(importance['model'] == model) & (importance['split'] == split)].sort_values('delta_mean')\n"
         "display(selected_importance.drop(columns=['deltas'], errors='ignore'))\n"
         "ax = selected_importance.set_index('feature')['delta_mean'].plot.barh(\n"
         "    xerr=selected_importance['delta_std'].to_numpy(), figsize=(8, 5), title=f'{model} / {split}', color=palette[0])\n"
         "ax.axvline(0, color='grey', linewidth=1)\n"
         "ax.set_xlabel('Increase in Brier after permutation (mean +/- shuffle SD)')\n"
         "plt.tight_layout()\nplt.show()\n"
         "top = selected_importance.iloc[-1]\n"
         "display(Markdown(f\"**현재 선택 결과:** {model} / {split}, 가장 큰 평균 변화: {top['label']} ΔBrier {top['delta_mean']:+.5f}. 원래 {top['baseline_brier']:.5f} → 섞은 뒤 {top['permuted_brier_mean']:.5f}.\"))\n"
         "display(pd.DataFrame(models['verification']))\n"
         "for limitation in models['limitations']:\n    print('-', limitation)")
    markdown('## 실제 모델 학습·평가·중요도 코드\n\n학습 재실행 명령:\n```sh\n' + models['meta']['reproduce'] + '\n```\n다음은 실제 실행 코드의 발췌입니다. 공개 집계를 재현하는 위 셀과 원자료 학습 코드를 구분합니다.')
    for item in models.get('code', []):
        markdown(f"### {item['title']}\n```python\n{item['source']}\n```")
