"""Critical methodological review, shared by the page and downloadable notebook."""
import streamlit as st

REPO = 'https://github.com/CircusHan/HomelessAnimalAdoption/blob/main/'
COHORT_NAMES = {
    'train': '후보 학습', 'validation': '설정 검증', 'final_fit': '최종 재학습',
    'test_seen': '시험 · 기존 기관', 'test_heldout': '시험 · 학습 제외 기관',
    'calibration': '보정용 · 이번 실험 미사용', 'unused': '기간·기관 설계상 미사용',
    'excluded': '시간 분석 제외', 'test_unseen_other': '시험 · 기타 신규 기관',
    'test_calibration_only': '시험 · 보정기에만 등장한 기관',
}


def _table(headers, rows):
    def cell(value):
        return str(value).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows])


def review_summary(report):
    coverage = report['review']['evaluation_coverage']
    return (
        '**리뷰 판정: 계산 검증과 재현성은 확인했지만, 입소 시점의 실제 입양 예측이 검증된 것은 아닙니다.** '
        '모델 재로딩 일치는 수학적 정확성과 다르므로 해석 가능한 정답이 있는 계산 테스트도 함께 확인했습니다.\n\n'
        '- **가장 큰 한계는 목표와 입력 시점입니다.** 수정일은 실제 사건일이 아니며, 현재 스냅샷의 중성화·체중 등이 입소 당시 값인지는 확인되지 않았습니다.\n'
        '- **모든 처리가 학습 집합 안에서 결정된 것은 아닙니다.** 중앙값·표준화·범주 사전은 학습 자료로만 적합했지만, 일괄 수정 제외는 전체 수집본을 사용한 후향적 품질 규칙입니다.\n'
        '- **신경망의 필요성을 성능으로 입증하지 못했습니다.** 90일 검증 후보 중 부스팅이 더 낮은 Brier를 보였습니다. 신경망은 시간과 경쟁 종료 원인을 함께 모델링하는 비교 방법입니다.\n'
        f"- **평가 모집단을 한정합니다.** 주 성능표는 해당 기간 적격 {coverage['eligible_test_window_n']:,}건 중 "
        f"{coverage['primary_test_n']:,}건({coverage['coverage']:.2%})이며, 나머지 {coverage['omitted_test_n']:,}건을 포함한 전체 기관 성능이 아닙니다.\n\n"
        '아래 보완 분석은 기존 결과를 본 뒤 수행한 **사후 진단**입니다. 원래 성능표를 교체하거나 시험 결과에 맞춰 모델을 다시 고르지 않았습니다.'
    )


def review_blocks(report):
    audit = report['review']
    coverage = audit['evaluation_coverage']
    accounting = _table(['분할', '기록 수', '기관 수', '실제 접수일 범위', '이번 실험에서의 역할'], [
        [COHORT_NAMES.get(r['split'], r['split']), f"{r['n']:,}", r['agencies'],
         f"{r['intake_start']} ~ {r['intake_end']}", r['use']] for r in audit['split_accounting']])
    omitted = {r['split']: r['n'] for r in audit['split_accounting']}
    accounting += (
        f"\n\n전체 분할 합계는 {audit['meta']['source_rows']:,}건입니다. 최종 재학습은 학습+검증을 합친 재사용 단계이므로 별도 원자료 행으로 더하지 않습니다. "
        f"시험 기간의 기타 신규 기관 {omitted['test_unseen_other']:,}건과 보정기에만 등장한 기관 {omitted['test_calibration_only']:,}건, 합계 {coverage['omitted_test_n']:,}건은 주 비교에서 제외됐습니다. "
        '분할 이름의 ‘미사용’은 오류 기록이라는 뜻이 아닙니다. 새 기관의 이전 기록을 학습에서 격리하거나, 기간 간격을 둔 설계로 빠진 자료입니다. '
        '2024년 하반기 보정용 자료도 이번 보정 전 비교에는 사용하지 않았습니다. '
        '2025년 상반기 자료는 이 보정 집합과 다른, 평가 전 공백으로 보류한 자료입니다.\n\n'
        '**접수일과 관측 마감일은 다릅니다.** 접수일로 집합을 나눈 뒤, 다음 표의 관측 마감일 이후 사건은 가려서 목표를 계산합니다. '
        '단, 가리는 날짜 자체가 실제 사건일 대신 최종 수정일이라는 한계가 남습니다.'
    )
    accounting += '\n\n' + _table(['미사용 자료의 세부 이유', '기록 수'],
                                  [[r['reason'], f"{r['n']:,}"] for r in audit['unused_breakdown']])
    accounting += ('\n\n기존 기관과 제외 기관은 기관뿐 아니라 동물 구성도 다릅니다. 점수 차이를 기관 이동만의 인과효과로 해석하지 않습니다. '
                   '공고 ID의 중복 없음은 공고 단위의 유일성 검증이며, 서로 다른 공고가 반드시 다른 동물이라는 증거는 아닙니다.')
    diagnostics = _table(['집합', '전체', '90일 이전 검열', '관측 마감일', 'G(90−)', '양의 가중치 범위'], [
        [COHORT_NAMES.get(r['cohort'], r['cohort']), f"{r['n']:,}", f"{r['censored_before_90']:,}",
         r['cutoff'], f"{r['g90_before']:.4f}", f"{r['min_positive_weight']:.4f} ~ {r['max_weight']:.4f}"]
        for r in audit['horizon_diagnostics']])
    train = next(r for r in audit['horizon_diagnostics'] if r['cohort'] == 'train')
    diagnostics += (
        '\n\n**검열**은 입양하지 않았다는 뜻이 아니라, 90일 결과를 알기 전에 관측이 끝났다는 뜻입니다. '
        '**G(90−)**는 90일 직전까지 관측이 이어질 확률의 추정치이며, 관측된 사례에 역확률 가중치를 줍니다.\n\n'
        f"후보 학습의 {train['censored_before_90']:,}/{train['n']:,}건({train['censored_before_90']/train['n']:.2%})에 실제로 이 처리가 필요했습니다. "
        '**검증·최종 재학습·두 시험 집합은 90일 가중치가 모두 1입니다.** 이 시험의 Brier·AUC·AP는 일반 이진 지표와 같습니다. '
        '따라서 현재 성능표는 검열 보정 자체의 이득을 입증하지 않습니다.\n\n'
        '**남는 가정:** 주변 Kaplan–Meier 가중치는 관측 중단과 사건이 독립이라는 가정이 필요합니다. '
        '연말 접수일수록 행정 마감까지 추적 시간이 짧고 접수 계절도 입력에 들어가므로, 이 가정은 자동으로 성립하지 않습니다. '
        '아래 완전 추적 학습 실험은 이 우려를 점검하는 한 가지 진단입니다.'
    )
    comparisons = audit['pairwise_comparisons']
    labels = report['models']['model_labels']
    paired = _table(['시험 집합', '차이 방향', 'Brier 차이', '기관 bootstrap 95% 구간', '기관 수 / 최대 기관 비중'], [
        [COHORT_NAMES[r['split']], f"{labels[r['model']]} − {labels[r['reference']]}",
         f"{r['delta']:+.5f}", f"[{r['lo']:+.5f}, {r['hi']:+.5f}]" if r['lo'] is not None else '추정 불가',
         f"{r['clusters']} / {r['largest_cluster_fraction']:.1%}"] for r in comparisons])
    paired += ('\n\n음수이면 앞 모델의 오차가 작습니다. 같은 기록의 두 예측을 짝지어 비교하고, 기관 단위로 다시 뽑아 구간을 구했습니다. '
               '**0을 포함하면 이 절차로 차이의 방향을 확정하기 어렵습니다.** 0을 포함하지 않아도 일반적인 모델 우승 선언은 아닙니다. '
               '고정된 모델·기관 표본에 조건부인 사후 구간이며 재학습, 다른 기간, 데이터 정제, 사건일 오류의 불확실성을 포함하지 않습니다. '
               '여러 비교의 동시 신뢰수준을 보장하는 보정도 하지 않았습니다. 기관별 크기가 달라 큰 기관의 영향도 남습니다.')
    checks = _table(['검증 방법', '확인하는 것', '확인하지 못하는 것'], [
        ['상수 발생률의 해석해와 NLL·CIF 대조', '공식으로 직접 계산한 정답과 수치 구현 일치', '실제 데이터가 그 분포를 따른다는 주장'],
        ['확률 보존·단조성·미래 구간 불변성', '생존+6원인 확률의 합=1, CIF 감소 없음, 미래 발생률이 과거 예측을 바꾸지 않음', '확률의 실제 보정 성능'],
        ['동률·구간 경계·검열·경쟁 종료 사례', '다른 종료를 알려진 음성으로 처리, 검열에 가짜 사건을 더하지 않음', '원자료 상태와 날짜의 진위'],
        ['합성 20,000건의 알려진 발생률 복원', '알려진 확률 모형에서 학습과 최적화의 동작', '실제 자료 분포와의 유사성·합성 증강 성능'],
        ['입력 허용 목록·학습 전용 통계·저장 재로딩', '금지된 결과 필드의 직접 입력 방지와 저장 전후 계산 일치', '허용 피처가 입소 이후 수정됐는지 여부'],
    ])
    checks += (
        '\n\n해석해·경계 사례를 포함한 기존 계산 테스트 **15개(경쟁위험 6개, 신경망/전처리 9개)**를 이번 리뷰에서 다시 통과했습니다. '
        '합성 20,000건은 구현을 시험하는 별도 단위 테스트용 데이터입니다. 주 4모델 성능표의 실제 학습 자료에 추가하지 않았습니다.\n\n'
        f"[경쟁위험 계산 테스트]({REPO}tests/research/test_competing.py) · "
        f"[신경망·전처리 계산 테스트]({REPO}tests/research/test_cpu_survival.py)\n\n"
        '**재현의 범위:** 다운로드 노트북의 Run All은 내장된 공개 집계로 표와 그래프를 다시 만듭니다. '
        '그 자체로 원자료를 정제하거나 모델을 다시 학습하는 것은 아닙니다. 전체 재학습에는 비공개 고정본과 학습 환경이 필요합니다. '
        '동일 실행 환경에서 재현됐다는 사실도 다른 운영체제·라이브러리 버전에서의 비트 단위 일치를 보장하지 않습니다.'
    )
    cleaning = ('**규칙을 둘로 나눕니다.** 미래 출생·불가능한 체중 등의 고정 범위 검사는 사전에 정한 처리이고, '
                '중앙값·표준화·범주 사전은 학습 집합에서 적합합니다. 반면 일괄 수정 의심일은 전체 최종 수집본의 날짜별 빈도를 보고 정했습니다. '
                '이 마지막 규칙은 결과 관측 후에 평가 모집단을 바꾸는 선택이므로, 입소 시점에 그대로 쓸 수 있는 절차가 아닙니다.\n\n')
    if audit.get('cleaning_sensitivity'):
        cleaning += _table(['빈도 기준 배수', '실제 임계 건수', '의심 날짜 수', '해당 기록 수'], [
            [r['factor'], r['threshold'], r['flagged_days'], f"{r['flagged_rows']:,}"] for r in audit['cleaning_sensitivity']])
        cleaning += ('\n\n원래 규칙 주변의 임계값을 바꿔 **제외 집계가 얼마나 달라지는지** 확인한 진단입니다. '
                     '이를 이용해 좋은 시험 점수가 나오는 정제 기준을 선택하지 않았습니다. 이 표는 정제별 모델 성능의 민감도 실험을 대신하지 않습니다.')
    return [
        ('누가 학습·평가에 포함됐나요?', accounting),
        ('검열 보정은 실제로 어디서 작동했나요?', diagnostics),
        ('90일 추적이 가능한 학습 자료로 바꾸면?', sensitivity_markdown(report)),
        ('모델 간 작은 차이는 얼마나 확실한가요?', paired),
        ('정제 규칙은 어느 시점의 정보를 사용했나요?', cleaning),
        ('재로딩 외에 수학적 구현도 확인했나요?', checks),
    ]


def sensitivity_markdown(report):
    experiment = report['sensitivity']
    labels = dict(report['models']['model_labels'], nn_tabular_raw='정형 신경망 · seed 0')
    cohorts = {r['cohort']: r for r in experiment['training_cohorts']}
    full, mature = cohorts['all_2023'], cohorts['mature_90']
    values = {(r['cohort'], r['model']): r for r in experiment['performance']}
    rows = [[labels[r['model']], f"{values['all_2023', r['model']]['brier']:.5f}",
             f"{values['mature_90', r['model']]['brier']:.5f}", f"{r['delta_brier_mature_minus_all']:+.5f}"]
            for r in experiment['differences']]
    full_best = min((r for r in experiment['performance'] if r['cohort'] == 'all_2023'), key=lambda r: r['brier'])
    mature_best = min((r for r in experiment['performance'] if r['cohort'] == 'mature_90'), key=lambda r: r['brier'])
    return (
        f"원래 학습 {full['n']:,}건과, 관측 마감일까지 최소 90일이 지난 접수 자료 {mature['n']:,}건을 비교했습니다. "
        f"후자는 {experiment['protocol']['mature_admission_max']}까지 접수한 기록이며, 결과가 빨리 나온 사례만 골라낸 것이 아닙니다. "
        f"두 조건 모두 같은 검증 {experiment['validation']['n']:,}건을 평가했습니다.\n\n"
        '기존에 고른 설정을 고정하고 조건별 전처리와 모델만 다시 학습했습니다. 신경망은 양쪽 모두 seed 0·28회로 고정했으며 '
        '**주 성능표의 3시드 앙상블이 아닙니다.** 추가 탐색·조기 종료·시험 집합 평가는 하지 않았습니다.\n\n'
        + _table(['모델', '원래 학습 Brier ↓', '90일 추적 학습 Brier ↓', '후자 − 전자'], rows)
        + f"\n\n각 조건의 최저 검증 점추정은 {labels[full_best['model']]} / {labels[mature_best['model']]}입니다. "
        f"학습 건수가 {1-mature['n']/full['n']:.1%} 줄었고 계절 구성·범주 사전도 바뀌었습니다. "
        '**오차 차이를 검열 보정만의 효과로 분리할 수 없습니다.** 이미 설정 선택에 사용한 검증 자료를 재사용한 탐색적 진단이며, '
        '새로운 검증이나 독립적인 모델 우승 판정이 아닙니다. 90일을 채웠더라도 신경망의 최대 180일 목표에는 검열이 남을 수 있습니다.\n\n'
        f"[추가 실험 소스]({REPO}research/notebook_censoring_sensitivity.py) · "
        f"[집계·비교 검증 소스]({REPO}research/notebook_review_audit.py)"
    )


def render_review(report):
    st.markdown(review_summary(report))
    for title, content in review_blocks(report):
        with st.expander(title, expanded=False):
            st.markdown(content)


def review_markdown(report):
    return review_summary(report) + '\n\n' + '\n\n'.join(
        '### ' + title + '\n\n' + content for title, content in review_blocks(report))
