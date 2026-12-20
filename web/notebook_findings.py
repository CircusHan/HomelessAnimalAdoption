"""Project rationale and evidence-based conclusions shared with Jupyter."""
import streamlit as st


def project_context_markdown(report):
    flags = {r['flag']: r['count'] for r in report['quality']}
    return (
        '### 프로젝트의 핵심: 현실 데이터에서 설계와 검증까지\n\n'
        '**연구 질문:** 오류와 관측 시점의 불확실성이 섞인 공공 기록에서, 90일 이내 입양 기록을 예측하는 실험을 얼마나 타당하고 재현 가능하게 설계할 수 있을까요?\n\n'
        '교재처럼 정답과 입력이 잘 정리된 자료를 전제할 수 없습니다. '
        f"미래 출생 연도 {flags['age_invalid_future']:,}건, 복수 숫자 체중 {flags['weight_ambiguous']:,}건, 일괄 수정 의심 {flags['bulk_update']:,}건을 발견했습니다. "
        '**노이즈를 찾아내고 처리 근거와 부작용을 검증하는 일 자체가 이 프로젝트의 기술적 과제입니다.**\n\n'
        '| 설계 질문 | 이 노트북이 제시하는 근거 |\n|---|---|\n'
        '| 왜 이 모델인가? | 공통 확률 → 선형 모델 → 비선형 트리 → 경쟁위험 신경망으로 비교하며 추가 복잡성이 도움이 되는지 확인합니다. |\n'
        '| 설계·구현은 정확한가? | 학습 전용 수치·범주 변환, 검증 기반 설정 선택, 해석해·경계 테스트, 저장 모델 전행 대조로 계산을 확인합니다. 전체 스냅샷 기반 품질 제외와 사건·입력 시점의 한계는 별도로 남습니다. |\n'
        '| 누구에게 어떤 도움이 되는가? | 보호기관 기록의 품질과 입양 기록 패턴을 점검하는 연구 도구입니다. 현장 의사결정의 유효성은 별도로 검증해야 합니다. |\n\n'
        '**단순한 모델도 정당한 선택입니다.** 복잡함 자체보다 가정·데이터 조건·검증 결과에 맞는 선택인지 보여줍니다. '
        '**현재 판정은 후향적 기록 예측 실험입니다.** 11장에서 평가 대상 누락, 실제 검열 비율, 모델 간 차이의 불확실성과 미해결 한계를 확인할 수 있습니다.'
    )


def render_project_context(report):
    st.markdown(project_context_markdown(report))


def render_conclusions(report):
    st.markdown(conclusion_markdown(report))


def conclusion_markdown(report):
    meta, models = report['meta'], report['models']
    quality = {r['flag']: r['count'] for r in report['quality']}
    stats = {(r['cohort'], r['feature']): r for r in report['descriptive']}
    raw, clean = stats['raw', 'weight_kg'], stats['clean_all', 'weight_kg']
    metrics = {(r['split'], r['model']): r for r in models['performance']}
    sn, sb = metrics['test_seen', 'nn_tabular_raw'], metrics['test_seen', 'hist_boost']
    hb, hn = metrics['test_heldout', 'hist_boost'], metrics['test_heldout', 'nn_tabular_raw']
    lr, aj = metrics['test_heldout', 'logistic'], metrics['test_heldout', 'AJ']
    gain = (aj['brier'] - hb['brier']) / aj['brier']
    top = sorted((r for r in models['importance'] if r['split'] == 'test_heldout' and r['model'] == 'nn_tabular_raw'), key=lambda r: r['delta_mean'], reverse=True)[:3]
    names = ' · '.join(r['label'] for r in top)
    region = max(report['region_exclusions'], key=lambda r: r['excluded_fraction'])
    checked = sum(r['checked_rows'] for r in models['verification'] if r['model'] == 'AJ')
    difference = max(r['max_prediction_difference'] for r in models['verification'])
    findings = (
        '### 핵심 발견\n\n'
        f"1. **빈칸이 없다고 깨끗한 데이터는 아닙니다.** 미래 출생 연도 {quality['age_invalid_future']:,}건과 복수 숫자 체중 {quality['weight_ambiguous']:,}건을 확인했습니다. 체중을 수치로 읽은 직후 평균은 {raw['mean']:,.2f}kg, 중앙값은 {raw['median']:.2f}kg였습니다. 범위 검사 후 평균은 {clean['mean']:.2f}kg입니다. 비정상 입력값 몇 개가 평균을 크게 왜곡할 수 있습니다.\n"
        f"2. **정제에는 이득과 비용이 함께 있습니다.** 전체 {meta['source_rows']:,}행을 보존하고 {meta['excluded_rows']:,}행({meta['excluded_rows']/meta['source_rows']:.1%})을 시간 분석에서 제외했습니다. 원자료 지역명 ‘{region['sido']}’의 제외율은 {region['excluded_fraction']:.1%}여서 정제 후 모집단의 대표성이 달라집니다.\n"
        f"3. **복잡한 모델이 항상 앞서지는 않습니다.** 기존 기관 Brier는 신경망 {sn['brier']:.4f}, 부스팅 {sb['brier']:.4f}로 가까웠고, 학습 제외 기관에서는 부스팅 {hb['brier']:.4f}, 신경망 {hn['brier']:.4f}였습니다. 단순한 로지스틱도 {lr['brier']:.4f}로 AJ 기준선 {aj['brier']:.4f}보다 낮았습니다. 부스팅의 AJ 대비 Brier 감소율은 {gain:.1%}이며, 정확도 상승률이 아닙니다. 점추정만으로 모델 간 통계적 우위를 선언하지 않습니다.\n"
        f"4. **연관과 예측 기여는 구분해야 합니다.** 학습 제외 기관의 신경망 순열 중요도 상위는 {names}입니다. 이 모델이 기록 예측에 의존한 정보라는 뜻이며 해당 특성을 바꾸면 입양이 늘어난다는 뜻은 아닙니다.\n\n"
        '### 설계·구현에서 확인한 것\n\n'
        '- 중앙값·표준화·범주 사전은 후보 학습 시 학습 집합에서만, 최종 재학습 시 학습+검증에서만 적합했습니다. 일괄 수정 제외는 전체 스냅샷을 이용한 후향적 품질 선택이며 이 원칙과 구분합니다.\n'
        '- 이 실행 안의 설정은 검증 집합에서 선택했고 시험에서는 고정 모델을 평가했습니다. 다만 과거 다른 실험에서 이미 살펴본 기간이므로 손대지 않은 전향 시험은 아닙니다.\n'
        '- 상수 발생률의 해석해, 확률 보존, 동률·경계·검열 사례로 수학적 구현을 점검했습니다. 재로딩 일치만으로 계산식이 옳다고 판단하지 않았습니다.\n'
        f'- 저장 모델을 불러와 두 시험 집합 {checked:,}행의 예측을 4개 모델 모두 대조했습니다. 최대 예측 차이는 {difference:g}입니다. 학습 이력·설정·원자료 해시·실제 코드를 남겼습니다.\n\n'
        '**검증의 범위는 기록된 실험의 계산·재현 일관성입니다.** 두 시험 집합은 90일 가중치가 전부 1이므로 현재 성능표로 검열 보정의 이득을 주장할 수 없습니다. 원자료 사건 시점의 정확성이나 현장 성능을 보장하지 않습니다.\n\n'
    )
    return findings + LIMITATIONS_AND_NEXT_STEPS


LIMITATIONS_AND_NEXT_STEPS = '''### 데이터의 한계 → 다음 개선 방향

| 남은 한계 | 왜 결과에 영향을 주나요? | 우선할 개선 |
|---|---|---|
| 수정일을 실제 사건일 대신 사용 | 나중에 편집한 날짜가 입양 시점처럼 취급될 수 있습니다. | 실제 입양·종료일을 확보하고 날짜별 변경 이력을 대조합니다. |
| 입소 당시 피처 버전 미확인 | 예측 시점에 알 수 없던 정보가 입력에 섞일 수 있습니다. | 최초 공고 스냅샷으로 입력을 고정하고 결과 단어·사후 변경을 점검합니다. |
| 전체 스냅샷 기반 제외와 평가 대상 누락 | 품질 판단에 사후 정보가 들어가고, 일부 신규 기관은 주 성능표에서 빠집니다. | 품질 규칙을 사전에 고정하고 모든 기관 유형을 별도 평가합니다. |
| 정제 제외의 지역 편중 | 전체 전국 자료와 평가 모집단이 달라집니다. | 지역별 포함률·성능을 보고 제외 규칙을 달리한 민감도 분석을 합니다. |
| 이미 살펴본 과거 시험 기간 | 새 기간에서의 성능과 동일하다고 볼 수 없습니다. | 다음 시점의 자료를 손대지 않은 시험 집합으로 확보해 기관별·시기별 재검증을 합니다. |
| 연관된 피처와 셔플의 비현실적 조합 | 중요도 순위가 중복 정보와 평가 방식의 영향을 받습니다. | 관련 피처를 묶은 순열과 피처 제거 재학습을 검증 집합에서 비교합니다. |
| 사진·설명문의 누락 및 관측 시점 | 자료가 있는 동물만 다른 모집단일 수 있습니다. | 최초 시점과 확보율을 확인한 뒤 동일 분할·평가 조건의 추가 실험으로 분리합니다. |

**우선순위:** 모델을 더 복잡하게 만들기 전에 사건 날짜·입력 시점·평가 모집단을 개선합니다. 그다음 단순 모델을 기준으로 추가 구조의 이득과 계산 비용을 검증합니다.

### 합성 데이터의 사용 여부와 검증 계획

**이 노트북의 4개 모델 성능표에는 합성 학습 데이터를 사용하지 않았습니다.** 정제 예시 표의 합성 문구와 알려진 발생률을 복원하는 별도 합성 단위 테스트는 설명·구현 검증용이며 실제 모델의 학습 표본 수에 포함하지 않습니다. 합성 증강은 선택 가능한 후속 실험입니다. 사용한다면 다음 세 근거를 함께 제출해야 합니다.

| 설명해야 할 질문 | 필요한 증거 |
|---|---|
| 1. 어떻게 만들었는가? | 실제 학습 자료, 생성 알고리즘·조건·시드·제약 규칙·생성 건수를 기록합니다. 생성기에도 검증·시험 자료를 학습시키지 않습니다. |
| 2. 왜 실제 분포와 유사한가? | 범주 비율·결측률·수치 분위수뿐 아니라 축종–품종–체중의 결합 분포와 희소 집단을 비교합니다. 실제 자료만 학습한 기준과 합성을 추가한 모델을 동일한 실제 평가 자료에서 비교합니다. |
| 3. 수량은 충분한가? | 합성 건수를 단계적으로 늘린 학습 곡선, 여러 시드의 변동, 희소 범주별 성능을 확인합니다. 검증 성능이 안정되는지 보며 생성 건수를 독립된 실제 관측 수로 해석하지 않습니다. |

현재 결과로 합성 데이터의 분포 유사성이나 충분한 수량이 검증됐다고 주장하지 않습니다. 추가 설계는 검증 자료에서 선택하고 새 실제 시험 집합에서 한 번 평가하는 절차가 필요합니다.

### 프로젝트의 결론

**이 프로젝트의 기여는 큰 모델 자체가 아니라, 노이즈가 있는 현실 기록에서 정제의 근거·모델의 역할·평가 조건·구현 검증을 연결한 재현 가능한 분석 과정입니다.** 현재 결과는 입양 기록의 패턴을 연구하는 근거이며, 실제 입양 의사결정에 사용하기 전에는 위 한계를 해결해야 합니다.
'''
