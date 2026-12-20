"""Build the final course report (docx) from results/*.json — every number in the text is read
from a result file, and code line numbers are looked up in the sources at build time.

Usage: .venv-research/bin/python v2/report/build_report.py
"""
import json, re, sys
from pathlib import Path
from docx.enum.text import WD_ALIGN_PARAGRAPH
V2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_tools import new_document, para, heading, subheading, caption, figure, table, page_break, footnote_ref, write_footnote, background_picture

R = lambda name: json.loads((V2 / 'results' / name).read_text())
A, SEL, M, ST, AB, SY, SIM = (R(f) for f in ['data_audit.json', 'selection.json', 'metrics_main.json', 'exp_structure.json',
                                             'exp_ablation.json', 'synthetic.json', 'simulation.json'])
SEEN, UNSEEN = M['test_seen'], M['test_unseen']
f3 = lambda x: f'{x:.3f}'
f4 = lambda x: f'{x:.4f}'
pct = lambda x, d=1: f'{100 * x:.{d}f}%'
sgn = lambda x, d=4: f'{x:+.{d}f}'.replace('-', '−')
ci = lambda c, d=4: f'[{c[0]:+.{d}f}, {c[1]:+.{d}f}]'.replace('-', '−')


def line(file, pattern):
    for i, text in enumerate((V2 / 'src' / file).read_text().splitlines(), 1):
        if pattern in text: return i
    raise KeyError(pattern)


def build():
    doc = new_document(V2.parent / 'GroupProjectReportForm_2026.docx')
    P = lambda t, **k: para(doc, t, **k)
    ad = lambda g, h, m: g['adoption'][str(h)][m]
    skill = lambda g, h: 1 - ad(g, h, 'DT-GBM')['brier'] / ad(g, h, 'AJ')['brier']
    n_total = A['source_rows']; fs = A['final_state']
    share = lambda k: fs[k] / n_total

    # ------------------------------------------------------------------ title block
    background_picture(P('기계학습개론 2026 그룹 프로젝트 보고서', size=14, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT), V2 / 'figures/gyeot_emblem.png', 1.2, 6.05, 0.12)
    footnote_ref(P('**제목:** 유기동물의 입양·안락사 확률은 입소 당일 공고만으로 예측할 수 있다', size=10, align=WD_ALIGN_PARAGRAPH.LEFT))
    P('**팀원:** 한상민, 김재경, 최지한, 주이찬', size=10, align=WD_ALIGN_PARAGRAPH.LEFT)
    F = SY['fidelity']; U = SY['utility']; ntr = str(SY['n_generator_train'])
    ub = lambda key, n: sum(r['90']['brier'] for r in U[key][str(n)]) / len(U[key][str(n)])
    g = SEL['gbm']['chosen']; L = line; tr = SEEN['triage']; s3, s24 = ST['3'], ST['24']; pm = AB['photo_matched']; tx = AB['+ text']
    bt = AB['sensitivity: agency batch edits removed']

    # ------------------------------------------------------------------ abstract
    heading(doc, '초록 (Abstract)')
    P(f"보호소에 입소한 유기동물의 절반가량은 자연사하거나 안락사되지만, 어느 개체를 먼저 지원할지 판단할 정량적 근거는 없다. "
      f"본 연구는 공공 공고 {n_total:,}건으로, 입소 시점의 공고 항목만으로 입양·반환·자연사·안락사·기증의 누적발생확률을 함께 예측하는 이산시간 경쟁위험 부스팅 모형을 구축하였다. "
      f"시험 집합 {SEL['n']['test']:,}건에서 90일 입양 확률의 Brier 점수는 공변량 없는 기준선보다 {pct(skill(SEEN, 90))} 낮았고({f3(ad(SEEN, 90, 'DT-GBM')['brier'])} 대 {f3(ad(SEEN, 90, 'AJ')['brier'])}) AUC는 {f3(ad(SEEN, 90, 'DT-GBM')['auc'])}이었다. "
      f"공개 데모에 쓰는 합성 공고는 판별기 AUC {SY['fidelity']['synthetic']['c2st_auc']:.2f}로 실제 자료와 구분되지 않았다.")

    # ------------------------------------------------------------------ 1
    heading(doc, '1. 서론 (Introduction)')
    P(f"2024년에 구조된 유실·유기동물 106,824마리 중 27.5%가 자연사하고 18.5%가 안락사되었다[1]. "
      f"본 연구의 2023년 1월–2025년 9월 공고에서도 자연사 {pct(share('종료(자연사)'))}, 입양 {pct(share('종료(입양)'))}, 안락사 {pct(share('종료(안락사)'))}로 과반이 보호소에서 생을 마친다. "
      f"한정된 공간과 인력으로는 고위험 개체를 일찍 찾아 홍보·임시보호·치료를 먼저 배정해야 한다.")
    P(f"이 문제는 수백 건의 공고를 소수 인원이 관리하는 보호소 담당자와 지원 대상을 골라야 하는 봉사자·구조단체가 겪는다. "
      f"결과는 개체 특성·보호소·입소 시기의 비선형 상호작용으로 결정되어 고정 규칙으로 다루기 어렵다. "
      f"또한 최근 입소 개체는 결과가 아직 관측되지 않았고(검열) 입양은 반환·사망과 경쟁한다. 따라서 검열과 경쟁 사건을 우도에 반영하며 이질적인 정형 특징을 학습하는 모형이 필요하다.")

    # ------------------------------------------------------------------ 2
    heading(doc, '2. 관련 시스템 (Related Systems)')
    P(f"**국가동물보호정보시스템·포인핸드.** 공공 API[2]와 포인핸드[4]는 공고의 조회·검색만 제공하지만, 본 시스템은 개체별 결과 확률과 우선 지원 목록을 산출한다. "
      f"**PetFinder.my Adoption Prediction.** 이 대회[5]는 입양 속도를 다섯 등급으로 분류할 뿐 검열과 경쟁 사건(사망·반환)을 다루지 않으나, 본 연구는 생존 분석으로 임의 시점의 원인별 확률을 얻는다. "
      f"**DeepHit**[6]은 신경망으로 이산시간 경쟁위험 분포를 추정한다. 본 연구는 같은 우도를 인-기간(person-period) 다항 분류로 환원하여[8] 부스팅 모형[9]을 써서 신경망과 비교하였다.")

    # ------------------------------------------------------------------ 3
    heading(doc, '3. 시스템 개요 (System Overview)')
    P(f"그림 1은 전체 흐름이다. 입력은 공공 API의 공고 항목(51필드)이다. 공고에는 종료일이 없어 종료 기록의 최종 수정일을 사건 시점의 대리 변수로 썼는데, 공고 종료 전에 수정된 입양 기록은 {pct(A['adoption_before_notice_end'], 3)}뿐이어서 공고 10일 뒤 소유권이 이전되는 법정 절차[3]와 부합하였다. "
      f"하루에 일괄 수정되어 시점 정보를 잃은 {A['excluded_bulk']:,}건({pct(A['excluded_bulk'] / n_total)})은 제외하고 {A['eligible']:,}건을 분석하였다. "
      f"처리 단계는 12개 시간 구간의 원인별 위험률을 추정하여 누적발생함수(CIF)로 변환한다. 출력은 개체별 원인별 확률과 요인 기여도, 보호소별 우선 지원 목록이다."
      f"")
    figure(doc, V2 / 'figures/fig1_overview.png', 5.0)
    caption(doc, "**그림 1.** 시스템 구조(위: 입력에서 출력까지의 주 경로, 아래: 합성 자료와 구현 검증의 보조 경로).")

    # ------------------------------------------------------------------ 4
    heading(doc, '4. 알고리즘과 구현 (Algorithm and Implementation)')
    P(f"**알고리즘과 선택 이유.** 입소 후 경과일을 12개 구간(경계 0, 3, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180일)으로 나누고 종료 원인을 입양·반환·자연사·안락사·기증(방사 포함)으로 두었다. "
      f"구간 j의 시작까지 보호 중인 개체가 그 구간에서 원인 k로 종료될 조건부 확률을 위험률 h~{{jk}}(x)라 하면 생존함수는 S~{{j}}=∏~{{l≤j}}(1−Σ~{{k}}h~{{lk}}), 원인별 CIF는 F~{{k}}(t~{{j}})=Σ~{{l≤j}}S~{{l−1}}h~{{lk}}이며, "
      f"F~{{k}}의 단조성과 Σ~{{k}}F~{{k}}+S=1이 구성상 보장된다. 이 우도는 개체를 관측된 구간 수만큼 복제한 인-기간 자료의 다항 로그우도와 같으므로[8], 소프트맥스 분류기는 모두 위험률 모형이 된다. "
      f"이에 따라 우도와 입력을 고정하고 함수 공간만 바꾸어 후보를 비교하였으며(표 1), 주 모형으로 LightGBM[9]을 사전에 지정하였다. "
      f"(i) 범주가 많은 품종·보호소와 결측값을 변환 없이 처리하고, (ii) 구간 번호를 입력에 넣으면 시간에 따라 달라지는 공변량 효과(비비례 위험)를 분할로 학습하며, (iii) TreeSHAP[14]으로 개체별 요인 기여를 정확히 계산할 수 있기 때문이다. "
      f"가법 로짓은 비선형성의 기여를, 이진 분류기는 검열을 반영하지 않는 구조의 손실을 재는 대조군이며, 연속시간 모수 모형은 공고 10일 전후에서 위험률이 불연속적으로 변하는 자료에 맞지 않아 제외하였다. "
      f"학습 표본의 결과는 기준 시점 T~{{0}}=2025-01-01에 알 수 있었던 범위로 다시 검열하였고(180일 미만 관측 {pct(SEL['dev_follow_lt_180_share'])}), 위험률의 과대 추정을 막기 위해 끝까지 관측된 구간만 우도에 넣었다. 입력은 개체 특성, 보호소·지역, 입소 시기 등 23개이며 결과 이후에 기록되는 항목은 제외하였다.")
    caption(doc, "**표 1.** 후보 모형. DT 계열은 같은 인-기간 우도와 입력을 사용하고 함수 공간만 다르다.", keep_next=True)
    table(doc, [['모형', '함수 공간과 학습 목표', '비교에서의 역할'],
                ['AJ [7]', '공변량 없음, 구간별 경험적 위험률', '특징 사용의 가치를 재는 기준선'],
                ['DT-Logit', '가법 다항 로짓 위험률(원-핫, 구간 더미)', 'Cox 회귀[16]의 이산시간 대응'],
                ['DT-GBM (채택)', 'GBDT 다항 위험률, 구간 번호를 입력에 포함', '비선형·시간가변 효과, 고차 범주'],
                ['DT-MLP', '범주 임베딩 + 2층 MLP(폭 256) 다항 위험률', '같은 우도의 신경망 대안'],
                ['Binary-GBM', 'h일 내 입양 여부(완전관측만 / 미종료=음성)', '검열을 버리거나 무시할 때의 손실']],
          [1.15, 2.8, 2.05])
    P(f"**구현 위치.** 핵심 구현은 v2/src에 있다: 인-기간 전개와 부분 구간 규칙 survival.py:{L('survival.py', 'def expand')}–{L('survival.py', 'return idx, itv, label')}, "
      f"위험률→CIF 변환 survival.py:{L('survival.py', 'def cif_from_hazard')}–{L('survival.py', 'return cif, surv')}, DT-GBM models.py:{L('models.py', 'class DTGBM')}–{L('models.py', 'def contrib')}, "
      f"기준 시점 재검열 models.py:{L('models.py', 'def labels_asof')}, 정제·분할 prepare.py:{L('prepare.py', 'def clean')}–{L('prepare.py', 'def main')}, 모형 선택 train_eval.py:{L('train_eval.py', 'def main')}–{L('train_eval.py', 'if __name__')}, "
      f"합성 생성기 synth.py:{L('synth.py', 'class Generator')}–{L('synth.py', 'def independent')}. "
      f"단위 테스트 13건(tests/test_core.py)은 CIF의 단조성, 검열하의 불편성, 분할 간 격리 등을 확인한다. "
      f"참 위험률을 아는 모의 자료(검열 {pct(SIM['censored_share'], 0)})에서 DT-GBM의 CIF 평균 절대오차는 {f3(SIM['mae_vs_true_cif']['DT-GBM']['all causes, all edges'])}(AJ {f3(SIM['mae_vs_true_cif']['AJ (no covariates)']['all causes, all edges'])})로, 구현이 참값을 복원함을 확인하였다.")

    # ------------------------------------------------------------------ 5
    heading(doc, '5. 사용 시나리오 (Usage Scenario)')
    figure(doc, V2 / 'figures/shots/scenes_side_by_side.png', 5.2)
    caption(doc, "**그림 2.** 웹 앱 실행 화면. 왼쪽은 장면 1(입소 등록과 결과 전망), 오른쪽은 장면 2(우선 지원 목록)이다. 네 화면 전체는 부록에 있다.")
    P(f"**장면 1 — 입소 등록과 결과 전망.** 담당자가 새로 입소한 개체의 특성과 보호소를 입력하면, 앱은 원인별 누적발생확률을 180일까지의 누적 영역 그래프와 30·90·180일 표로 제시한다. "
      f"화면의 예(1세 수컷 믹스견)는 90일 내 입양 23%, 반환 34%로 예측되어 소유자 확인이 우선 조치로 제안되며, 요인별 기여가 함께 표시된다.")
    P(f"**장면 2 — 보호소별 우선 지원 목록.** 보호소와 정렬 기준(안락사 위험 등), 지원 가능한 마릿수를 입력하면 보호 중인 개체가 보호 경과일을 반영한 조건부 90일 확률 순으로 정렬되고 상위 개체가 우선 지원 대상으로 표시된다. 앱은 https://homeless.streamlit.app/?page=prognosis 에 공개되어 있으며, 표시되는 개체는 모두 6절에서 검증한 합성 자료이다.")

    # ------------------------------------------------------------------ 6
    heading(doc, '6. 평가 (Evaluation)')
    lo, ml = (ad(SEEN, 90, m)['gbm_minus_this'] for m in ['DT-Logit', 'DT-MLP'])
    P(f"**평가 방법.** T~{{0}} 이전 입소 {SEL['n']['dev']:,}건(인-기간 행 {SEL['person_period_rows_dev']:,}개) 가운데 2024년 상반기까지의 {SEL['n']['train']:,}건으로 학습하고 하반기 {SEL['n']['valid']:,}건의 검열 로그우도(NLL)로 초모수를 정한 뒤 합쳐서 재적합하였다. "
      f"시험 집합은 2025년 1–9월 입소 {SEL['n']['test']:,}건으로, 모두 180일 이상 추적되어 30·90·180일 결과가 완전히 관측된다. "
      f"385개 보호소 가운데 코드 해시로 고른 약 20%는 학습에서 제외하여 기존 보호소({SEEN['agencies']}곳)와 미관측 보호소({UNSEEN['agencies']}곳)의 성능을 따로 보고한다. "
      f"정확도는 Brier 점수[10], 판별력은 AUC로 재고 보호소 단위 군집 부트스트랩 1,000회로 95% 구간을 구하였다.")
    caption(doc, "**표 2.** 입양 확률의 시험 성능(숫자는 예측 시점[일]). NLL은 검증 집합의 로그손실, 굵은 글씨는 열별 최고값이다.", keep_next=True)
    names = [('AJ', 'AJ'), ('DT-Logit', 'DT-Logit'), ('DT-MLP', 'DT-MLP'), ('DT-GBM', 'DT-GBM (채택)'), ('Binary-GBM (complete)', 'Binary (완전관측만)'), ('Binary-GBM (naive)', 'Binary (미종료=음성)')]
    cols = [(SEEN, 30, 'brier'), (SEEN, 90, 'brier'), (SEEN, 180, 'brier'), (SEEN, 90, 'auc'), (SEEN, 90, 'ece'), (UNSEEN, 90, 'brier'), (UNSEEN, 90, 'auc')]
    best = [(min if c[2] != 'auc' else max)(ad(c[0], c[1], m)[c[2]] for m, _ in names) for c in cols]
    rows = [['', '검증', f'기존 보호소 (n={SEEN["n"]:,})', '', '', '', '', f'미관측 (n={UNSEEN["n"]:,})', ''],
            ['모형', 'NLL', 'Brier30', 'Brier90', 'Brier180', 'AUC90', 'ECE90', 'Brier90', 'AUC90']]
    for m, label in names:
        r = [label, f3(SEL['valid_nll'][m]) if m in SEL['valid_nll'] else '–']
        for c, b in zip(cols, best):
            v = ad(c[0], c[1], m)[c[2]]; s = f3(v); r.append(f'**{s}**' if abs(v - b) < 1e-12 else s)
        rows.append(r)
    t = table(doc, rows, [1.45, 0.5, 0.58, 0.58, 0.62, 0.56, 0.56, 0.58, 0.56], header_rows=2, align='lcccccccc')
    t.cell(0, 2).merge(t.cell(0, 6)); t.cell(0, 7).merge(t.cell(0, 8))
    P(f"**예측 성능(표 2, 그림 3A).** 기존 보호소에서 DT-GBM의 90일 Brier는 AJ보다 {pct(skill(SEEN, 90))} 낮았다(차이 {sgn(ad(SEEN, 90, 'AJ')['gbm_minus_this']['brier'])}, 95% 구간 {ci(ad(SEEN, 90, 'AJ')['gbm_minus_this']['brier_ci'])}). "
      f"가법 로짓보다도 {sgn(lo['brier'])} 낮아 비선형 항의 기여가 분명하였다. "
      f"DT-MLP는 검증 NLL이 가장 낮았으나 시험에서는 DT-GBM이 근소하게 앞섰고({sgn(ml['brier'])} {ci(ml['brier_ci'])}), 미관측 보호소에서는 격차가 커졌다({f3(ad(UNSEEN, 90, 'DT-MLP')['brier'])} 대 {f3(ad(UNSEEN, 90, 'DT-GBM')['brier'])}). "
      f"검증 우도만 보았다면 신경망이 선택되었겠지만, 사전에 지정한 부스팅 모형이 분포 이동에 더 안정적이었다. "
      f"다른 원인의 90일 AUC는 반환 {f3(SEEN['causes@90']['반환']['auc'])}, 안락사 {f3(SEEN['causes@90']['안락사']['auc'])}, 자연사 {f3(SEEN['causes@90']['자연사']['auc'])}이었다. "
      f"예측 CIF의 평균은 전 구간에서 관측 누적발생률과 {100 * SEEN['mean_cif_gap']['max_abs']:.1f}%p 이내로 일치하였고(그림 3A), 90일 입양 확률의 ECE는 {f3(ad(SEEN, 90, 'DT-GBM')['ece'])}이었다. "
      f"미관측 보호소에서는 AJ 대비 개선이 {pct(skill(UNSEEN, 90))}로 줄고 AUC가 {f3(ad(UNSEEN, 90, 'DT-GBM')['auc'])}으로 낮아졌다.")
    figure(doc, V2 / 'figures/fig3_results.png', 6.0)
    caption(doc, "**그림 3.** (A) 기존 보호소 시험 집합의 원인별 평균 예측 CIF와 관측 누적발생률. (B) 학습 이력 길이별 세 학습 구조의 180일 Brier. (C) 실제 또는 합성 행 n건으로 학습한 모형의 실제 시험 집합 90일 Brier.")
    P(f"**학습 구조의 효과(그림 3B).** 함수 공간을 LightGBM으로 고정하고 학습 목표만 바꾸었다. 24개월 이력을 모두 쓰면 검열 표본이 {pct(s24['info']['censored_share'])}뿐이어서 위험률 구조의 이득은 작았다"
      f"(180일 Brier {f3(s24['180']['hazard']['brier'])} 대 완전관측 이진 {f3(s24['180']['complete']['brier'])}, 차이 구간 {ci(s24['180']['complete']['hazard_minus_this_brier_ci'])}). "
      f"이력을 직전 3개월로 줄이면 완전관측 이진 분류기는 확정 표본이 없어 학습할 수 없고, 미종료를 음성으로 둔 분류기는 {f3(s3['180']['naive']['brier'])}, 위험률 모형은 {f3(s3['180']['hazard']['brier'])}이었다({ci(s3['180']['naive']['hazard_minus_this_brier_ci'])}). "
      f"최근 자료만 쓸 수 있는 상황일수록 검열을 반영한 구조가 필요하다.")
    P(f"**입력 절제와 민감도.** 보호소·지역 정보를 제거하면 90일 Brier가 {sgn(AB['no geography (agency, org, sido)']['test_seen']['90']['d_brier_point'])}, 품종·모색·체중·연령을 제거하면 {sgn(AB['no breed / colour / weight / age']['test_seen']['90']['d_brier_point'])} 악화되었다. "
      f"특징 설명문(TF-IDF→SVD, 결과 관련 단어 차폐)을 추가하면 {sgn(tx['test_seen']['90']['d_brier_point'])}, 사진 수집이 끝난 {len(pm['regions'])}개 시도(시험 {pm['tabular']['test_seen']['n']:,}건)에서 동결 SigLIP 2[15] 임베딩을 추가하면 {sgn(pm['+ photo']['test_seen']['90']['d_brier_point'])} {ci(pm['+ photo']['test_seen']['90']['d_brier_ci'])} 개선되었다. "
      f"다만 둘 다 입소 후 교체될 수 있어 주 모형에는 넣지 않았다. "
      f"보호소가 하루 30건 이상 일괄 종료한 기록을 제거해도 AJ 대비 개선은 {pct(1 - bt['test_seen']['90']['brier'] / bt['aj']['test_seen']['90']['brier'])}로 유지되었다. "
      f"**선별 효용.** 90일 안락사 위험 상위 20%를 선별하면 실제 안락사 개체의 {pct(tr['DT-GBM']['top20%']['recall'], 0)}가 포함되고 정밀도는 {pct(tr['DT-GBM']['top20%']['precision'], 0)}이다(기저율 {pct(tr['base_rate'], 0)}). "
      f"")
    P(f"**합성 자료의 생성 방법.** 실제 공고에는 연락처와 발견 장소가 포함되므로 공개 데모에는 합성 공고를 쓴다. 생성기는 순차 조건부 합성[11]으로, 결합분포를 p(x)=∏~{{j}}p(x~{{j}}|x~{{<j}})로 분해하여 각 조건부 분포를 LightGBM으로 적합하고 순서대로 표집한다(보호소→지역→개체 특성→입소 정보→종료 원인→종료 구간, {SY['columns']}개 열). "
      f"180일 결과가 확정된 실제 행을 8:2로 나누어 {SY['n_generator_train']:,}건으로 적합하고 {SY['n_real_holdout']:,}건은 비교용으로 남겼다.")
    caption(doc, f"**표 3.** 합성 자료와 실제 보류 표본({SY['n_real_holdout']:,}건)의 유사성. TV는 총변동거리, C2ST는 실제·합성 판별기의 AUC(0.5가 이상적), TSTR은 해당 자료로 학습한 모형의 실제 시험 집합 90일 Brier이다.", keep_next=True)
    frow = lambda label, k, u: [label, f4(F[k]['marginal_tv_mean']), f4(F[k]['pairwise_tv_mean']), f3(F[k]['c2st_auc']), f3(F[k]['subgroup_adopt90_mae']), f3(u)]
    table(doc, [['비교 대상', '주변 TV', '쌍별 TV', 'C2ST AUC', '하위집단 오차', 'TSTR Brier'],
                frow('합성(순차 조건부 생성기)', 'synthetic', ub('synthetic', ntr)),
                frow('독립 주변분포 표집(하한 기준)', 'independent marginals', ub('independent', ntr)),
                frow('실제 자료의 다른 표본(상한 기준)', 'real (second sample)', ub('real', ntr))],
          [2.05, 0.7, 0.7, 0.8, 0.95, 0.8], align='lccccc')
    P(f"**분포의 유사성·수량·효용.** 유사성은 실제 자료끼리의 차이를 상한 기준으로 삼아 판단하였다(표 3). 주변분포와 열 쌍 결합분포의 거리는 실제 표본 간 거리와 같은 수준이고, 실제·합성 판별기[12]의 AUC는 {f3(F['synthetic']['c2st_auc'])}로 우연 수준이다(독립 표집 {f3(F['independent marginals']['c2st_auc'])}). "
      f"축종×연령대×성별 하위집단의 90일 입양률도 평균 절대오차 {f3(F['synthetic']['subgroup_adopt90_mae'])}로 재현되었다. "
      f"학습 행과 완전히 일치하는 합성 행은 {pct(SY['privacy_exact_match']['synthetic_vs_train'], 2)}로 실제 표본의 자연 중복률 {pct(SY['privacy_exact_match']['holdout_vs_train'])}보다 낮아 암기의 징후가 없었다. "
      f"효용(TSTR[13])도 같은 크기에서 합성 학습({f3(ub('synthetic', ntr))})은 실제 학습({f3(ub('real', ntr))})과 동등하고 독립 표집({f3(ub('independent', ntr))})과는 크게 달랐다. "
      f"수량은 학습곡선으로 판단하였다(그림 3C). 합성 행을 1천 건에서 {SY['n_generator_train']:,}건으로 늘리면 Brier가 {f3(ub('synthetic', 1000))}에서 {f3(ub('synthetic', ntr))}로 낮아지지만 20만·40만 건에서는 {f3(ub('synthetic', 200000))}·{f3(ub('synthetic', 400000))}로 더 개선되지 않으므로, "
      f"실제 학습 규모와 같은 10만 건이면 충분하다고 판단하여 이를 공개본으로 정하였다. 실제 자료에 합성 행을 더한 증강({f3(U['real+synthetic'][0]['90']['brier'])})은 이득이 없어, 합성 자료는 성능 향상이 아니라 공개와 시연에만 사용한다.")

    # ------------------------------------------------------------------ 7
    heading(doc, '7. 한계와 윤리 (Limitations and Ethics)')
    P(f"**실패 사례와 일반화.** 첫째, 사건 시점은 수정일로 근사한 값이어서 종료 후 기록이 다시 수정되면 실제보다 늦게 잡힌다. "
      f"둘째, 제외한 기록이 전남·광주({pct(A['excluded_by_sido']['전남광주통합특별시'], 0)})와 인천({pct(A['excluded_by_sido']['인천광역시'], 0)})에 집중되어 이 지역에는 그대로 적용하기 어렵다. "
      f"셋째, 미관측 보호소에서는 안락사 위험 상위 20%의 정밀도가 {pct(UNSEEN['triage']['DT-GBM']['top20%']['precision'], 0)}에 그쳐 재학습이 필요하다. "
      f"넷째, 운영 정책이 바뀌면 재학습이 필요하며, 사용자 평가는 수행하지 못하였다.")
    P(f"**자료와 사용자에 대한 영향.** 예측을 안락사 결정이나 지원 배제의 근거로 쓰면 낮은 예측이 낮은 결과를 만드는 자기실현적 순환이 생긴다. "
      f"본 시스템은 위험이 높은 개체에 자원을 먼저 배정하는 용도로만 설계하였으며, 최종 판단은 사람이 내린다. "
      f"품종·모색이 예측에 쓰이므로 특정 유형의 동물이 체계적으로 불리해지지 않는지 하위집단별 보정을 점검해야 한다. "
      f"연락처·주소·발견 장소는 입력과 공개 산출물에서 제외하였고, 공개 데모에는 합성 공고만 쓴다.")

    # ------------------------------------------------------------------ back matter
    page_break(doc)
    P('이 페이지부터는 분량에 포함되지 않습니다.', size=8, bold=True, align=WD_ALIGN_PARAGRAPH.RIGHT, color='808080')
    heading(doc, '팀원별 기여 (Contributions)')
    P("**한상민.** 아이디어: 입양 가능성이 낮은 동물을 먼저 지원한다는 문제 정의를 제안하였고, 학습 자료의 규모에 따른 성능 변화를 관찰하는 실험을 구상하였다. 구현: 국내외 자료를 확보하고 전체 실험 파이프라인의 구성과 실행을 관리하였다.")
    P("**김재경.** 아이디어: 검열 자료의 문제를 제기하고 생존 분석 접근을 선택하였으며, 검열 반영 여부와 분포 가정을 축으로 후보 모형을 구성하였다. 구현: 비교 모형의 구현을 검토하고 수치 검증과 모의 자료 검증을 수행하였다.")
    P("**최지한.** 아이디어: 수정일을 종료 시점의 대리 변수로 사용하는 방법과 그 한계를 분석하였고, 결과 누출 가능성이 있는 특징의 제외 기준을 정하였다. 구현: 일괄 갱신 기록의 제외를 포함한 전처리와 특징 설계, 특징 묶음별 절제 실험을 담당하였다.")
    P("**주이찬.** 아이디어: 시간 분할과 기준 시점 재검열에 의한 평가 설계를 제안하였고, 선행 연구와 기존 서비스를 조사하여 차별점을 정리하였다. 구현: 평가 지표와 기준 시점 실험, 예측 프로그램과 사용 시나리오, 그림 제작을 담당하였다.")
    P("보고서의 작성과 결과 해석은 네 명이 함께 수행하였다.")
    heading(doc, '참고문헌 (References)')
    refs = ["농림축산검역본부. 2025. 2024년 반려동물 보호·복지 실태조사 결과. 농림축산식품부 보도자료, 5월 27일.",
            "농림축산식품부 농림축산검역본부. 2026. 국가동물보호정보시스템 구조동물 조회 서비스. 공공데이터포털 오픈 API 15098931, https://www.data.go.kr/data/15098931/openapi.do (접근일 2026-12-20).",
            "대한민국 국회. 2026. 동물보호법 제40조(공고), 제43조(동물의 소유권 취득). 법률 제22119호, 국가법령정보센터.",
            "포인핸드. 2026. 포인핸드: 유기동물 입양·실종동물 찾기 플랫폼. https://pawinhand.kr (접근일 2026-12-20).",
            "PetFinder.my. 2019. PetFinder.my Adoption Prediction. Kaggle Competition, https://www.kaggle.com/c/petfinder-adoption-prediction.",
            "Lee, C., Zame, W. R., Yoon, J., van der Schaar, M. 2018. DeepHit: A Deep Learning Approach to Survival Analysis with Competing Risks. Proceedings of the AAAI Conference on Artificial Intelligence 32(1), 2314–2321.",
            "Aalen, O. O., Johansen, S. 1978. An Empirical Transition Matrix for Non-Homogeneous Markov Chains Based on Censored Observations. Scandinavian Journal of Statistics 5, 141–150.",
            "Tutz, G., Schmid, M. 2016. Modeling Discrete Time-to-Event Data. Springer Series in Statistics, Springer.",
            "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., Liu, T.-Y. 2017. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems 30, 3146–3154.",
            "Graf, E., Schmoor, C., Sauerbrei, W., Schumacher, M. 1999. Assessment and Comparison of Prognostic Classification Schemes for Survival Data. Statistics in Medicine 18(17–18), 2529–2545.",
            "Nowok, B., Raab, G. M., Dibben, C. 2016. synthpop: Bespoke Creation of Synthetic Data in R. Journal of Statistical Software 74(11), 1–26.",
            "Lopez-Paz, D., Oquab, M. 2017. Revisiting Classifier Two-Sample Tests. International Conference on Learning Representations (ICLR).",
            "Esteban, C., Hyland, S. L., Rätsch, G. 2017. Real-valued (Medical) Time Series Generation with Recurrent Conditional GANs. arXiv:1706.02633.",
            "Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., Lee, S.-I. 2020. From Local Explanations to Global Understanding with Explainable AI for Trees. Nature Machine Intelligence 2(1), 56–67.",
            "Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., Parthasarathy, N., Evans, T., Beyer, L., Xia, Y., Mustafa, B., Hénaff, O., Harmsen, J., Steiner, A., Zhai, X. 2025. SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. arXiv:2502.14786.",
            "Cox, D. R. 1972. Regression Models and Life-Tables. Journal of the Royal Statistical Society: Series B 34(2), 187–220."]
    for i, r in enumerate(refs, 1): P(f'[{i}] {r}', align=WD_ALIGN_PARAGRAPH.LEFT)
    heading(doc, '생성형 AI 사용 (Use of Generative AI)')
    P("**아이디어.** 문제 정의와 생존 분석 접근은 팀이 정하였다. 생성형 AI(OpenAI Codex, Anthropic Claude Code)는 타깃 정의의 타당성 검토, 후보 모형과 대조 실험의 설계안 제시, 예상 반론의 점검에 사용하였다. "
      "**구현.** 최종 제출본의 정제·모형·평가·합성 생성기·웹 앱 코드와 단위 테스트는 Claude Code(Claude Fable 5.2)로 초안을 작성하였고, 팀이 설계 의도와 대조하여 검토하였다. 이전 단계의 탐색용 코드에는 Codex를 사용하였다. "
      "**실험.** 실험 실행과 결과 집계 스크립트의 작성에 Claude Code를 사용하였다. 보고서의 모든 수치는 저장된 결과 파일에서 스크립트가 직접 읽어 넣었으며 AI가 생성한 수치를 그대로 인용한 곳은 없다. "
      "**보고서 작성과 다듬기.** 초안 작성, 문장 교정, 그림 제작 코드에 Claude Code를 사용하였고, 참고문헌의 서지 사항은 원문과 대조하였다. 사진 임베딩에는 사전학습 모형 SigLIP 2를 동결하여 사용하였으며 이는 생성 용도가 아니다. "
      "본 보고서의 합성 자료는 생성형 언어·이미지 모형이 아니라 본문에 기술한 자체 생성기로 만들었다. 내용의 정확성과 해석에 대한 책임은 팀에 있다.")
    page_break(doc)
    heading(doc, '부록 (Appendix)')
    P("**A. 서비스 화면.** 서비스는 https://homeless.streamlit.app/ 한 곳에서 세 화면으로 제공된다. 결과 전망(?page=prognosis)은 본문의 DT-GBM을 그대로 불러 쓰고(소스 v2/app/app.py), "
      "데이터 사이언스 노트북(?page=notebook)은 본 보고서와 같은 결과 파일에서 수치를 읽어 정제 과정과 표 2·그림 3의 근거를 대화형으로 보여 준다. 화면에 보이는 개체는 모두 합성 자료이다.")
    figure(doc, V2 / 'figures/shots/appendix_screens.png', 6.0)
    caption(doc, "**그림 A1.** 서비스 화면. (왼쪽 위) 장면 1: 입소 정보 입력과 원인별 누적발생확률·권장 조치·요인 기여. (오른쪽 위) 장면 2: 보호 경과일을 반영한 조건부 90일 확률로 정렬한 우선 지원 목록. "
                 "(왼쪽 아래) 홈페이지: 보호소 담당자용 기록 검토 화면과 결과 전망·노트북으로 가는 링크. (오른쪽 아래) 데이터 사이언스 노트북 9장: 시험 집합과 예측 시점을 바꾸며 후보 모형의 성능을 비교한다.")
    P(f"**B. 재현.** v2/README.md의 순서(prepare → train_eval → evaluate → exp_structure → exp_ablation → synth → 그림·보고서)로 모든 표와 그림이 다시 생성된다. "
      f"원자료 SHA-256은 {A['source_sha256'][:16]}…이고, 집계 결과는 v2/results/*.json, 합성 공고 10만 건은 v2/data_synthetic/에 있다. "
      f"DT-GBM 초모수 탐색 격자는 잎 15/31/63, 잎당 최소 100/400건이며 검증 NLL은 {', '.join(f3(r['valid_nll']) for r in SEL['gbm']['grid'])}이었다.")
    out = V2 / 'report/GroupProjectReport_2026_Final.docx'
    doc.save(out)
    write_footnote(out, '서비스 홈페이지: https://homeless.streamlit.app/')
    print('saved', out)


if __name__ == '__main__':
    build()
