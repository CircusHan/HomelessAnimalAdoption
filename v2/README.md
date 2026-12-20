# 곁 v2 — 유기동물 결과 전망(이산시간 경쟁위험 모형)

최종 보고서(`report/GroupProjectReport_2026_Final.{docx,pdf}`)의 모든 수치·표·그림을 원자료에서 다시 만드는 독립 파이프라인이다. 상위 디렉터리의 기존 코드(`src/`, `research/`, `web/`)에 의존하지 않는다.

## 구성

| 경로 | 내용 |
|---|---|
| `src/prepare.py` | 원자료 285,777건 → 정제·타깃·분할(행 단위 규칙만), 집계 감사 `results/data_audit.json` |
| `src/survival.py` | 인-기간 전개, 위험률→CIF, Aalen–Johansen, 지표, 군집 부트스트랩 |
| `src/models.py` | AJ · DT-Logit · DT-GBM(주 모형) · DT-MLP · Binary-GBM, 기준 시점 재검열 |
| `src/train_eval.py` | 초모수 선택(검증 NLL)과 시험 예측. 단계별 독립 프로세스 |
| `src/evaluate.py` | 시험 평가(Brier·AUC·ECE, 보호소 군집 부트스트랩 1,000회, 선별 효용) |
| `src/exp_structure.py` | 학습 구조(위험률 vs 이진) × 학습 이력 길이 |
| `src/exp_ablation.py` | 입력 절제, 설명문·사진 추가, 일괄 종료 기록 민감도 |
| `src/embed_photos.py` | 동결 SigLIP 2 사진 임베딩(재개 가능) |
| `src/synth.py` | 순차 조건부 합성 생성기, 유사성·암기·수량·효용(TSTR) 검증 |
| `src/simulate.py` | 참 CIF를 아는 모의실험 |
| `src/fig_overview.py`, `src/fig_results.py`, `src/capture.py` | 그림 1·2, 앱 화면 캡처 |
| `tests/test_core.py` | 단위 테스트 13건 |
| `app/app.py` | Streamlit 데모(합성 개체만 표시) |
| `report/build_report.py` | 결과 JSON에서 보고서 docx 생성 |
| `results/` | 집계 결과(JSON) — 공개 가능 |
| `data_synthetic/` | 합성 공고 10만 건 — 공개 가능 |
| `artifacts/` | 행 단위 중간 산출물(비공개, git 제외) |

## 재현 순서

```bash
PY=.venv-research/bin/python          # 저장소 루트에서 실행
$PY v2/src/prepare.py
$PY -m pytest v2/tests -q
$PY v2/src/simulate.py
$PY v2/src/train_eval.py aj gbm binary
$PY v2/src/train_eval.py mlp          # PyTorch와 LightGBM은 별도 프로세스로 실행
$PY v2/src/train_eval.py logit
$PY v2/src/evaluate.py
$PY v2/src/exp_structure.py
$PY v2/src/embed_photos.py            # 사진이 있을 때만
$PY v2/src/exp_ablation.py tab text batch photo
$PY v2/src/synth.py
$PY v2/src/export_app.py
$PY v2/src/fig_overview.py && $PY v2/src/fig_results.py
v2/.venv-app/bin/streamlit run v2/app/app.py --server.port 8931 --server.address localhost
v2/.venv-app/bin/python v2/src/capture.py
$PY v2/report/build_report.py
```

원자료(`data/private_snapshots/notices-2026-12-20/notices.csv`)와 사진은 비공개 고정본이다. 원자료 없이도 `data_synthetic/`의 합성 공고로 모형 학습 코드를 실행해 볼 수 있다.
