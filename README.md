# 유기동물 입양 소요 기간 예측 (생존 분석)

유기동물 기록의 입양·자연사·안락사·반환 등 경쟁 사건을 구분하고, 입양 누적발생 예측과 지원 검토 화면을 연구한다. 기존 수정일 기반 자료는 실제 종료일이 검증된 데이터가 아니다.
주 모델은 Cox 비례위험 모형(numpy 직접 구현)이고, 검열을 무시하는 회귀 등 5개 비교모델을 함께 구현했다.

## 곁 웹사이트

보고서의 시나리오를 실제로 조작할 수 있는 웹사이트 **곁**을 `web/`에 추가했습니다. 입양 탐색, 관심 저장, 입양·임시보호 준비, 연구 결과, CSV 기반 보호소 지원 계획을 제공합니다.

```bash
cd web
npm run dev     # http://localhost:4173
npm test        # 원본 모델 일치 및 CSV 검증
npm run build   # 정적 배포용 dist/
```

Node.js 20 이상, 추가 패키지 설치 불필요. 연구 표본의 사진·이름은 예시이며 현재 입양 공고가 아닙니다. 자세한 내용은 [웹사이트 실행 안내](web/README.md)를 참고하세요.

## Streamlit Community Cloud 배포

배포 화면에서 다음 값을 사용하세요.

| 항목 | 값 |
|---|---|
| Repository | `CircusHan/HomelessAnimalAdoption` |
| Branch | `main` |
| Main file path | `streamlit_app.py` |
| Advanced settings → Python | `3.13` (로컬 검증 버전) |

`master` 브랜치는 없습니다. 실행 파일이 자동 선택되지 않으면 위 경로를 직접 입력하세요.

로컬에서 Streamlit으로 실행하려면:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Streamlit 안에서도 기존 웹 디자인과 기능을 그대로 사용합니다. 사진·모델·스크립트를 함께 포함하므로 별도 Node 서버나 웹 빌드가 필요하지 않습니다. 기존 정적 웹 실행 방식도 유지됩니다.

## 실행 방법

```bash
pip install -r requirements.txt
python tests/check_cox.py                 # 구현 검증 (기울기, 합성 데이터 복원)
python src/run_experiments.py kr          # 주 실험: 학습 기간별 비교, 특징 묶음, 모델 저장 (약 2분)
python src/extra_experiments.py kr        # 후보 모델 비교, 학습 건수별 변화, 정규화 선택 (약 5분)
python src/robustness.py kr               # 기준 시점 6개로 반복
python src/predict.py kr                  # 테스트 데이터 20건 예측
python src/predict.py kr data/test_samples_kr.csv --filter animal_type=개 sido=경상남도
python src/report_figures.py              # 보고서용 그림
```

`kr` 대신 `austin`을 주면 같은 실험을 Austin 자료로 실행한다. 전처리된 데이터가 `data/`에 들어 있어 원본 없이 바로 실행된다.
원본에서 다시 만들려면:

```bash
python src/prepare_kr.py <animals.csv>
python src/prepare.py <Austin_Intakes.csv> <Austin_Outcomes.csv>
```

## 데이터

| | 국내 (주 데이터) | Austin (재현용) |
|---|---|---|
| 출처 | 국가동물보호정보시스템 구조동물 조회 서비스 (공공데이터포털) | Austin Animal Center 공개 자료 |
| 기간 | 2023-01 ~ 2025-09 접수 | 2013-10 ~ 2025-05 |
| 에피소드 | 250,225건 | 163,605건 |
| 입양(사건) 비율 | 28% | 51% |
| 종료 시점 | 수정일로 근사 (입양 날짜 항목 없음) | 분 단위로 기록됨 |
| 테스트 데이터 | `data/test_samples_kr.csv` (20건) | `data/test_samples.csv` (20건) |

국내 자료는 2026-07-01 새벽에 광주·전남 지역 35,552건이 일괄 갱신되어 있어 그 기록을 제외했다(`src/prepare_kr.py`).

보고서와 같은 기간의 **데이터 및 실제 공고 사진 재수집**은 [재수집 안내](docs/DATA_RECOLLECTION.md)를 참고하세요. `research.snapshots`로 사진 주소를 포함한 스냅숏과 CSV를 만들고, `research.photos`로 공고 ID에 연결한 사진 파일과 성공·실패 목록을 저장합니다. 실제 API 조회에는 로컬 인증키가 필요합니다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `src/prepare_kr.py`, `src/prepare.py` | 원본을 보호 에피소드 표로 변환 |
| `src/features_kr.py`, `src/features.py` | 구조화 값으로 0/1 특징 생성(접수 시점 가용성 미검증) |
| `src/models.py` | Cox 모형, Kaplan-Meier, 검열 무시 회귀, 검열 반영 AFT(로그정규, Weibull), 로지스틱, 평가 지표 |
| `src/config.py` | 데이터셋별 설정(기준 시점, 학습 기간 등) |
| `src/run_experiments.py` | 학습 기간별 비교(인위적 검열), 특징 묶음 실험, 모델 저장 |
| `src/extra_experiments.py` | 후보 모델 비교, 학습 건수별 변화, 정규화 선택, 수렴 곡선 |
| `src/robustness.py` | 기준 시점을 바꾼 반복 |
| `src/predict.py` | 저장된 모형으로 예측, 조건 필터 |
| `tests/check_cox.py` | 수치 미분 대조, 합성 데이터 계수 복원, lifelines 대조(설치 시) |
| `results/kr/`, `results/austin/` | 실험 결과 표, 그림, 실행 로그, 저장된 모형 |

## 기존 단일 원인 실험 결과 (국내 자료, 기준 시점 2025-01-01, 테스트 40,815건)

| | Cox (검열 반영) | 로그정규 회귀 (검열 버림) |
|---|---|---|
| C-index, 학습 기간 1년 | 0.704 | 0.667 |
| C-index, 학습 기간 90일 | 0.679 | 0.596 |
| NLL(30일), 학습 기간 1년 | 0.477 | 0.579 |

- 기존 선형 Cox 학습 곡선은 약 1만~3만 건에서 포화하는 양상을 보였다(1만 건 0.698, 18.7만 건 0.702).
- 기존 단일 원인 비교의 NLL은 Cox가 가장 낮았다. 1년 C-index의 근소한 차이는 유의한 우위로 단정하지 않는다. 이 NLL은 실제 경쟁위험 확률의 보정 평가가 아니다.
- 기준 시점 6개 반복에서 Cox가 모두 앞선다(C-index 차이 평균: 90일 +0.094, 1년 +0.030).
- 76% / 53% / 32%는 경쟁 사건을 검열한 90일 KM 생존 추정값이다. 실제 보호 중 비율이나 단순 미입양 비율이 아니다.

## 한계

- 국내 자료의 종료 시점은 수정일 근사이며 개별 수정의 오차는 검증하지 못했다.
- 원인별 Cox의 1-S는 경쟁 사건을 반영한 입양 CIF가 아니다. 웹/CLI는 절대 확률을 제거하고 상대 순서만 표시한다. 순서의 현장 효과도 아직 검증하지 않았다.
- C-index 0.70은 높지 않다. 사진 같은 정보가 특징에 없다.
- 특징 글(special_mark)의 단어는 종료 뒤 수정 흔적이 있어 주 모델에서 제외했다.

## 2026-12-20 연구 개정

코멘트 검증과 반영 내역은 [검토 기록](docs/REVIEW_RESPONSE.md), 새로운 실험은 [벤치마크 프로토콜](docs/BENCHMARK_PROTOCOL.md), 데이터 조건은 [데이터 카드](docs/DATASET_CARD.md), 학회 제출까지의 조건은 [연구 로드맵](docs/RESEARCH_ROADMAP.md)을 참고하세요. 새 실험 결과는 기존 results/kr와 분리해 results/benchmark_v2*/에 보관합니다.

```bash
python -m venv .venv-research
.venv-research/bin/pip install -r requirements-research.txt
.venv-research/bin/python -m unittest discover -s tests/research -v
.venv-research/bin/python -m research.benchmark
.venv-research/bin/python -m research.benchmark --scenario late --out results/benchmark_v2_late
.venv-research/bin/python -m research.benchmark --scenario unseen_shelter --out results/benchmark_v2_unseen
.venv-research/bin/python -m research.audit
.venv-research/bin/python -m research.summarize
```
