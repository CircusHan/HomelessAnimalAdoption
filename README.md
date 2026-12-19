# 유기동물 입양 소요 기간 예측 (생존 분석)

보호소에 들어온 개·고양이가 입양되기까지 걸리는 기간의 분포를 예측해, 오래 남을 위험이 큰 동물을 먼저 찾아낸다.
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

## 파일 구성

| 파일 | 내용 |
|---|---|
| `src/prepare_kr.py`, `src/prepare.py` | 원본을 보호 에피소드 표로 변환 |
| `src/features_kr.py`, `src/features.py` | 접수 시점 정보만으로 0/1 특징 생성 |
| `src/models.py` | Cox 모형, Kaplan-Meier, 검열 무시 회귀, 검열 반영 AFT(로그정규, Weibull), 로지스틱, 평가 지표 |
| `src/config.py` | 데이터셋별 설정(기준 시점, 학습 기간 등) |
| `src/run_experiments.py` | 학습 기간별 비교(인위적 검열), 특징 묶음 실험, 모델 저장 |
| `src/extra_experiments.py` | 후보 모델 비교, 학습 건수별 변화, 정규화 선택, 수렴 곡선 |
| `src/robustness.py` | 기준 시점을 바꾼 반복 |
| `src/predict.py` | 저장된 모형으로 예측, 조건 필터 |
| `tests/check_cox.py` | 수치 미분 대조, 합성 데이터 계수 복원, lifelines 대조(설치 시) |
| `results/kr/`, `results/austin/` | 실험 결과 표, 그림, 실행 로그, 저장된 모형 |

## 주요 결과 (국내 자료, 기준 시점 2025-01-01, 테스트 40,815건)

| | Cox (검열 반영) | 로그정규 회귀 (검열 버림) |
|---|---|---|
| C-index, 학습 기간 1년 | 0.704 | 0.667 |
| C-index, 학습 기간 90일 | 0.679 | 0.596 |
| NLL(30일), 학습 기간 1년 | 0.477 | 0.579 |

- 학습 데이터는 약 1만~3만 건에서 포화한다(1만 건 0.698, 18.7만 건 0.702).
- 검열을 반영한 후보(로그정규 AFT, Weibull AFT, Cox) 중 분포 예측은 Cox가 가장 좋다.
- 기준 시점 6개 반복에서 Cox가 모두 앞선다(C-index 차이 평균: 90일 +0.094, 1년 +0.030).
- 예측 점수로 3등분하면 90일 시점 미입양 비율이 76% / 53% / 32%로 갈린다.

## 한계

- 국내 자료의 종료 시점은 수정일 근사이며 개별 수정의 오차는 검증하지 못했다.
- 자연사·안락사를 검열로 처리해 독립 검열 가정이 깨진다. 확률은 절대 수치보다 순위로 읽어야 한다.
- C-index 0.70은 높지 않다. 사진 같은 정보가 특징에 없다.
- 특징 글(special_mark)의 단어는 종료 뒤 수정 흔적이 있어 주 모델에서 제외했다.
