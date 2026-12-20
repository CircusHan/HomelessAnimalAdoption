# 곁 데이터 사이언스 노트북

공유 링크: **https://homeless.streamlit.app/?page=notebook**

홈페이지 상단의 `데이터 사이언스 노트북` 링크로도 열 수 있습니다. 기존 웹사이트와 동물 공유 링크는 그대로 사용할 수 있습니다.

## 화면에서 확인할 내용

1. 2026-12-20 재수집 자료의 출처·관측 시점·전체 컬럼 사전
2. 월별 접수량, 축종·최종 상태·성별·중성화·지역·품종 분포
3. 미래 출생, 모호한 체중, 일괄 수정, 결과 단어 등 품질 진단
4. 정제 규칙과 정제 전후 합성 예시, 실제 처리 코드
5. 결측·평균·표준편차·중앙값·분포의 변화와 지역별 제외 편중
6. 그룹별 최종 입양 상태 비율과 Wilson 95% 구간, Spearman 상관
7. bias-corrected Cramér V를 사용한 피처 연관도 순위
8. 왜 이산시간 경쟁위험 구조인지, 후보 모형 6개의 역할, 기준 시점·분할, 검증 집합에서의 설정 선택
9. 기존 보호소·제외 보호소 시험에서의 30·90·180일 성능(Brier·AUC·ECE, 보호소 단위 95% 구간), 다섯 원인의 동시 예측, 보정 곡선, 학습 구조 × 이력 길이 실험
10. 입력 묶음을 빼거나 더해 다시 학습한 결과(보호소·지역, 개체 특성, 설명문, 사진)
11. 단위 테스트·모의 자료 복원·수정일 민감도와 합성 공고의 생성 방법·유사성·수량
12. 실행 가능한 Jupyter 노트북과 공개 집계 JSON 다운로드
13. 핵심 발견, 설계·구현 검증, 데이터 한계와 개선 우선순위, 합성 데이터의 근거

8–11장과 결론은 최종 보고서와 같은 실험(`v2/`, 주 모형 DT-GBM)의 결과이며 [결과 전망 페이지](https://homeless.streamlit.app/?page=prognosis)의 모형과 같습니다.

전체 원자료와 정제 마스터는 285,777행입니다. 시간 분석 적격 250,225행과 제외 35,552행을 구분하며 원자료 행을 삭제하지 않습니다. 정제 전 수치 통계는 보존된 원문을 수치로 해석하되 범위 규칙을 적용하기 전의 값입니다. 원문 공란, 수치 해석 불가, 정제 후 결측을 각각 표시합니다.

최종 입양 상태 비율은 미래 입양 확률이나 기간별 누적발생률이 아닙니다. 7장의 피처 순위는 단변량 연관 강도입니다. 10장은 입력 묶음을 빼고 다시 학습해 예측 기여를 별도로 측정하며, 둘 다 인과효과가 아닙니다. 기간은 최종 수정일 기반의 대리값입니다.

## 실행과 갱신

```sh
streamlit run streamlit_app.py
# http://localhost:8501/?page=notebook

# 로컬 비공개 lifecycle 고정본을 가진 경우 공개 집계 다시 생성
python -m research.notebook_export
```

집계 생성기는 마스터의 SHA-256·행 수·ID 유일성·적격 행 수를 감사 결과와 대조합니다. 웹 서버는 `web/data/science_notebook.json`과 `web/data/v2_notebook.json`만 읽으며 원자료나 비공개 디렉터리에 접근하지 않습니다. 웹 실행에는 모델 학습이나 API 인증키가 필요하지 않습니다. 모델 집계와 EDA의 원자료 해시가 다르면 표시를 중단합니다.

Jupyter 다운로드에는 같은 공개 집계가 내장되어 있습니다. pandas·matplotlib·IPython 환경에서 Run All을 실행하면 원자료나 네트워크 연결 없이 분석 표와 그래프를 다시 만들 수 있습니다. 원자료 정제 코드는 설명 셀에 보존하며, 원자료 정제 재실행에는 로컬 비공개 수집본이 필요합니다.

공개 파일에는 개별 공고 ID, 설명문, 전화번호, 주소, 이미지 URL을 포함하지 않습니다. 정제 예시는 합성이며, 희소 범주는 통합하거나 표시에서 제외합니다. 사진 통계는 분석 고정본 당시의 상태로, 실시간 다운로드 진행률이 아닙니다.

## 검증

```sh
python -m unittest discover -s tests -p test_science_notebook.py -v
python -m unittest discover -s tests/research -p test_notebook_export.py -v
```

## 모델 실험과 해석

모델 장은 `v2/results/*.json`을 `python v2/src/export_web.py`로 묶은 `web/data/v2_notebook.json`을 읽습니다. 화면의 모든 수치는 이 파일에서 계산하며, 탐색 집계와 원자료 SHA-256·행 수·적격 행 수가 다르면 표시를 중단합니다.

- 구조: 입소 후 180일을 12개 구간으로 나눈 이산시간 경쟁위험 모형(입양·반환·자연사·안락사·기증). 기준 시점 2025-01-01 이전 기록은 그 시점에 알 수 있던 범위로 다시 검열합니다.
- 분할: 학습 112,027건(2024년 6월까지), 검증 36,158건(2024년 7–12월), 시험 48,039건(2025년 1–9월, 기존 보호소 222곳)과 15,142건(학습에서 제외한 보호소 88곳).
- 비교: AJ 기준선, DT-Logit, DT-GBM(채택), DT-MLP, 검열을 반영하지 않는 이진 분류기 두 종류.
- 재현 순서와 소스는 `v2/README.md`, `v2/src/`에 있습니다.

```sh
python v2/src/export_web.py          # 결과 JSON -> web/data/v2_summary.json, v2_notebook.json
python -m pytest tests/test_notebook_v2.py tests/test_notebook_explanations.py tests/test_science_notebook.py
```

## 이전 탐색 실험

최종 모형을 정하기 전의 90일 단일 시점 실험(`notebook90-independent-v1`)과 그 방법론 리뷰는 노트북에서 내렸습니다. 집계는 `results/notebook_exploration_archive/`에, 생성 코드는 `research/notebook_model_export.py`, `research/notebook_review_audit.py`, `research/notebook_censoring_sensitivity.py`에, 리뷰 기록은 [NOTEBOOK_METHOD_REVIEW.md](NOTEBOOK_METHOD_REVIEW.md)에 남아 있습니다. 분할과 평가 건수가 달라 최종 결과와 직접 비교할 수 없습니다.
