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
8. 실제 전처리·모델 학습 흐름, 후보 설정 선택, 에포크별 학습·검증 곡선
9. 동일 90일 목표의 AJ·로지스틱 회귀·부스팅·신경망 성능 비교
10. 모델·기관 그룹별 순열 중요도와 저장 모델 재현 검증
11. 고정 분할, 사진 확보 고정본, 해석의 한계
12. 실행 가능한 Jupyter 노트북과 공개 집계 JSON 다운로드

전체 원자료와 정제 마스터는 285,777행입니다. 시간 분석 적격 250,225행과 제외 35,552행을 구분하며 원자료 행을 삭제하지 않습니다. 정제 전 수치 통계는 보존된 원문을 수치로 해석하되 범위 규칙을 적용하기 전의 값입니다. 원문 공란, 수치 해석 불가, 정제 후 결측을 각각 표시합니다.

최종 입양 상태 비율은 미래 입양 확률이나 기간별 누적발생률이 아닙니다. 7장의 피처 순위는 단변량 연관 강도입니다. 10장의 순열 중요도는 학습된 모델의 예측 기여를 별도로 측정하며, 둘 다 인과효과가 아닙니다. 기간은 최종 수정일 기반의 대리값입니다.

## 실행과 갱신

```sh
streamlit run streamlit_app.py
# http://localhost:8501/?page=notebook

# 로컬 비공개 lifecycle 고정본을 가진 경우 공개 집계 다시 생성
python -m research.notebook_export
```

집계 생성기는 마스터의 SHA-256·행 수·ID 유일성·적격 행 수를 감사 결과와 대조합니다. 웹 서버는 `web/data/science_notebook.json`과 `web/data/science_models.json`만 읽으며 원자료나 비공개 디렉터리에 접근하지 않습니다. 웹 실행에는 모델 학습이나 API 인증키가 필요하지 않습니다. 모델 집계와 EDA의 원자료 해시가 다르면 표시를 중단합니다.

Jupyter 다운로드에는 같은 공개 집계가 내장되어 있습니다. pandas·matplotlib·IPython 환경에서 Run All을 실행하면 원자료나 네트워크 연결 없이 분석 표와 그래프를 다시 만들 수 있습니다. 원자료 정제 코드는 설명 셀에 보존하며, 원자료 정제 재실행에는 로컬 비공개 수집본이 필요합니다.

공개 파일에는 개별 공고 ID, 설명문, 전화번호, 주소, 이미지 URL을 포함하지 않습니다. 정제 예시는 합성이며, 희소 범주는 통합하거나 표시에서 제외합니다. 사진 통계는 분석 고정본 당시의 상태로, 실시간 다운로드 진행률이 아닙니다.

## 검증

```sh
python -m unittest discover -s tests -p test_science_notebook.py -v
python -m unittest discover -s tests/research -p test_notebook_export.py -v
```

## 모델 실험과 해석

`notebook90-independent-v1`은 동일 lifecycle 마스터와 기관 분할을 사용한 독립 정형 데이터 실험입니다. 기존 CPU 실험이나 텍스트·사진 실험의 결과를 섞지 않았습니다. 2023년 76,830건에서 전처리와 후보 모델을 학습하고 2024년 상반기 36,681건에서 설정을 선택합니다. 학습+검증 113,511건으로 다시 적합한 뒤, 2025년 7–9월의 기존 기관 16,694건과 학습 제외 기관 4,810건을 별도로 평가합니다. Calibration 집합은 보정 전 비교에 사용하지 않습니다.

AJ 공통 기준선, IPCW 로지스틱 회귀, 히스토그램 부스팅, 6원인 경쟁위험 신경망을 비교합니다. 신경망은 검증 NLL로 조기 종료하고 검증 90일 Brier로 너비를 선택합니다. 최종 결과는 3개 시드의 확률 평균입니다. 성능표에는 Brier, ROC AUC, Log loss, Average precision과 분모를 표시합니다. 시험 결과는 튜닝이나 피처 선택에 사용하지 않습니다.

순열 중요도는 동일 시험 집합에서 학습된 모델·정답·가중치를 고정하고, 원본 피처별 변환 열을 함께 섞는 5회 반복입니다. `ΔBrier = 셔플 후 Brier - 원래 Brier`; 오차선은 ±1 셔플 표준편차이며 모집단의 95% 신뢰구간이 아닙니다. 관련 피처는 서로를 대신할 수 있고 셔플이 드문 조합을 만들 수 있습니다. AJ는 개별 피처를 쓰지 않아 중요도가 0입니다. 저장 모델 재로딩의 전행 예측값과 성능 일치도 검증합니다.

학습 재현에는 `requirements-notebook-models.txt` 환경과 비공개 수집본이 필요합니다. 새 결과 경로를 지정합니다. 실제 실행 명령과 전처리·학습·중요도 소스는 웹의 실험 코드와 다운로드 노트북에도 포함됩니다.

```sh
python -m pip install -r requirements-notebook-models.txt
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m research.notebook_model_export --results results/notebook90_new_run --output web/data/science_models.json
python -m unittest discover -s tests -p test_notebook_models.py -v
python -m unittest discover -s tests/research -p test_notebook_model_export.py -v
```

상단에는 실제 집계 기반 결과 요약과 5단계 바로가기를 두고, 12개 섹션 목차·모바일 지표 배치·일관된 그래프 색상·접이식 상세 증거를 제공합니다. 다운로드 노트북의 Run All은 공개 집계에서 학습 곡선·성능표·중요도 그래프까지 재현하며, 비공개 원자료로 모델을 다시 학습하는 작업과 구분합니다.
