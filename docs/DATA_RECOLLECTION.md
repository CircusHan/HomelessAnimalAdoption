# 보고서 기준 데이터와 동물 사진 다시 받기

보고서의 국내 데이터는 **2023-01-01~2025-09-30 접수, 전국 개·고양이, 모든 처리 상태**가 대상이다. 현재 조회되는 구조동물 기록과 공고 사진을 공고 ID로 연결해 다시 받을 수 있다. 과거 수집 이후 수정·삭제가 있을 수 있으므로 기존 250,225건과 동일한 결과를 보장하지 않는다.

## 확인한 공식 항목

[공공데이터포털 15098931](https://www.data.go.kr/data/15098931/openapi.do)의 구조동물 조회 v2 문서·페이지 내 Swagger를 2026-12-20 확인했다. `bgnde`/`endde`는 구조날짜 범위, `numOfRows`는 최대 1,000이다. 상태·지역 필터를 지정하지 않고 전체 페이지를 조회한다. 현재 사진 필드는 `popfile1`~`popfile8`(Image1~Image8)이며, 각 공고에 실제로 제공되는 수는 다르다. 구버전 자료의 `popfile`, `filename`도 호환한다.

사진 URL을 저장하는 것과 사진 파일을 다운로드하는 것은 별도 단계다. 오래된 URL의 접근 가능성, 전체 성공률, 사진 크기는 인증키로 실제 조회한 후 확인해야 한다. 현재 프로젝트 환경에는 인증키가 없어 신규 실데이터·실사진 다운로드는 아직 실행하지 않았다.

## 인증키 설정

위 공식 서비스에서 활용 신청 후 발급한 키를 로컬 환경변수 `DATA_GO_KR_SERVICE_KEY`에 설정한다. 키는 채팅이나 저장소에 올리지 않는다. macOS 기본 zsh에서는 다음처럼 입력 내용을 표시하거나 셸 기록에 남기지 않고 설정할 수 있다.

```zsh
read -r -s 'DATA_GO_KR_SERVICE_KEY?공공데이터포털 인증키: '
export DATA_GO_KR_SERVICE_KEY
```

이 명령과 아래 수집 명령은 같은 터미널에서 실행한다. URL 인코딩된 키와 디코딩된 키를 모두 지원한다. 키는 공식 API에만 전송하고 사진 요청에는 넣지 않는다.

## 수집 순서

프로젝트 루트에서 실행한다. 아래 폴더명은 실행 예시이므로 다른 날 다시 수집할 때 새 이름을 사용한다. 표준 라이브러리만으로 1~3단계를 실행할 수 있다.

```bash
# 1. 모든 상태·축종의 기록과 사진 주소를 한 스냅숏에 보존
python3 -m research.snapshots collect \
  --start 20230101 --end 20250930 \
  --output data/private_snapshots/report-2026-12-20/snapshot.json

# 2. 보고서 대상인 개·고양이만 CSV로 내보내기 (모든 처리 상태 유지)
python3 -m research.snapshots export-csv \
  data/private_snapshots/report-2026-12-20/snapshot.json \
  --output data/private_snapshots/report-2026-12-20/animals.csv

# 3. 먼저 사진 URL 100개를 시도해 크기·실패율 확인
python3 -m research.photos \
  data/private_snapshots/report-2026-12-20/snapshot.json \
  --output-dir data/private_snapshots/report-2026-12-20/photos --limit 100

# 같은 스냅숏으로 이어서 전체 사진 다운로드 (검증된 성공 파일은 건너뜀)
python3 -m research.photos \
  data/private_snapshots/report-2026-12-20/snapshot.json \
  --output-dir data/private_snapshots/report-2026-12-20/photos
```

`--limit`은 공고 수가 아니라 **이번 실행에서 시도할 사진 URL 수**다. 실패한 사진까지 다시 시도하려면 마지막 명령에 `--retry-failed`를 추가한다. 기본 요청 간격은 0.2초이고 `--delay`로 늘릴 수 있다. 같은 출력 폴더에는 한 프로세스만 실행한다. 사진이 많으면 다운로드와 디스크 사용량이 커질 수 있다.

기본 사진 호스트는 `animal.go.kr` 및 그 하위 도메인이다. 공식 응답이 다른 호스트를 제공하면 출처를 확인한 후에만 `--allow-host 호스트명`으로 추가한다. 리디렉션도 같은 조건을 검사한다. 이미지의 MIME과 파일 시그니처를 확인하고 10 MiB를 초과한 응답·HTML 오류 페이지는 실패로 기록한다. 이미지 디코더를 이용한 전체 픽셀 검증은 하지 않는다.

## 결과 파일과 연결 방법

| 파일 | 내용 |
|---|---|
| `snapshot.json` | 수집 시작·종료 시각, 조회 범위, 전체 건수, 페이지별 반환 건수·시각, 허용 필드와 사진 주소 |
| `animals.csv` | 개·고양이 구조화 자료, `desertionNo`, 사진 주소, 스냅숏 관측 시각 |
| `photos/images/` | 공고 ID·사진 필드·파일 해시로 구분한 실제 이미지 |
| `photos/manifest.jsonl` | 공고 ID(`animal_id`), 사진 출처·필드, 스냅숏 해시, 다운로드 시각, 로컬 경로·크기·해시, 성공·실패·사진 없음 |

CSV의 `desertionNo`와 사진 목록의 `animal_id`를 문자열로 연결한다. 전처리한 에피소드 CSV의 `animal_id`도 같은 공고 ID다. 성공한 사진은 `status=downloaded`이며 `path`는 사진 출력 폴더 기준 상대 경로다. 같은 동물의 재공고 여부까지 식별하는 영구 개체 ID는 아니다.

스냅숏과 CSV는 기존 파일을 덮어쓰지 않는다. 전체 페이지의 건수 불일치·중복 ID·알 수 없는 상태는 저장 전에 중단한다. 사진 실패가 있어도 다른 사진은 계속 받으며, 재시작 때 성공 파일의 크기와 해시를 검증한다. 스냅숏은 허용된 구조화 필드와 사진 URL만 담고 전화번호·담당자·상세 주소·RFID·자유 텍스트는 저장하지 않는다. 전체 원응답 원문을 보존하는 기능은 아니다. 기본 출력 폴더 `data/private_snapshots/`는 Git에서 제외된다.

## 기존 분석 형식으로 변환

아래는 **기존 보고서 정제를 재적용**하는 선택 단계다. `--collected`에는 스냅숏 `observed_end`를 한국 시간으로 환산한 날짜를 넣는다. 아래 날짜는 예시다. 반드시 별도 출력 경로를 주어 기존 연구 파일을 유지한다.

```bash
.venv-research/bin/python src/prepare_kr.py \
  data/private_snapshots/report-2026-12-20/animals.csv \
  data/private_snapshots/report-2026-12-20/episodes_kr.csv.gz \
  --collected 2026-12-20
```

기존과 같이 일괄 수정일 기록을 제외하므로 제외되지 않은 수집본 `animals.csv`도 보관한다. 보호중·공고중은 지정 수집일로 검열하고 종료 사건은 여전히 수정일로 근사한다. 수정일을 실제 입양일이라고 해석하지 않는다. 전처리 CSV는 사진 컬럼을 포함하지 않으며 사진 목록을 ID로 연결한다.

## 연구에서의 해석

지금 받은 사진은 현재 공고에 남아 있는 사진이다. 접수 당시의 사진·특징이나 과거 버전을 복원했다는 근거가 되지 않는다. 접수 당시 자료가 필요한 후속 연구는 새 공고부터 반복 관측하여 버전을 쌓아야 한다. 자동 수집 일정은 설치하지 않는다.

기존 웹사이트의 예시 사진은 연구 표본과 연결하지 않는다. 사진의 재배포·학습 이용 조건은 보고서의 데이터 카드에 따라 별도로 확인하며, API의 이용허락 표기만으로 모든 사진의 제3자 권리가 확인되었다고 주장하지 않는다.
