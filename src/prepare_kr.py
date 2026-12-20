"""국가동물보호정보시스템 구조동물 자료(CSV)를 보호 에피소드 표로 만든다.

사용법: python src/prepare_kr.py <animals.csv> [출력 경로] [--collected YYYY-MM-DD]

이 자료에는 입양 날짜 항목이 없다. 종료 시점은 수정일(updTm)로 근사한다.
- 2026-07-01 새벽에 광주·전남 지역 기록이 한꺼번에 갱신되어(행정구역 명칭 변경으로 추정)
  해당 기록은 수정일이 종료 시점이 아니다. 하루 갱신 건수가 평소의 5배를 넘는 날의 기록을 제외한다.
- 2023년 기록은 수정일이 날짜까지만 있으므로 기간은 일 단위로 계산한다.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

COLLECTED = pd.Timestamp("2026-12-18")   # 자료를 내려받은 날


def build(path: str, collected=COLLECTED) -> pd.DataFrame:
    collected = pd.Timestamp(collected).normalize()
    if pd.isna(collected):
        raise ValueError("수집일은 유효한 날짜여야 합니다.")
    d = pd.read_csv(path, dtype="string", low_memory=False)
    d = d[d["upKindNm"].isin(["개", "고양이"])].copy()
    upd = pd.to_datetime(d["updTm"], format="mixed")
    per_day = upd.dt.date.map(upd.dt.date.value_counts())
    bulk = per_day > 5 * upd.dt.date.value_counts().median()
    print(f"일괄 갱신으로 제외: {int(bulk.sum()):,}건 ({bulk.mean():.1%})")
    d, upd = d[~bulk], upd[~bulk]

    intake = pd.to_datetime(d["happenDt"].astype(str), format="%Y%m%d")
    in_care = d["processState"].isin(["보호중", "공고중"])
    end = upd.dt.normalize().where(~in_care, collected)
    state = d["processState"].str.extract(r"\((.+)\)")[0].fillna("보호중")
    birth = pd.to_numeric(d["age"].str.extract(r"(\d{4})")[0], errors="coerce")
    weight = pd.to_numeric(d["weight"].str.extract(r"([\d.]+)")[0], errors="coerce")
    out = pd.DataFrame({
        "animal_id": d["desertionNo"],
        "intake_time": intake,
        "end_time": end,
        "outcome_type": state,
        "animal_type": d["upKindNm"],
        "breed": d["kindNm"],
        "color": d["colorCd"].fillna(""),
        "sex": d["sexCd"],
        "neuter": d["neuterYn"],
        "age_years": (intake.dt.year - birth).clip(lower=0),
        "under_60d": d["age"].str.contains("60일미만", na=False).astype(int),
        "weight_kg": weight.where(weight.between(0.05, 80)),      # 입력 오류(수백 kg 이상)는 결측 처리
        "sido": d["orgNm"].str.split().str[0],
        "care_name": d["careNm"],
        "special_mark": d["specialMark"].fillna("") if "specialMark" in d else "",
    })
    out["duration_days"] = (out["end_time"] - out["intake_time"]).dt.days.clip(lower=0).astype(float)
    out["duration_days"] = out["duration_days"].clip(lower=0.5)     # 당일 종료는 0.5일로 둔다
    out["adopted"] = (out["outcome_type"] == "입양").astype(int)
    return out.sort_values("intake_time").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="구조동물 원본 CSV")
    parser.add_argument("output", nargs="?", default="data/episodes_kr.csv.gz")
    parser.add_argument(
        "--collected", type=lambda value: datetime.strptime(value, "%Y-%m-%d"),
        default=COLLECTED, metavar="YYYY-MM-DD", help="보호중·공고중 기록의 관측 종료일 (기본: 2026-12-18)",
    )
    args = parser.parse_args()
    dst = args.output
    df = build(args.input, collected=args.collected)
    df.to_csv(dst, index=False)
    print(f"{len(df):,}개 에피소드 저장: {dst}")
    print(df["outcome_type"].value_counts().to_string())
    print("입양 비율:", round(df["adopted"].mean(), 3))
    print("보호 기간(일) 분위수:", df["duration_days"].quantile([0.25, 0.5, 0.75, 0.95]).round(1).values)
    print("입양된 동물의 기간 분위수:", df.loc[df.adopted == 1, "duration_days"].quantile([0.1, 0.5, 0.9]).round(1).values)
