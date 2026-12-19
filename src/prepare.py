"""원본 CSV 두 개(입소, 종료)를 '보호 에피소드' 표 하나로 만든다.

사용법:
    python src/prepare.py <intakes.csv> <outcomes.csv> [출력 경로]

한 동물이 여러 번 입소할 수 있으므로 Animal ID만으로 단순 결합하면 안 된다.
각 입소에 대해 '그 입소 이후, 다음 입소 이전'의 첫 종료 기록을 짝으로 삼는다.
짝이 없는 입소는 자료 마지막 시점까지 보호 중인 것으로 본다(검열).
"""
import sys

import numpy as np
import pandas as pd

DATA_END = pd.Timestamp("2025-05-05 07:22:00")  # 종료 표의 마지막 기록 시각


def age_to_days(s: pd.Series) -> pd.Series:
    """'2 years', '3 weeks' 같은 문자열을 일수로 바꾼다."""
    parts = s.str.extract(r"(-?\d+)\s+(\w+)")
    n = pd.to_numeric(parts[0], errors="coerce")
    unit = parts[1].str.rstrip("s").map({"day": 1, "week": 7, "month": 30.44, "year": 365.25})
    return (n * unit).clip(lower=0)


def build(intake_path: str, outcome_path: str) -> pd.DataFrame:
    I = pd.read_csv(intake_path).drop_duplicates()
    O = pd.read_csv(outcome_path).drop_duplicates()
    I["intake_time"] = pd.to_datetime(I["DateTime"], format="%m/%d/%Y %I:%M:%S %p")
    O["outcome_time"] = pd.to_datetime(O["DateTime"].str.slice(0, 19))

    I = I.sort_values(["Animal ID", "intake_time"]).reset_index(drop=True)
    I["visit_no"] = I.groupby("Animal ID").cumcount()  # 이전 입소 횟수
    I["next_intake"] = I.groupby("Animal ID")["intake_time"].shift(-1)

    O = O[["Animal ID", "outcome_time", "Outcome Type", "Outcome Subtype"]]
    m = pd.merge_asof(
        I.sort_values("intake_time"),
        O.sort_values("outcome_time"),
        left_on="intake_time",
        right_on="outcome_time",
        by="Animal ID",
        direction="forward",
    )
    # 다음 입소보다 늦은 종료는 이번 입소의 짝이 아니다.
    bad = m["next_intake"].notna() & (m["outcome_time"] >= m["next_intake"])
    m.loc[bad, ["outcome_time", "Outcome Type", "Outcome Subtype"]] = [pd.NaT, None, None]
    # 다음 입소가 있는데 종료 기록이 없으면 기록 누락이므로 버린다.
    m = m[~(m["outcome_time"].isna() & m["next_intake"].notna())]

    m = m[m["Animal Type"].isin(["Dog", "Cat"])]
    m = m[~m["Intake Type"].isin(["Wildlife", "Euthanasia Request"])]

    in_care = m["outcome_time"].isna()
    end = m["outcome_time"].fillna(DATA_END)
    out = pd.DataFrame(
        {
            "animal_id": m["Animal ID"],
            "intake_time": m["intake_time"],
            "end_time": end,
            "outcome_type": m["Outcome Type"].fillna("In Care"),
            "animal_type": m["Animal Type"],
            "intake_type": m["Intake Type"],
            "intake_condition": m["Intake Condition"],
            "sex_upon_intake": m["Sex upon Intake"].fillna("Unknown"),
            "age_days": age_to_days(m["Age upon Intake"]),
            "breed": m["Breed"],
            "color": m["Color"],
            "visit_no": m["visit_no"],
        }
    )
    out["duration_days"] = (out["end_time"] - out["intake_time"]).dt.total_seconds() / 86400
    out = out[out["duration_days"] >= 0]
    out["duration_days"] = out["duration_days"].clip(lower=1 / 24)  # 최소 1시간
    # 사건 = 입양. 그 외 종료(이관, 반환, 안락사 등)와 보호 중은 검열로 다룬다.
    out["adopted"] = out["outcome_type"].isin(["Adoption", "Rto-Adopt"]).astype(int)
    return out.sort_values("intake_time").reset_index(drop=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    dst = sys.argv[3] if len(sys.argv) > 3 else "data/episodes.csv.gz"
    df = build(sys.argv[1], sys.argv[2])
    df.to_csv(dst, index=False)
    print(f"{len(df):,}개 에피소드 저장: {dst}")
    print(df["outcome_type"].value_counts().to_string())
    print("입양 비율:", round(df["adopted"].mean(), 3))
    print("보호 기간(일) 분위수:", np.round(df["duration_days"].quantile([0.25, 0.5, 0.75, 0.95]).values, 1))
