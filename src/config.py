"""데이터셋별 설정. 모든 실험 스크립트는 첫 인자로 'kr'(국내, 기본) 또는 'austin'을 받는다."""
import pandas as pd

from features import Featurizer
from features_kr import FeaturizerKR

CONFIGS = {
    "kr": dict(
        name="kr", path="data/episodes_kr.csv.gz", featurizer=FeaturizerKR, out="results/kr",
        T0=pd.Timestamp("2025-01-01"), test_end=pd.Timestamp("2025-07-01"),
        windows=[30, 60, 90, 180, 365, None],
        sizes=[300, 1000, 3000, 10000, 30000, 50000, 100000, None],
        ablation=[["basic"], ["basic", "body"], ["basic", "body", "season"], ["basic", "body", "season", "breed"],
                  ["basic", "body", "season", "breed", "color"],
                  ["basic", "body", "season", "breed", "color", "region"],
                  ["basic", "body", "season", "breed", "color", "region", "text"]],
        robust_T0=["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01", "2025-01-01", "2025-04-01"], robust_test_days=180,
        show=["animal_id", "animal_type", "breed", "age_years", "weight_kg", "sido"],
        samples="data/test_samples_kr.csv",
    ),
    "austin": dict(
        name="austin", path="data/episodes.csv.gz", featurizer=Featurizer, out="results/austin",
        T0=pd.Timestamp("2023-01-01"), test_end=pd.Timestamp("2024-07-01"),
        windows=[30, 60, 90, 180, 365, 730, None],
        sizes=[300, 1000, 3000, 10000, 30000, 100000, None],
        ablation=[["basic"], ["basic", "intake"], ["basic", "intake", "season"], ["basic", "intake", "season", "breed"],
                  ["basic", "intake", "season", "breed", "color"]],
        robust_T0=["2017-01-01", "2019-01-01", "2021-07-01", "2022-01-01", "2023-01-01", "2023-07-01"], robust_test_days=365,
        show=["animal_id", "animal_type", "breed", "age_days", "intake_type", "intake_condition"],
        samples="data/test_samples.csv",
    ),
}


def get(argv):
    name = argv[1] if len(argv) > 1 and argv[1] in CONFIGS else "kr"
    return CONFIGS[name]


def load(cfg):
    return pd.read_csv(cfg["path"], parse_dates=["intake_time", "end_time"])
