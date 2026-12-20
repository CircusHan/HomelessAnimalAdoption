"""저장된 Cox 모형으로 새 동물의 입양 전망을 예측한다.

사용법: python src/predict.py [kr|austin] [CSV 경로] [--filter 열=값 ...]
예:     python src/predict.py kr
        python src/predict.py kr data/test_samples_kr.csv --filter animal_type=개 sido=경기도

조건(--filter)에 맞는 동물의 입양 원인별 상대 점수를 정렬한다. 실제 보호 기간이나 입양 CIF가 아니다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config
from models import CoxPH


def load(cfg):
    z = np.load(f"{cfg['out']}/cox_model.npz", allow_pickle=False)
    fz = cfg["featurizer"].from_state(json.loads(str(z["meta"])))
    assert fz.names_for(None) == list(z["names"]), "특징 순서가 저장된 모델과 다릅니다."
    cox = CoxPH()
    cox.w, cox.times, cox.H0 = z["w"], z["times"], z["H0"]
    return fz, cox


def predict(cfg, df):
    fz, cox = load(cfg)
    X = fz.transform(df)
    out = df[cfg["show"]].copy()
    out["입양 원인별 상대 점수"] = cox.risk(X)
    out["참고 순서"] = out["입양 원인별 상대 점수"].rank(method="min").astype(int)
    return out.sort_values("입양 원인별 상대 점수")


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg = config.get(sys.argv)
    if args and args[0] in config.CONFIGS:
        args = args[1:]
    filters = args[args.index("--filter") + 1:] if "--filter" in args else []
    files = args[: args.index("--filter")] if "--filter" in args else args
    df = pd.read_csv(files[0] if files else cfg["samples"])
    for f in filters:
        col, val = f.split("=", 1)
        df = df[df[col].astype(str) == val]
    if df.empty:
        sys.exit("조건에 맞는 동물이 없습니다.")
    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    print("입양 원인별 상대 점수 순서 (실제 입양 확률·보호 기간 예측이 아닙니다):")
    print(predict(cfg, df).to_string(index=False))
