"""저장된 Cox 모형으로 새 동물의 입양 전망을 예측한다.

사용법: python src/predict.py [kr|austin] [CSV 경로] [--filter 열=값 ...]
예:     python src/predict.py kr
        python src/predict.py kr data/test_samples_kr.csv --filter animal_type=개 sido=경기도

조건(--filter)에 맞는 동물만 남긴 뒤, 오래 남을 위험이 큰 순서로 정렬해 보여 준다.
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
    S = cox.survival(X, np.array([30.0, 90.0]))
    full = cox.survival(X, np.arange(1, 366, dtype=float))
    out = df[cfg["show"]].copy()
    out["30일내 입양"], out["90일내 입양"] = (1 - S).round(2).T
    out["예상 중앙값(일)"] = [str(int(np.argmax(s <= 0.5)) + 1) if (s <= 0.5).any() else "365 초과" for s in full]
    return out.sort_values("30일내 입양")      # 입양 확률이 낮은(오래 남을) 동물이 위로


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
    print("오래 남을 위험이 큰 순서 (확률은 '다른 사유로 먼저 나가지 않는다면' 기준):")
    print(predict(cfg, df).to_string(index=False))
