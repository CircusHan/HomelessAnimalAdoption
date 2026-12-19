"""기준 시점(T0)을 바꿔도 결론이 유지되는지 확인. 사용법: python src/robustness.py [kr|austin]"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config
from models import CoxPH, NaiveLogLinear, binned_nll, c_index
from run_experiments import censor_at

cfg = config.get(sys.argv)
df = config.load(cfg)
rows = []
for T0 in pd.to_datetime(cfg["robust_T0"]):
    test = df[(df["intake_time"] >= T0) & (df["intake_time"] < T0 + pd.Timedelta(days=cfg["robust_test_days"]))]
    t_te, e_te = test["duration_days"].to_numpy(), test["adopted"].to_numpy()
    for W in (90, 365):
        past = df[(df["intake_time"] < T0) & (df["intake_time"] >= T0 - pd.Timedelta(days=W))]
        seen = censor_at(past, T0)
        fz = cfg["featurizer"]().fit(seen)
        X, Xte = fz.transform(seen), fz.transform(test)
        t, e = seen["duration_days"].to_numpy(), seen["adopted"].to_numpy()
        for name, m in (("Cox", CoxPH().fit(X, t, e)), ("회귀-버림", NaiveLogLinear("drop").fit(X, t, e))):
            rows.append(dict(T0=str(T0.date()), window=W, model=name, n_train=len(seen),
                             c_index=c_index(m.risk(Xte), t_te, e_te)[0],
                             nll30=binned_nll(lambda g: m.survival(Xte, g), t_te, e_te, 30)))
r = pd.DataFrame(rows)
print(r.pivot_table(index=["window", "T0"], columns="model", values=["c_index", "nll30"]).round(3).to_string())
d = r.pivot_table(index=["window", "T0"], columns="model", values="c_index")
print("\nC-index 차이(Cox - 회귀):\n", (d["Cox"] - d["회귀-버림"]).groupby("window").agg(["mean", "min", "max"]).round(3).to_string())
n = r.pivot_table(index=["window", "T0"], columns="model", values="nll30")
print("NLL에서 Cox가 나은 횟수:\n", (n["Cox"] < n["회귀-버림"]).groupby("window").sum().to_string())
r.to_csv(f"{cfg['out']}/robustness_T0.csv", index=False)
