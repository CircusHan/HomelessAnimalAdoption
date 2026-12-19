"""추가 실험. 사용법: python src/extra_experiments.py [kr|austin]

A. 후보 모델 비교 (학습 기간 365일, 90일)
B. 학습 데이터 크기에 따른 변화 (무작위 추출 / 최근 n건)
C. 정규화 강도 선택 (검증 구간)
D. 최적화 수렴 곡선
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config
from models import (CensoredAFT, CoxPH, KaplanMeier, LogisticWithin,
                    NaiveLogLinear, binned_nll, c_index)
from run_experiments import censor_at

cfg = config.get(sys.argv)
df, T0, out, FZ = config.load(cfg), cfg["T0"], cfg["out"], cfg["featurizer"]
os.makedirs(out, exist_ok=True)
test = df[(df["intake_time"] >= T0) & (df["intake_time"] < cfg["test_end"])].reset_index(drop=True)
t_te, e_te = test["duration_days"].to_numpy(), test["adopted"].to_numpy()
seen_all = censor_at(df[df["intake_time"] < T0], T0).reset_index(drop=True)


def score(m, Xte, with_dist=True):
    ci, sd = c_index(m.risk(Xte), t_te, e_te)
    res = dict(c_index=ci, c_sd=sd)
    if with_dist:
        fn = lambda g: m.survival(Xte, g)
        res.update(nll30=binned_nll(fn, t_te, e_te, 30), nll180=binned_nll(fn, t_te, e_te, 180))
    return res


# ------------------------------------------------------------ A. 후보 모델
print(f"[{cfg['name']}] [A] 후보 모델 비교")
rows = []
for W in (365, 90):
    seen = seen_all[seen_all["intake_time"] >= T0 - pd.Timedelta(days=W)]
    fz = FZ().fit(seen)
    X, Xte = fz.transform(seen), fz.transform(test)
    t, e = seen["duration_days"].to_numpy(), seen["adopted"].to_numpy()
    km = KaplanMeier().fit(t, e)
    kfn = lambda g: np.tile(km.survival(g), (len(t_te), 1))
    block = [dict(window=W, model="Kaplan-Meier", censoring="반영", c_index=0.5, c_sd=0.0,
                  nll30=binned_nll(kfn, t_te, e_te, 30), nll180=binned_nll(kfn, t_te, e_te, 180))]
    for name, cens, m, dist in [("로지스틱 회귀 (30일 내 입양)", "버림", LogisticWithin(), False),
                                ("로그정규 회귀 (검열 버림)", "버림", NaiveLogLinear("drop"), True),
                                ("로그정규 AFT (검열 반영)", "반영", CensoredAFT("lognormal"), True),
                                ("Weibull AFT (검열 반영)", "반영", CensoredAFT("weibull"), True),
                                ("Cox 비례위험 (검열 반영)", "반영", CoxPH(), True)]:
        m.fit(X, t, e)
        block.append(dict(window=W, model=name, censoring=cens, **score(m, Xte, dist)))
    if W == 90:   # 180일 구간은 90일 창으로 평가할 수 없다
        for r in block:
            r["nll180"] = np.nan
    rows += block
A = pd.DataFrame(rows)
A.to_csv(f"{out}/candidates.csv", index=False)
print(A.round(3).to_string(index=False))

# ------------------------------------------------------------ B. 학습 데이터 크기
print("\n[B] 학습 데이터 크기")
rows = []
for n in [s or len(seen_all) for s in cfg["sizes"]]:
    for mode in ("random", "recent"):
        for seed in (range(3) if (mode == "random" and n < len(seen_all)) else [0]):
            sub = seen_all.sample(n, random_state=seed) if mode == "random" else seen_all.sort_values("intake_time").tail(n)
            fz = FZ().fit(sub)
            X, Xte = fz.transform(sub), fz.transform(test)
            t, e = sub["duration_days"].to_numpy(), sub["adopted"].to_numpy()
            for name, m in (("Cox", CoxPH()), ("회귀(검열 버림)", NaiveLogLinear("drop"))):
                m.fit(X, t, e)
                rows.append(dict(n=n, mode=mode, seed=seed, model=name,
                                 train_c=c_index(m.risk(X), t, e, max_n=5000, n_rep=1)[0], **score(m, Xte)))
B = pd.DataFrame(rows)
B.to_csv(f"{out}/learning_curve.csv", index=False)
print(B.groupby(["mode", "model", "n"])[["train_c", "c_index", "nll30"]].mean().round(3).to_string())

# ------------------------------------------------------------ C. 정규화 강도
Tv = T0 - pd.Timedelta(days=365)
print(f"\n[C] 정규화 강도 (학습: {Tv.date()} 이전 1년을 그 시점 시야로, 검증: 이후 1년 입소를 T0 시야로)")
tr = censor_at(df[(df["intake_time"] < Tv) & (df["intake_time"] >= Tv - pd.Timedelta(days=365))], Tv)
va = censor_at(df[(df["intake_time"] >= Tv) & (df["intake_time"] < T0)], T0)   # T0 이후 정보는 쓰지 않는다
fz = FZ().fit(tr)
X, Xv = fz.transform(tr), fz.transform(va)
tv, ev = va["duration_days"].to_numpy(), va["adopted"].to_numpy()
rows = []
for l2 in (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
    m = CoxPH(l2=l2).fit(X, tr["duration_days"].to_numpy(), tr["adopted"].to_numpy())
    rows.append(dict(l2=l2, val_c=c_index(m.risk(Xv), tv, ev)[0],
                     val_nll30=binned_nll(lambda g: m.survival(Xv, g), tv, ev, 30), w_norm=float(np.linalg.norm(m.w))))
C = pd.DataFrame(rows)
C.to_csv(f"{out}/l2_selection.csv", index=False)
print(C.round(4).to_string(index=False))

# ------------------------------------------------------------ D. 수렴 곡선 + 그림
seen = seen_all[seen_all["intake_time"] >= T0 - pd.Timedelta(days=365)]
fz = FZ().fit(seen)
m = CoxPH().fit(fz.transform(seen), seen["duration_days"].to_numpy(), seen["adopted"].to_numpy())
pd.DataFrame({"iteration": np.arange(1, len(m.history) + 1), "loss": m.history}).to_csv(f"{out}/convergence.csv", index=False)
print(f"\n[D] L-BFGS 반복 {len(m.history)}회, 손실 {m.history[0]:.4f} -> {m.history[-1]:.4f}, 수렴 {m.converged}")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
g = B[B["mode"] == "random"].groupby(["model", "n"])[["train_c", "c_index", "nll30"]].agg(["mean", "std"]).fillna(0)
for name, lab, col in (("Cox", "Cox", "#1f6feb"), ("회귀(검열 버림)", "Regression, censored dropped", "#d1242f")):
    s = g.loc[name]
    ax[0].errorbar(s.index, s[("c_index", "mean")], yerr=s[("c_index", "std")], marker="o", color=col, label=f"{lab}: test", capsize=2)
    ax[0].plot(s.index, s[("train_c", "mean")], marker="o", ls="--", color=col, alpha=0.6, label=f"{lab}: train")
    ax[1].errorbar(s.index, s[("nll30", "mean")], yerr=s[("nll30", "std")], marker="o", color=col, label=lab, capsize=2)
ax[0].set(xscale="log", xlabel="training episodes (random sample before T0)", ylabel="C-index", title="Learning curve: ranking accuracy")
ax[1].set(xscale="log", xlabel="training episodes (random sample before T0)", ylabel="test NLL, 30-day horizon", title="Learning curve: distribution quality")
ax[0].legend(fontsize=8); ax[1].legend(fontsize=8)
for mode, lab, ls in (("random", "random sample", "-"), ("recent", "most recent n", "--")):
    s = B[(B["mode"] == mode) & (B["model"] == "Cox")].groupby("n")["c_index"].mean()
    ax[2].plot(s.index, s.values, marker="o", ls=ls, color="#1f6feb", label=f"Cox, {lab}")
ax[2].set(xscale="log", xlabel="training episodes", ylabel="test C-index", title="Random sample vs most recent data")
ax[2].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/fig_learning_curve.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(np.arange(1, len(m.history) + 1), m.history, color="#1f6feb")
ax[0].set(xlabel="L-BFGS iteration", ylabel="training loss (neg. partial log-lik. + L2)", title="Optimization convergence")
ax[1].plot(range(len(C)), C["val_nll30"], marker="o", color="#1f6feb")
ax[1].set_xticks(range(len(C))); ax[1].set_xticklabels([str(v) for v in C["l2"]])
ax[1].set(xlabel="L2 strength", ylabel="validation NLL, 30-day horizon", title="Regularization selection")
fig.tight_layout(); fig.savefig(f"{out}/fig_training.png", dpi=150); plt.close(fig)
print(f"저장: {out}/")
