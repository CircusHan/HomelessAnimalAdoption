"""가설 검증 실험. 사용법: python src/run_experiments.py [kr|austin]

'현재'를 T0로 두고 T0 이전 입소만으로 학습한다. T0 시점에 아직 보호소에 있는 동물은 결과를
모르는 것으로 가린다(인위적 검열). T0 이후 입소한 동물(테스트)에 대해 예측하고 실제 결과와 비교한다.

가설 1  검열을 반영한 Cox가 검열을 무시한 회귀보다 정확하다 (학습 기간을 바꿔 가며 비교,
        숨겨 둔 실제 결과로 학습한 Cox(oracle)도 함께 낸다).
가설 2  특징을 쓰면 평균 곡선(Kaplan-Meier)보다 순위를 잘 맞힌다.
가설 3  특징 묶음을 추가할수록 순위 정확도가 오른다.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import config
from models import (CoxPH, KaplanMeier, NaiveLogLinear, binned_nll, c_index,
                    median_from_curve)

GRID = np.arange(1, 181, dtype=float)          # 1~180일


def censor_at(df, now):
    """now 시점의 시야로 본 데이터: 아직 안 끝난 에피소드는 검열로 바꾼다."""
    d = df.copy()
    hidden = d["end_time"] > now
    d.loc[hidden, "duration_days"] = (now - d.loc[hidden, "intake_time"]).dt.total_seconds() / 86400
    d.loc[hidden, "adopted"] = 0
    d["hidden"] = hidden
    return d[d["duration_days"] > 0]


def main(cfg):
    df, T0, out = config.load(cfg), cfg["T0"], cfg["out"]
    os.makedirs(out, exist_ok=True)
    test = df[(df["intake_time"] >= T0) & (df["intake_time"] < cfg["test_end"])].reset_index(drop=True)
    t_te, e_te = test["duration_days"].to_numpy(), test["adopted"].to_numpy()
    km_te = KaplanMeier().fit(t_te, e_te)
    km_S = km_te.survival(GRID)
    print(f"[{cfg['name']}] 테스트: {len(test):,}건 (입양 {e_te.mean():.1%}), 실제 중앙값 {km_te.median():.1f}일\n")

    rows, keep = [], None
    for W in cfg["windows"]:
        past = df[df["intake_time"] < T0]
        if W is not None:
            past = past[past["intake_time"] >= T0 - pd.Timedelta(days=W)]
        seen = censor_at(past, T0)                      # T0 시점에 실제로 알 수 있는 것
        fz = cfg["featurizer"]().fit(seen)
        Xtr, Xte = fz.transform(seen), fz.transform(test)
        t, e = seen["duration_days"].to_numpy(), seen["adopted"].to_numpy()
        fill = (e == 1) | seen["hidden"].to_numpy()     # '채움': T0에 보호 중인 개체의 현재 기간을 입양 기간으로
        models = {
            "Cox (검열 반영)": CoxPH().fit(Xtr, t, e),
            "회귀-버림 (입양 확인만)": NaiveLogLinear("drop").fit(Xtr, t, e),
            "회귀-채움 (보호 중=현재 기간)": NaiveLogLinear("fill").fit(Xtr[fill], t[fill], np.ones(fill.sum())),
            "Cox oracle (숨긴 결과 사용)": CoxPH().fit(fz.transform(past), past["duration_days"].to_numpy(), past["adopted"].to_numpy()),
        }
        label = "전체" if W is None else f"{W}일"
        info = dict(window=label, n_train=len(seen), n_adopted=int(e.sum()), in_care_at_T0=int(seen["hidden"].sum()))
        print(f"[학습 기간 {label}] {len(seen):,}건, 입양 확인 {int(e.sum()):,}, T0에 보호 중 {info['in_care_at_T0']:,}")
        long_enough = (W or 9999) >= 180

        def record(name, surv_fn, ci, sd):
            S = surv_fn(GRID).mean(0)
            r = dict(info, model=name, c_index=ci, c_sd=sd, nll30=binned_nll(surv_fn, t_te, e_te, 30),
                     nll180=binned_nll(surv_fn, t_te, e_te, 180) if long_enough else np.nan,
                     pred_median=median_from_curve(GRID, S), S30=float(S[29]), S90=float(S[89]))
            rows.append(r)
            print(f"  {name:<28} C-index {ci:.3f}±{sd:.3f}  NLL(30일) {r['nll30']:.3f}  NLL(180일) {r['nll180']:.3f}  "
                  f"예측 중앙값 {r['pred_median']:>5.0f}일  P(30일 미입양) {r['S30']:.2f}")

        for name, m in models.items():
            record(name, lambda g, m=m: m.survival(Xte, g), *c_index(m.risk(Xte), t_te, e_te))
        km_tr = KaplanMeier().fit(t, e)
        record("Kaplan-Meier (특징 없음)", lambda g: np.tile(km_tr.survival(g), (len(t_te), 1)), 0.5, 0.0)
        if W == 365:
            keep = dict(fz=fz, cox=models["Cox (검열 반영)"], naive=models["회귀-버림 (입양 확인만)"], seen=seen, Xte=Xte)
    print(f"  (실제 테스트) 중앙값 {km_te.median():.0f}일, P(30일 미입양) {km_S[29]:.2f}\n")
    pd.DataFrame(rows).to_csv(f"{out}/h1_censoring.csv", index=False)

    # ---- 가설 3: 특징 묶음 (학습 기간 365일)
    fz, seen = keep["fz"], keep["seen"]
    t, e = seen["duration_days"].to_numpy(), seen["adopted"].to_numpy()
    abl = []
    print("[가설 3] 특징 묶음별 C-index (학습 기간 365일)")
    for groups in cfg["ablation"]:
        m = CoxPH().fit(fz.transform(seen, groups), t, e)
        ci, sd = c_index(m.risk(fz.transform(test, groups)), t_te, e_te)
        abl.append(dict(groups="+".join(groups), n_features=len(fz.names_for(groups)), c_index=ci, c_sd=sd))
        print(f"  {abl[-1]['groups']:<44} 특징 {abl[-1]['n_features']:>2}개  C-index {ci:.3f}±{sd:.3f}")
    pd.DataFrame(abl).to_csv(f"{out}/h3_ablation.csv", index=False)

    # ---- 주 모델 저장, 계수, 위험 집단별 실제 곡선
    cox, names = keep["cox"], fz.names_for(None)
    coef = pd.DataFrame({"feature": names, "coef": cox.w, "hazard_ratio": np.exp(cox.w)})
    coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).to_csv(f"{out}/coefficients.csv", index=False)
    np.savez(f"{out}/cox_model.npz", w=cox.w, times=cox.times, H0=cox.H0, names=np.array(names), meta=json.dumps(fz.state()))

    risk = cox.risk(keep["Xte"])
    grp = np.digitize(risk, np.quantile(risk, [1 / 3, 2 / 3]))     # 0 = 입양이 가장 느릴 것으로 예측
    print("\n[위험 집단별 실제 결과] 예측 점수로 테스트를 3등분")
    stats = []
    for g, name in enumerate(["느림 예측", "중간 예측", "빠름 예측"]):
        km = KaplanMeier().fit(t_te[grp == g], e_te[grp == g])
        stats.append(dict(group=name, n=int((grp == g).sum()), adopted_rate=float(e_te[grp == g].mean()),
                          actual_median=float(km.median()), actual_S30=float(km.survival(np.array([30.0]))[0]),
                          actual_S90=float(km.survival(np.array([90.0]))[0])))
        s = stats[-1]
        print(f"  {name}: {s['n']:,}건, 실제 입양 비율 {s['adopted_rate']:.2f}, 실제 중앙값 {s['actual_median']:.0f}일, "
              f"P(30일 미입양) {s['actual_S30']:.2f}, P(90일 미입양) {s['actual_S90']:.2f}")
    pd.DataFrame(stats).to_csv(f"{out}/risk_groups.csv", index=False)

    make_figures(rows, km_S, t_te, e_te, grp, keep, out)
    drop = [c for c in ("end_time", "outcome_type", "duration_days", "adopted") if c in test.columns]
    test.sample(20, random_state=0).drop(columns=drop).to_csv(cfg["samples"], index=False)
    print(f"\n저장: {out}/, {cfg['samples']}")


def make_figures(rows, km_S, t_te, e_te, grp, keep, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = pd.DataFrame(rows)
    order = [("Cox (검열 반영)", "Cox (censoring-aware)", "#1f6feb", "o"),
             ("회귀-버림 (입양 확인만)", "Regression, censored dropped", "#d1242f", "s"),
             ("회귀-채움 (보호 중=현재 기간)", "Regression, censored filled", "#bf8700", "^"),
             ("Kaplan-Meier (특징 없음)", "Kaplan-Meier (no features)", "#6e7781", "x"),
             ("Cox oracle (숨긴 결과 사용)", "Cox oracle (hidden outcomes)", "#1a7f37", "d")]
    labels = list(dict.fromkeys(r["window"]))
    xt = [x.replace("일", "d").replace("전체", "all") for x in labels]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for key, name, col, mk in order:
        s = r[r["model"] == key].set_index("window").loc[labels]
        ax[0].plot(xt, s["nll30"], marker=mk, color=col, label=name)
        if key != "Kaplan-Meier (특징 없음)":
            ax[1].errorbar(xt, s["c_index"], yerr=s["c_sd"], marker=mk, color=col, label=name, capsize=2)
    ax[0].set(xlabel="training window before T0", ylabel="test negative log-likelihood, 30-day horizon",
              title="Predicted distribution quality (lower is better)")
    ax[1].set(xlabel="training window before T0", ylabel="C-index on test", title="Ranking accuracy (higher is better)")
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/fig_h1_window.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].step(GRID, km_S, color="k", lw=2, label="Actual (test KM)")
    ax[0].plot(GRID, keep["cox"].survival(keep["Xte"], GRID).mean(0), color="#1f6feb", label="Cox")
    ax[0].plot(GRID, keep["naive"].survival(keep["Xte"], GRID).mean(0), color="#d1242f", label="Regression, censored dropped")
    ax[0].set(xlabel="days since intake", ylabel="P(not yet adopted)", title="Predicted vs actual curve (365-day window)")
    ax[0].legend(fontsize=8)
    for g, (name, col) in enumerate([("predicted slow", "#d1242f"), ("predicted medium", "#bf8700"), ("predicted fast", "#1a7f37")]):
        km = KaplanMeier().fit(t_te[grp == g], e_te[grp == g])
        ax[1].step(GRID, km.survival(GRID), color=col, label=name)
    ax[1].set(xlabel="days since intake", ylabel="P(not yet adopted)", title="Actual curves by predicted risk tercile")
    ax[1].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{out}/fig_curves.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main(config.get(sys.argv))
