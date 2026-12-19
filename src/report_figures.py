"""보고서용 그림(시스템 구조, 실행 화면, 평가 요약). 사용법: python src/report_figures.py
먼저 run_experiments.py kr, extra_experiments.py kr을 실행해 results/kr/을 만들어 두어야 한다."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
import config
from predict import predict

have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = next((f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in have), "sans-serif")
plt.rcParams["axes.unicode_minus"] = False
cfg, OUT = config.CONFIGS["kr"], "results/report"
os.makedirs(OUT, exist_ok=True)
BLUE, RED, GRAY, GREEN, AMBER = "#1f6feb", "#d1242f", "#6e7781", "#1a7f37", "#bf8700"

# ---------------------------------------------------------------- 1. 시스템 구조
fig, ax = plt.subplots(figsize=(10, 2.9))
ax.set(xlim=(0, 100), ylim=(0, 30)); ax.axis("off")
boxes = [(1, "입력", "공공데이터 공고 기록\n(접수일, 수정일, 상태,\n종·품종·나이·체중·지역)", "#eef2f7"),
         (21, "전처리", "일괄 갱신 기록 제외\n기간 = 접수일~수정일\n입양=사건, 그 외=검열", "#eef2f7"),
         (41, "특징", "접수 시점 정보만 사용\n0/1 특징 62개\n(결과가 드러나는 글 제외)", "#eef2f7"),
         (61, "학습", "Cox 비례위험 모형\n검열 반영 부분우도\nL-BFGS, L2 정규화", "#dbe9ff"),
         (81, "출력", "30·90일 내 입양 확률\n오래 남을 위험 순위\n조건 필터 후 정렬", "#e6f4ea")]
for x, title, body, col in boxes:
    ax.add_patch(FancyBboxPatch((x, 9), 17, 19, boxstyle="round,pad=0.3", fc=col, ec="#57606a", lw=1))
    ax.text(x + 8.5, 24.5, title, ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(x + 8.5, 16, body, ha="center", va="center", fontsize=8.3, linespacing=1.5)
for x in (18.6, 38.6, 58.6, 78.6):
    ax.annotate("", xy=(x + 2.2, 18.5), xytext=(x, 18.5), arrowprops=dict(arrowstyle="-|>", color="#57606a", lw=1.4))
ax.add_patch(FancyBboxPatch((1, 1), 97, 5, boxstyle="round,pad=0.3", fc="#fff8e5", ec=AMBER, lw=1))
ax.text(49.5, 3.5, "평가: 기준 시점 이후 결과를 가리고 학습 → 이후 접수된 동물로 검증 (비교모델: 검열을 무시한 회귀, 평균 곡선 등)",
        ha="center", va="center", fontsize=8.3)
ax.annotate("", xy=(69.5, 9), xytext=(69.5, 6.3), arrowprops=dict(arrowstyle="<|-|>", color=AMBER, lw=1.2))
fig.savefig(f"{OUT}/fig_system.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 2. 실행 화면
def screen(df, command, path, note):
    cols = list(df.columns)
    head = ["관리번호", "종", "품종", "나이", "체중(kg)", "지역", "30일내 입양", "90일내 입양", "예상 중앙값(일)"]
    xs = [0.01, 0.19, 0.26, 0.40, 0.47, 0.57, 0.72, 0.83, 0.93]
    n = len(df)
    fig, ax = plt.subplots(figsize=(10, 0.27 * (n + 4.2)))
    fig.patch.set_facecolor("#0d1117"); ax.set_facecolor("#0d1117"); ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(0, n + 4.2))
    ax.text(0.01, n + 3.4, "$ " + command, color="#7ee787", fontsize=9.5, va="center")
    ax.text(0.01, n + 2.3, note, color="#8b949e", fontsize=8.5, va="center")
    for x, h in zip(xs, head):
        ax.text(x, n + 1.1, h, color="#79c0ff", fontsize=8.8, va="center", fontweight="bold")
    for i, (_, r) in enumerate(df.iterrows()):
        vals = [str(r[cols[0]]), r[cols[1]], r[cols[2]], f"{int(r[cols[3]])}세", "-" if pd.isna(r[cols[4]]) else f"{r[cols[4]]:g}",
                r[cols[5]], f"{r['30일내 입양']:.2f}", f"{r['90일내 입양']:.2f}", r["예상 중앙값(일)"]]
        color = "#ffa198" if r["30일내 입양"] < 0.15 else "#e6edf3"
        for x, v in zip(xs, vals):
            ax.text(x, n - i, v, color=color, fontsize=8.8, va="center")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor()); plt.close(fig)

samples = pd.read_csv(cfg["samples"])
note = "오래 남을 위험이 큰 순서 (확률은 '다른 사유로 먼저 나가지 않는다면' 기준)"
screen(predict(cfg, samples).head(6), "python src/predict.py kr", f"{OUT}/fig_usage1.png", note)
sub = samples[(samples["animal_type"] == "개") & (samples["sido"].isin(["경상남도"]))]
screen(predict(cfg, sub), "python src/predict.py kr data/test_samples_kr.csv --filter animal_type=개 sido=경상남도", f"{OUT}/fig_usage2.png", note)

# ---------------------------------------------------------------- 3. 평가 요약
L = pd.read_csv("results/kr/learning_curve.csv")
H = pd.read_csv("results/kr/h1_censoring.csv")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
g = L[L["mode"] == "random"].groupby(["model", "n"])[["train_c", "c_index"]].agg(["mean", "std"]).fillna(0)
for name, lab, col in (("Cox", "Cox", BLUE), ("회귀(검열 버림)", "회귀(검열 버림)", RED)):
    s = g.loc[name]
    ax[0].errorbar(s.index, s[("c_index", "mean")], yerr=s[("c_index", "std")], marker="o", ms=4, color=col, label=f"{lab}: 테스트", capsize=2)
    ax[0].plot(s.index, s[("train_c", "mean")], marker="o", ms=3, ls="--", color=col, alpha=0.55, label=f"{lab}: 학습")
ax[0].set(xscale="log", xlabel="학습 건수 (기준 시점 이전에서 무작위 추출)", ylabel="C-index", title="(a) 학습 데이터 크기에 따른 변화")
ax[0].legend(fontsize=7.5)
labels = list(dict.fromkeys(H["window"]))
for key, lab, col, mk in (("Cox (검열 반영)", "Cox (검열 반영)", BLUE, "o"), ("회귀-버림 (입양 확인만)", "회귀 (검열 버림)", RED, "s"),
                          ("Cox oracle (숨긴 결과 사용)", "Cox oracle (가린 결과 사용)", GREEN, "d")):
    s = H[H["model"] == key].set_index("window").loc[labels]
    ax[1].errorbar(labels, s["c_index"], yerr=s["c_sd"], marker=mk, ms=4, color=col, label=lab, capsize=2)
ax[1].set(xlabel="학습 기간 (기준 시점 직전)", ylabel="테스트 C-index", title="(b) 학습 기간별 검열 처리 효과")
ax[1].legend(fontsize=7.5)

df = config.load(cfg)
from models import KaplanMeier
from predict import load
fz, cox = load(cfg)
test = df[(df["intake_time"] >= cfg["T0"]) & (df["intake_time"] < cfg["test_end"])]
risk = cox.risk(fz.transform(test))
grp = np.digitize(risk, np.quantile(risk, [1 / 3, 2 / 3]))
grid = np.arange(1, 181, dtype=float)
for k, (lab, col) in enumerate([("느릴 것으로 예측", RED), ("중간", AMBER), ("빠를 것으로 예측", GREEN)]):
    km = KaplanMeier().fit(test["duration_days"].to_numpy()[grp == k], test["adopted"].to_numpy()[grp == k])
    ax[2].step(grid, km.survival(grid), color=col, label=lab)
ax[2].axvline(10, color=GRAY, ls=":", lw=1); ax[2].text(11, 0.33, "공고 10일", fontsize=7.5, color=GRAY)
ax[2].set(xlabel="접수 후 경과 일수", ylabel="아직 입양되지 않았을 확률", title="(c) 예측 집단별 실제 곡선 (테스트)", ylim=(0.15, 1.01))
ax[2].legend(fontsize=7.5)
for a in ax:
    a.grid(alpha=0.25); a.title.set_fontsize(10)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_eval.png", dpi=200); plt.close(fig)
print("저장:", OUT)
