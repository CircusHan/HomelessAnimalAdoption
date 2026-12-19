"""Cox 구현 검증: (1) 수치 미분과 기울기 비교 (2) 정답을 아는 합성 데이터에서 계수 복원
(3) lifelines가 설치되어 있으면 계수 대조. 사용법: python tests/check_cox.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from models import CoxPH, KaplanMeier, cox_loss_grad

rng = np.random.default_rng(0)
n, p = 4000, 5
X = rng.normal(size=(n, p))
w_true = np.array([0.8, -0.5, 0.0, 0.3, -1.0])
T = rng.exponential(1 / np.exp(X @ w_true)) * 10
C = rng.exponential(15, n)
t, e = np.round(np.minimum(T, C), 1) + 0.1, (T <= C).astype(float)   # 반올림으로 동률을 일부러 만든다

order = np.argsort(-t, kind="stable")
Xs, ts, es = X[order], t[order], e[order]
w0 = rng.normal(size=p) * 0.3
_, g = cox_loss_grad(w0, Xs, ts, es, 1e-3)
num = np.array([(cox_loss_grad(w0 + 1e-6 * np.eye(p)[j], Xs, ts, es, 1e-3)[0]
                 - cox_loss_grad(w0 - 1e-6 * np.eye(p)[j], Xs, ts, es, 1e-3)[0]) / 2e-6 for j in range(p)])
print("1) 기울기 최대 오차:", np.abs(g - num).max())
assert np.abs(g - num).max() < 1e-6

m = CoxPH(l2=0.0).fit(X, t, e)
print("2) 참값   :", w_true)
print("   추정값 :", np.round(m.w, 3), "(검열 비율 %.2f)" % (1 - e.mean()))
assert np.abs(m.w - w_true).max() < 0.1

# 특징이 없으면 Breslow 생존 곡선은 Kaplan-Meier와 거의 같아야 한다.
grid = np.array([1.0, 5.0, 10.0, 20.0])
m0 = CoxPH(l2=1.0).fit(np.zeros((n, 1)), t, e)
print("   exp(-H0):", np.round(m0.survival(np.zeros((1, 1)), grid)[0], 3), " KM:", np.round(KaplanMeier().fit(t, e).survival(grid), 3))

try:
    import pandas as pd
    from lifelines import CoxPHFitter
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(p)]); df["t"], df["e"] = t, e
    ll = CoxPHFitter().fit(df, "t", "e")   # lifelines 기본은 Efron 동률 처리
    print("3) lifelines:", np.round(ll.params_.values, 3), " 최대 차이:", np.abs(ll.params_.values - m.w).max().round(4))
except ImportError:
    print("3) lifelines 미설치: 대조 생략")
print("통과")

# ---- 추가 모형 검증: 기울기, 그리고 정답을 아는 로그정규 데이터에서 계수 복원
from models import CensoredAFT
y_true = X @ np.array([0.5, -0.3, 0.0, 0.2, -0.6]) + 2.0 + 0.8 * rng.normal(size=n)
T2, C2 = np.exp(y_true), rng.exponential(12, n)
t2, e2 = np.minimum(T2, C2), (T2 <= C2).astype(float)
for dist in ("lognormal", "weibull"):
    a = CensoredAFT(dist, l2=1e-3)
    th = np.r_[rng.normal(size=p) * 0.2, 1.5, -0.2]
    _, g = a._nll(th, X, np.log(t2), e2)
    num = np.array([(a._nll(th + 1e-6 * np.eye(p + 2)[j], X, np.log(t2), e2)[0]
                     - a._nll(th - 1e-6 * np.eye(p + 2)[j], X, np.log(t2), e2)[0]) / 2e-6 for j in range(p + 2)])
    assert np.abs(g - num).max() < 1e-5, dist
    print(f"4) {dist} AFT 기울기 최대 오차:", np.abs(g - num).max())
a = CensoredAFT("lognormal", l2=0.0).fit(X, t2, e2)
print("   로그정규 AFT 추정:", np.round(a.w, 3), "절편 %.2f sigma %.2f (참값 2.0, 0.8; 검열 %.2f)" % (a.b, a.sigma, 1 - e2.mean()))
assert np.abs(a.w - np.array([0.5, -0.3, 0.0, 0.2, -0.6])).max() < 0.08 and abs(a.sigma - 0.8) < 0.05
print("추가 모형 통과")
