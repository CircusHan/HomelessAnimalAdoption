"""주 모델(Cox 비례위험)과 비교모델, 평가 함수. numpy로 직접 구현한다.

표기: t = 관찰된 기간(일), e = 1이면 해당 원인 사건, 0이면 해당 원인의 위험 집합에서 이탈.
경쟁 사건을 0으로 코딩한 원인별 Cox는 유효한 위험률 모형일 수 있지만,
1-S는 실제 입양 누적발생확률(CIF)이 아니다. CIF 통합은 research/competing.py에 있다.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


# ---------------------------------------------------------------- Cox 모형
def cox_loss_grad(w, X, t, e, l2):
    """음의 부분 로그우도(Breslow 동률 처리)와 기울기. X, t, e는 t 내림차순 정렬 상태."""
    eta = X @ w
    m = eta.max()
    r = np.exp(eta - m)
    csum = np.cumsum(r)                 # 위험 집합 합: 자신보다 기간이 길거나 같은 개체
    cX = np.cumsum(r[:, None] * X, 0)
    # 기간이 같은 개체는 같은 위험 집합을 공유한다: 동률 묶음의 마지막 위치 값을 쓴다.
    last = np.r_[np.nonzero(np.diff(t))[0], len(t) - 1]
    idx = last[np.searchsorted(last, np.arange(len(t)))]
    S0, S1 = csum[idx], cX[idx]
    n_ev = max(e.sum(), 1.0)
    loss = -(e * (eta - m - np.log(S0))).sum() / n_ev + 0.5 * l2 * w @ w
    grad = -(e[:, None] * (X - S1 / S0[:, None])).sum(0) / n_ev + l2 * w
    return loss, grad


class CoxPH:
    """h(t|x) = h0(t) exp(w·x). 계수는 부분우도 최대화, 기준 위험은 Breslow 추정."""

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2

    def fit(self, X, t, e):
        order = np.argsort(-t, kind="stable")
        Xs, ts, es = X[order], t[order], e[order].astype(float)
        self.history = []                            # 반복마다의 손실(학습 곡선용)
        res = minimize(cox_loss_grad, np.zeros(X.shape[1]), args=(Xs, ts, es, self.l2),
                       jac=True, method="L-BFGS-B", options={"maxiter": 500},
                       callback=lambda w: self.history.append(cox_loss_grad(w, Xs, ts, es, self.l2)[0]))
        self.w, self.converged = res.x, res.success
        # Breslow 기준 누적위험 H0(t) = sum_{사건 시점 <= t} d_j / sum_{위험 집합} exp(eta)
        r = np.exp(Xs @ self.w)
        csum = np.cumsum(r)
        last = np.r_[np.nonzero(np.diff(ts))[0], len(ts) - 1]
        times = ts[last][::-1]                      # 오름차순 고유 시점
        risk = csum[last][::-1]
        d = np.add.reduceat(es, np.r_[0, last[:-1] + 1])[::-1]
        self.times, self.H0 = times, np.cumsum(d / risk)
        return self

    def risk(self, X):
        """클수록 빨리 입양된다."""
        return X @ self.w

    def survival(self, X, grid):
        """exp(-H_adoption): 원인별 net survival. 경쟁 사건이 있으면 실제 미입양/보호중 확률이 아니다."""
        k = np.searchsorted(self.times, grid, side="right") - 1
        H = np.where(k >= 0, self.H0[np.clip(k, 0, None)], 0.0)
        return np.exp(-np.exp(self.risk(X))[:, None] * H[None, :])


# ---------------------------------------------------------------- 비교모델
class KaplanMeier:
    """특징을 쓰지 않는 평균 생존 곡선."""

    def fit(self, t, e):
        order = np.argsort(t, kind="stable")
        ts, es = t[order], e[order].astype(float)
        first = np.r_[0, np.nonzero(np.diff(ts))[0] + 1]
        d = np.add.reduceat(es, first)
        at_risk = len(ts) - first
        self.times, self.S = ts[first], np.cumprod(1 - d / at_risk)
        return self

    def survival(self, grid):
        k = np.searchsorted(self.times, grid, side="right") - 1
        return np.where(k >= 0, self.S[np.clip(k, 0, None)], 1.0)

    def median(self):
        below = np.nonzero(self.S <= 0.5)[0]
        return self.times[below[0]] if len(below) else np.inf


class NaiveLogLinear:
    """검열을 무시하는 일반 회귀: log(기간) = w·x + b + 잡음(정규분포).

    mode="drop": 입양이 확인된 개체만 학습(검열된 개체는 버림).
    mode="fill": 검열된 개체의 '현재까지 기간'을 입양 기간인 것처럼 채워서 학습.
    """

    def __init__(self, mode: str = "drop", l2: float = 1e-3):
        self.mode, self.l2 = mode, l2

    def fit(self, X, t, e):
        if self.mode == "drop":
            X, t = X[e == 1], t[e == 1]
        A = np.column_stack([X, np.ones(len(X))])
        reg = self.l2 * len(X) * np.eye(A.shape[1])
        reg[-1, -1] = 0
        y = np.log(t)
        self.w = np.linalg.lstsq(A.T @ A + reg, A.T @ y, rcond=None)[0]   # 표본이 아주 작아도 풀리도록
        self.sigma = float(np.std(y - A @ self.w))
        return self

    def mu(self, X):
        return X @ self.w[:-1] + self.w[-1]

    def risk(self, X):
        return -self.mu(X)

    def survival(self, X, grid):
        z = (np.log(np.maximum(grid, 1e-9))[None, :] - self.mu(X)[:, None]) / self.sigma
        return 1 - norm.cdf(z)


class CensoredAFT:
    """검열을 반영하는 모수적 생존 모형: log T = w·x + b + sigma * 잡음.

    dist="lognormal": 잡음이 정규분포. NaiveLogLinear와 분포 가정이 같고 검열 처리만 다르다.
    dist="weibull":   잡음이 최소값 Gumbel 분포(= Weibull 기간 분포).
    입양이면 밀도, 검열이면 '그 시점까지 미입양' 확률을 우도에 넣는다.
    """

    def __init__(self, dist: str = "lognormal", l2: float = 1e-3):
        self.dist, self.l2 = dist, l2

    def _nll(self, theta, X, y, e):
        w, b, ls = theta[:-2], theta[-2], theta[-1]
        sigma = np.exp(ls)
        z = np.clip((y - X @ w - b) / sigma, -30, 30)
        if self.dist == "lognormal":
            lam = np.exp(norm.logpdf(z) - norm.logsf(z))            # 위험률 phi/S
            ll = np.where(e == 1, norm.logpdf(z) - ls, norm.logsf(z))
            dmu = np.where(e == 1, z, lam) / sigma
            dls = np.where(e == 1, z * z - 1, z * lam)
        else:
            ez = np.exp(z)
            ll = np.where(e == 1, z - ez - ls, -ez)
            dmu = np.where(e == 1, ez - 1, ez) / sigma
            dls = np.where(e == 1, z * (ez - 1) - 1, z * ez)
        n = len(y)
        loss = -ll.mean() + 0.5 * self.l2 * w @ w
        grad = np.r_[-(X.T @ dmu) / n + self.l2 * w, -dmu.mean(), -dls.mean()]
        return loss, grad

    def fit(self, X, t, e):
        y = np.log(t)
        theta0 = np.r_[np.zeros(X.shape[1]), y.mean(), np.log(y.std() + 1e-6)]
        res = minimize(self._nll, theta0, args=(X, y, e.astype(float)), jac=True,
                       method="L-BFGS-B", options={"maxiter": 1000})
        self.w, self.b, self.sigma, self.converged = res.x[:-2], res.x[-2], float(np.exp(res.x[-1])), res.success
        return self

    def mu(self, X):
        return X @ self.w + self.b

    def risk(self, X):
        return -self.mu(X)

    def survival(self, X, grid):
        z = (np.log(np.maximum(grid, 1e-9))[None, :] - self.mu(X)[:, None]) / self.sigma
        return norm.sf(z) if self.dist == "lognormal" else np.exp(-np.exp(np.clip(z, -30, 30)))


class LogisticWithin:
    """'horizon일 안에 입양되는가'의 이진 분류(로지스틱 회귀).

    horizon 전에 다른 사유로 나갔거나 관찰이 끊긴 개체는 정답을 알 수 없어 버린다.
    기간 분포는 내지 못하고 순위 점수만 낸다.
    """

    def __init__(self, horizon: float = 30.0, l2: float = 1e-3):
        self.horizon, self.l2 = horizon, l2

    def fit(self, X, t, e):
        known = ((e == 1) & (t <= self.horizon)) | (t > self.horizon)
        A = np.column_stack([X[known], np.ones(known.sum())])
        y = ((e == 1) & (t <= self.horizon))[known].astype(float)
        self.n_used = int(known.sum())

        def f(w):
            z = A @ w
            loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * self.l2 * w[:-1] @ w[:-1]
            g = A.T @ (1 / (1 + np.exp(-z)) - y) / len(y)
            g[:-1] += self.l2 * w[:-1]
            return loss, g

        self.w = minimize(f, np.zeros(A.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def risk(self, X):
        return X @ self.w[:-1] + self.w[-1]


# ---------------------------------------------------------------- 평가
def c_index(risk, t, e, max_n: int = 5000, n_rep: int = 5, seed: int = 0):
    """Harrell의 C-index. 위험 점수가 높을수록 먼저 입양되어야 한다.

    비교 가능한 쌍: 기간이 짧은 쪽이 입양(사건)인 쌍. 표본이 크면 무작위 부분표본
    n_rep개의 평균과 표준편차를 낸다.
    """
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_rep):
        idx = rng.choice(len(t), min(max_n, len(t)), replace=False)
        r, tt, ee = risk[idx], t[idx], e[idx]
        comparable = (tt[:, None] < tt[None, :]) & (ee[:, None] == 1)
        conc = (r[:, None] > r[None, :]) & comparable
        tie = (r[:, None] == r[None, :]) & comparable
        vals.append((conc.sum() + 0.5 * tie.sum()) / max(comparable.sum(), 1))
    return float(np.mean(vals)), float(np.std(vals))


def binned_nll(surv_fn, t, e, horizon):
    """구간화한 검열 로그우도의 음수(작을수록 좋음). 개체별 예측 분포를 직접 채점한다.

    surv_fn(edges) -> (n, len(edges)) 생존 확률. horizon일 이후는 모두 'horizon까지 미입양'으로
    본다. 입양이면 그 구간에 준 확률 S(a)-S(b), 검열이면 검열 구간 시작까지의 생존 확률 S(a).
    검열이 특징이 같은 개체끼리는 입양 시점과 무관하다는(모델과 같은) 가정에서 공정한 점수다.
    """
    edges = np.array([e_ for e_ in (0, 1, 3, 7, 14, 30, 60, 90, 180) if e_ <= horizon], float)
    S = surv_fn(edges[1:])
    S = np.column_stack([np.ones(len(t)), S])           # S(0) = 1
    ev = (e == 1) & (t <= horizon)
    k = np.clip(np.searchsorted(edges, np.minimum(t, horizon), side="left") - 1, 0, len(edges) - 2)
    rows = np.arange(len(t))
    p_event = S[rows, k] - S[rows, k + 1]
    # 검열(또는 horizon 초과): 그 시점이 속한 구간의 시작까지 살아남았을 확률
    kc = np.clip(np.searchsorted(edges, np.minimum(t, horizon), side="right") - 1, 0, len(edges) - 1)
    p_cens = S[rows, kc]
    p = np.where(ev, p_event, p_cens)
    return float(-np.log(np.clip(p, 1e-4, 1.0)).mean())


def median_from_curve(grid, S):
    below = np.nonzero(S <= 0.5)[0]
    return float(grid[below[0]]) if len(below) else float("inf")
