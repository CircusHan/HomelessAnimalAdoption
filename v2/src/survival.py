"""Discrete-time competing-risks core: person-period expansion, CIF algebra, metrics.

Time axis.  Days since intake are grouped into J = 12 intervals whose right edges are EDGES;
interval j covers days (EDGES[j-1], EDGES[j]] and interval 0 is day 0.  The edges follow the legal
process (10-day public notice) and coincide with the reporting horizons 30 / 90 / 180 days.

Likelihood.  For animal i let h_ijk = P(T in interval j, cause k | T > EDGES[j-1], x_i), k = 1..K, and
h_ij0 = 1 - sum_k h_ijk.  An animal contributes one multinomial observation per interval in which it
is *fully* observed, so maximising the multinomial log-likelihood over these person-period rows is
the exact discrete-time competing-risks likelihood under independent censoring.  Any classifier
with a soft-max output can therefore be used as the hazard model.
"""
import numpy as np

EDGES = np.array([0, 3, 7, 10, 14, 21, 30, 45, 60, 90, 120, 180])
J = len(EDGES)
K = 5
HORIZONS = {30: 6, 90: 9, 180: 11}            # horizon in days -> interval index


def interval_of(days):
    """Index of the interval that contains each day (days > 180 -> J)."""
    return np.searchsorted(EDGES, np.asarray(days), side='left')


def expand(days, cause, follow):
    """Person-period expansion.

    days   : day of the terminating event (ignored when cause == 0)
    cause  : 0 = no event recorded, 1..K = terminating cause
    follow : last day on which the animal's status is known (administrative censoring day)

    An interval enters the likelihood only if it is observed to its right edge.  An event that
    falls in a partially observed interval is therefore treated as censored at the previous edge;
    keeping such events while dropping the corresponding non-events would bias hazards upwards.
    Returns (row index, interval index, label) arrays.
    """
    days, cause, follow = map(np.asarray, (days, cause, follow))
    n_full = np.searchsorted(EDGES, follow, side='right')            # intervals fully observed
    ev = interval_of(days)
    has_event = (cause > 0) & (ev < n_full)
    n_rows = np.where(has_event, ev + 1, n_full)
    idx = np.repeat(np.arange(len(days)), n_rows)
    start = np.cumsum(n_rows) - n_rows
    itv = np.arange(n_rows.sum()) - np.repeat(start, n_rows)
    label = np.zeros(len(idx), dtype=np.int8)
    last = (start + n_rows - 1)[has_event]
    label[last] = cause[has_event]
    return idx, itv, label


def cif_from_hazard(h):
    """h: (n, J, K+1) interval hazards (class 0 = survive).  Returns (cif (n, J, K), surv (n, J)).

    cif[:, j, k] = P(T <= EDGES[j], cause k) = sum_{i<=j} S(EDGES[i-1]) h_ik : non-decreasing in j and
    sum_k cif + surv = 1 by construction.
    """
    surv = np.cumprod(h[:, :, 0], axis=1)
    surv_prev = np.concatenate([np.ones((len(h), 1)), surv[:, :-1]], axis=1)
    cif = np.cumsum(surv_prev[:, :, None] * h[:, :, 1:], axis=1)
    return cif, surv


def aalen_johansen(days, cause, follow):
    """Covariate-free hazards on the interval grid (grouped Aalen-Johansen).  Returns (J, K+1)."""
    _, itv, label = expand(days, cause, follow)
    counts = np.zeros((J, K + 1))
    np.add.at(counts, (itv, label), 1)
    counts[counts.sum(1) == 0, 0] = 1                       # nobody at risk: carry survival forward
    return counts / counts.sum(1, keepdims=True)


def aalen_johansen_daily(days, cause, follow, horizon=180):
    """Textbook Aalen-Johansen estimator on the daily grid (used only to validate the grouped one)."""
    days, cause, follow = map(np.asarray, (days, cause, follow))
    t = np.where((cause > 0) & (days <= follow), days, follow)
    c = np.where((cause > 0) & (days <= follow), cause, 0)
    surv, cif, out = 1.0, np.zeros(K), np.zeros((horizon + 1, K))
    for day in range(horizon + 1):
        at_risk = (t >= day).sum()
        if at_risk:
            d = np.array([((t == day) & (c == k)).sum() for k in range(1, K + 1)])
            cif = cif + surv * d / at_risk
            surv = surv * (1 - d.sum() / at_risk)
        out[day] = cif
    return out


def event_by(days, cause, horizon, k=1):
    """Fully observed indicator: cause k occurred by `horizon` days."""
    return ((np.asarray(cause) == k) & (np.asarray(days) <= horizon)).astype(int)


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def auc(p, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def ece(p, y, bins=10):
    """Expected calibration error with equal-frequency bins."""
    p, y = np.asarray(p), np.asarray(y)
    order = np.argsort(p); parts = np.array_split(order, bins)
    return float(sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in parts) / len(p))


def cluster_bootstrap(groups, n_boot=1000, seed=0):
    """Yield row-index arrays for a cluster (agency) bootstrap."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([members[g] for g in pick])
