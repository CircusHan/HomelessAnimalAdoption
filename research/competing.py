"""Competing-outcome estimands. Event 0 is censoring, 1 is adoption.

Other exits are events, not unknown outcomes. Times in the existing release
remain update-time proxies. These routines cannot repair measurement error.
"""
import numpy as np

EVENTS = {'보호중': 0, '입양': 1, '자연사': 2, '안락사': 3, '반환': 4, '기증': 5, '방사': 6}


def observed(df, cutoff):
    import pandas as pd
    if not df.outcome_type.isin(EVENTS).all():
        raise ValueError('Unknown outcome; do not silently treat it as censoring')
    stop = pd.Timestamp(cutoff)
    if (df.intake_time >= stop).any():
        raise ValueError('All intakes must precede the observation cutoff')
    code = df.outcome_type.map(EVENTS).to_numpy(int)
    visible = (df.end_time <= stop).to_numpy() & (code > 0)
    duration = np.minimum(df.duration_days.to_numpy(float),
                          (stop - df.intake_time).dt.total_seconds().to_numpy()/86400)
    if np.any(duration <= 0) or not np.isfinite(duration).all():
        raise ValueError('Nonpositive or nonfinite duration')
    return duration, np.where(visible, code, 0)


def aalen_johansen(t, event, grid, n_causes=6):
    """Tied events use the same pre-event risk set, then update survival."""
    t, event, grid = np.asarray(t), np.asarray(event), np.asarray(grid)
    order = np.argsort(t); ts, es = t[order], event[order]
    times, first, counts = np.unique(ts, return_index=True, return_counts=True)
    surv, cif = 1., np.zeros(n_causes)
    path = []
    for start, count in zip(first, counts):
        d = np.bincount(es[start:start+count], minlength=n_causes+1)[1:]
        risk = len(t)-start
        cif = cif + surv*d/risk
        surv *= 1-d.sum()/risk
        path.append(np.r_[surv, cif])
    path = np.vstack([np.r_[1., np.zeros(n_causes)], path])
    return path[np.searchsorted(times, grid, side='right')]


class CensoringKM:
    def fit(self, t, event):
        t, event = np.asarray(t), np.asarray(event)
        order = np.argsort(t); ts, es = t[order], event[order]
        self.times, first, counts = np.unique(ts, return_index=True, return_counts=True)
        # Event-before-censor tie convention for G: remove exits before censored.
        cens = np.add.reduceat((es == 0).astype(int), first)
        exits = counts-cens
        risk = len(ts)-first-exits
        hazard = np.divide(cens, risk, out=np.zeros(len(risk),float), where=risk>0)
        self.g = np.r_[1., np.cumprod(1-hazard)]
        return self

    def at(self, t, before=False):
        return self.g[np.searchsorted(self.times, t, side='left' if before else 'right')]


def horizon_target(t, event, horizon, censoring):
    """IPCW binary CIF target; a competing exit before h is a known negative.

    Marginal independent censoring/positivity are required. No weight clipping:
    unsupported horizons fail explicitly instead of silently biasing scores.
    """
    t, event = np.asarray(t), np.asarray(event)
    exit_before = (event > 0) & (t <= horizon)
    complete = t >= horizon
    known = exit_before | complete
    # Events precede censoring at a tied time. A record censored exactly at h
    # is known through h, so both such survivors and exits use G(h-), not G(h).
    denom = np.where(exit_before, censoring.at(t, before=True), censoring.at(horizon, before=True))
    if np.any(denom[known] < .05):
        raise ValueError('Insufficient censoring support at this horizon (G < .05)')
    weights = np.zeros(len(t)); weights[known] = 1/denom[known]
    y = ((event == 1) & (t <= horizon)).astype(int)
    return y, weights


def cause_specific_cif(models, X, grid):
    """Integrate all cause-specific hazards with exponential increments.

    Within each tied time interval the cause hazards are held proportional;
    this is a stated numerical convention, not a nonparametric AJ estimator.
    Survival + sum(CIF) remains one, including large tied increments.
    """
    grid = np.asarray(grid)
    times = np.unique(np.concatenate([m.times[m.times <= max(grid)] for m in models]))
    hazards = np.vstack([np.diff(np.r_[0., np.interp(times, m.times, m.H0)]) for m in models])
    # Use a step function rather than linear interpolation between event times.
    for k, m in enumerate(models):
        ix = np.searchsorted(m.times, times, side='right')-1
        H = np.where(ix>=0, m.H0[np.maximum(ix,0)], 0.)
        hazards[k] = np.diff(np.r_[0., H])
    risk = np.exp(np.column_stack([m.risk(X) for m in models]))
    surv = np.ones(len(X)); cif = np.zeros((len(X),len(models)))
    result = np.zeros((len(X),len(grid),len(models)+1)); j=0
    for h, deadline in enumerate(grid):
        while j<len(times) and times[j]<=deadline:
            dh=risk*hazards[:,j]; total=dh.sum(1)
            mass=surv*(-np.expm1(-total))
            share=np.divide(dh,total[:,None],out=np.zeros_like(dh),where=total[:,None]>0)
            cif += mass[:,None]*share
            surv *= np.exp(-total); j+=1
        result[:,h,0]=surv; result[:,h,1:]=cif
    return result
