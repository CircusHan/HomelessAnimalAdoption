"""Experiment A — does the censoring-aware training structure matter?

Same function class (LightGBM), same information date (T0), three ways of building the target:
  hazard   : discrete-time competing-risks likelihood, every animal contributes its observed intervals
  complete : binary "adopted by h", only animals taken in >= h days before T0 (label fully known)
  naive    : binary "adopted by h", all animals, not-yet-adopted treated as negatives
The training history is restricted to the last W months before T0.  Short histories are the situation
of a newly opened shelter or of a model retrained after a policy change.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import HORIZONS, event_by, brier, cluster_bootstrap
import models
from models import labels_asof
from train_eval import load, V2, T0
from evaluate import fast_auc, ci

HJ = list(HORIZONS.values())


def fit_hazard_chrono(df, y, **kw):
    """Rounds chosen on the most recent 15 % of intakes (censored likelihood), then refit on all."""
    cut = int(len(df) * 0.85); part = lambda a, s: tuple(v[s] for v in a)
    m = models.DTGBM(**kw).fit(df.iloc[:cut], part(y, slice(0, cut)), valid=(df.iloc[cut:], part(y, slice(cut, None))))
    return models.DTGBM(rounds=max(m.rounds, 10), **kw).fit(df, y)


def main():
    d = load(); dev = d[d.split.isin(['train', 'valid'])]; te = d[d.split.str.startswith('test')]
    Y = {h: event_by(te.days, te.cause, h) for h in HORIZONS}
    boots = list(cluster_bootstrap(te.agency.values, 500, seed=2))
    out = {}
    for W in [2, 3, 6, 12, 24]:
        sub = dev[dev.intake >= pd.Timestamp(T0) - pd.DateOffset(months=W)]
        y = labels_asof(sub, T0)
        P = {'hazard': fit_hazard_chrono(sub, y).cif(te)[:, HJ, 0]}
        info = {'n': len(sub), 'censored_share': float(np.mean(y[1] == 0))}
        for mode in ['complete', 'naive']:
            cols = []
            for h in HORIZONS:
                b = models.BinaryGBM(h, mode).fit(sub, y); cols.append(b.predict(te)); info[f'n_{mode}@{h}'] = b.n_train
            P[mode] = np.column_stack(cols)
        res = {'info': info}
        for i, h in enumerate(HORIZONS):
            res[str(h)] = {k: {'brier': brier(v[:, i], Y[h]), 'auc': fast_auc(v[:, i], Y[h])} for k, v in P.items()}
            for k in ['complete', 'naive']:
                diff = [np.mean((P['hazard'][b, i] - Y[h][b]) ** 2) - np.mean((P[k][b, i] - Y[h][b]) ** 2) for b in boots]
                res[str(h)][k]['hazard_minus_this_brier_ci'] = ci(diff)
        out[str(W)] = res; print(W, json.dumps(res), flush=True)
        (V2 / 'results/exp_structure.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
