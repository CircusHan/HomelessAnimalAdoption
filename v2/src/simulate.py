"""Known-truth simulation: does the pipeline recover true cumulative incidences?

Data-generating process (discrete time on the same 12-interval grid, 3 causes used):
  cause 1 ("adoption")  hazard is zero before day 10, depends non-linearly on x2 and its effect of x1
                        reverses over time (non-proportional);
  cause 2 ("return")    early, decays quickly, depends on a 6-level category;
  cause 3 ("death")     interaction x1 * (x2 > 0).
Administrative censoring is uniform on [0, 240] days, mimicking "as-of" labels of recent intakes.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import EDGES, J, K, HORIZONS, cif_from_hazard, brier
import models


def true_hazard(x1, x2, c):
    n = len(x1); h = np.zeros((n, J, K + 1))
    for j in range(J):
        late = j >= 6
        a = np.where(j < 4, 0, 0.10 * np.exp(-0.5 * x2 ** 2 + (0.8 if not late else -0.8) * x1) + 0.02)
        r = 0.25 * np.exp(-0.6 * j) * (0.4 + 0.3 * c)
        m = 0.03 + 0.10 * x1 * (x2 > 0)
        tot = a + r + m
        scale = np.minimum(1, 0.9 / tot)
        h[:, j, 1], h[:, j, 2], h[:, j, 3] = a * scale, r * scale, m * scale
    h[:, :, 0] = 1 - h[:, :, 1:].sum(2)
    return h


def draw(n, rng):
    x1 = rng.integers(0, 2, n).astype(float); x2 = rng.normal(size=n); c = rng.integers(0, 6, n)
    h = true_hazard(x1, x2, c)
    days = np.full(n, 999); cause = np.zeros(n, int); alive = np.ones(n, bool)
    lo = np.concatenate([[-1], EDGES[:-1]])
    for j in range(J):
        u = rng.random(n); cum = np.cumsum(h[:, j, 1:], 1)
        k = (u[:, None] > cum).sum(1) + 1                         # K+1 means survive
        hit = alive & (k <= K)
        days[hit] = rng.integers(lo[j] + 1, EDGES[j] + 1, hit.sum()); cause[hit] = k[hit]; alive &= ~hit
    df = pd.DataFrame({c_: 'a' for c_ in models.CAT} | {c_: 0.0 for c_ in models.NUM}, index=range(n))
    df['sex'] = x1.astype(int).astype(str); df['age_years'] = x2; df['breed'] = c.astype(str)
    return df, days, cause, cif_from_hazard(h)[0]


def main(n_train=60000, n_test=20000, seed=0):
    rng = np.random.default_rng(seed)
    tr, d, k, _ = draw(n_train, rng); follow = np.minimum(rng.integers(0, 241, n_train), 180)
    va, dv, kv, _ = draw(15000, rng); fv = np.minimum(rng.integers(0, 241, 15000), 180)
    te, dt, kt, truth = draw(n_test, rng)
    y, yv = (d, np.where(d <= follow, k, 0), follow), (dv, np.where(dv <= fv, kv, 0), fv)
    out = {'n_train': n_train, 'n_test': n_test, 'censored_share': float(np.mean(y[1] == 0)), 'mae_vs_true_cif': {}}
    fits = {'AJ (no covariates)': models.AJ().fit(tr, y).cif(te),
            'DT-Logit': models.DTLogit().fit(tr, y).cif(te),
            'DT-GBM': models.DTGBM().fit(tr, y, valid=(va, yv)).cif(te)}
    for name, cif in fits.items():
        out['mae_vs_true_cif'][name] = {f'adopt@{h}': float(np.abs(cif[:, j, 0] - truth[:, j, 0]).mean()) for h, j in HORIZONS.items()}
        out['mae_vs_true_cif'][name]['all causes, all edges'] = float(np.abs(cif[:, :, :3] - truth[:, :, :3]).mean())
    for mode in ['complete', 'naive']:
        out['mae_vs_true_cif'][f'Binary-GBM ({mode})'] = {
            f'adopt@{h}': float(np.abs(models.BinaryGBM(h, mode).fit(tr, y).predict(te) - truth[:, j, 0]).mean())
            for h, j in HORIZONS.items()}
    out['mean_true_adopt_cif'] = {str(h): float(truth[:, j, 0].mean()) for h, j in HORIZONS.items()}
    Path(__file__).resolve().parents[1].joinpath('results/simulation.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
