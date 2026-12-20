"""Stage 3 — test-set evaluation with agency-cluster bootstrap intervals.

The 2025 test intakes have >= 446 days of follow-up, so every 30/90/180-day status is observed and
plain Brier / AUC are unbiased (no inverse-probability-of-censoring weights are needed).
Competing events count as "not adopted by h", which is exactly what a cumulative incidence predicts.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import HORIZONS, K, event_by, brier, ece, cluster_bootstrap
from train_eval import load, V2

CAUSES = ['입양', '반환', '자연사', '안락사', '기증·방사']
MODELS = ['AJ', 'DT-Logit', 'DT-MLP', 'DT-GBM', 'Binary-GBM (complete)', 'Binary-GBM (naive)']
N_BOOT = 1000


def fast_auc(p, y):
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def adopt(pred, name, i):
    p = pred[name]
    return p[:, i, 0] if p.ndim == 3 else p[:, i]


def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    d = load(); te = d[d.split.str.startswith('test')].reset_index(drop=True)
    pred = {n: np.load(V2 / f'artifacts/pred/{n}.npy').astype(float) for n in MODELS}
    assert (np.load(V2 / 'artifacts/pred/animal_id.npy') == te.animal_id.values.astype(str)).all()
    out = {'n_boot': N_BOOT}
    full = np.load(V2 / 'artifacts/pred/DT-GBM_full.npy').astype(float)
    out['checks'] = {'cif_monotone': bool((np.diff(full, axis=1) >= -1e-7).all()),
                     'max_total_probability': float(full[:, -1].sum(1).max())}
    for grp in ['test_seen', 'test_unseen']:
        m = (te.split == grp).values; t = te[m]; G = {'n': int(m.sum()), 'agencies': int(t.agency.nunique())}
        Y = {h: event_by(t.days, t.cause, h) for h in HORIZONS}
        G['adoption_rate'] = {str(h): float(Y[h].mean()) for h in HORIZONS}
        boots = list(cluster_bootstrap(t.agency.values, N_BOOT, seed=1))
        G['adoption'] = {}
        for i, h in enumerate(HORIZONS):
            y = Y[h]; P = {n: adopt(pred, n, i)[m] for n in MODELS}
            row = {n: {'brier': brier(P[n], y), 'auc': fast_auc(P[n], y), 'ece': ece(P[n], y)} for n in MODELS}
            bs = {n: np.array([[np.mean((P[n][b] - y[b]) ** 2), fast_auc(P[n][b], y[b])] for b in boots]) for n in MODELS}
            for n in MODELS:
                row[n]['brier_ci'], row[n]['auc_ci'] = ci(bs[n][:, 0]), ci(bs[n][:, 1])
                if n != 'DT-GBM':
                    diff = bs['DT-GBM'] - bs[n]              # negative Brier diff / positive AUC diff favour DT-GBM
                    row[n]['gbm_minus_this'] = {'brier': float(row['DT-GBM']['brier'] - row[n]['brier']), 'brier_ci': ci(diff[:, 0]),
                                                'auc': float(row['DT-GBM']['auc'] - row[n]['auc']), 'auc_ci': ci(diff[:, 1])}
            row['AJ']['skill_gbm'] = 1 - row['DT-GBM']['brier'] / row['AJ']['brier']
            G['adoption'][str(h)] = row
        # every cause at 90 days (main model): one model serves all outcomes coherently
        j90 = HORIZONS[90]; G['causes@90'] = {}
        for k, name in enumerate(CAUSES):
            y = event_by(t.days, t.cause, 90, k + 1); p = full[m][:, j90, k]
            aj = pred['AJ'][m][:, 1, k]
            G['causes@90'][name] = {'rate': float(y.mean()), 'brier': brier(p, y), 'brier_aj': brier(aj, y), 'auc': fast_auc(p, y), 'ece': ece(p, y)}
        # calibration-in-the-large on the whole grid: mean predicted CIF minus observed cumulative incidence
        from survival import EDGES
        gap = np.array([[full[m][:, j, k].mean() - event_by(t.days, t.cause, e, k + 1).mean() for k in range(K)] for j, e in enumerate(EDGES)])
        G['mean_cif_gap'] = {'max_abs': float(np.abs(gap).max()), '@90': dict(zip(CAUSES, map(float, gap[j90])))}
        # reliability of the 90-day adoption probability (deciles)
        p, y = adopt(pred, 'DT-GBM', 1)[m], Y[90]
        parts = np.array_split(np.argsort(p), 10)
        G['reliability@90'] = [[float(p[b].mean()), float(y[b].mean())] for b in parts]
        # triage: animals ranked by predicted 90-day euthanasia risk / by low adoption probability
        tri = {}
        y_eu = event_by(t.days, t.cause, 90, 4)
        for name, score in [('DT-GBM', full[m][:, j90, 3]), ('DT-Logit', pred['DT-Logit'][m][:, 1, 3])]:
            order = np.argsort(-score); tri[name] = {}
            for frac in [0.1, 0.2]:
                top = order[:int(len(order) * frac)]
                tri[name][f'top{int(frac*100)}%'] = {'precision': float(y_eu[top].mean()), 'recall': float(y_eu[top].sum() / y_eu.sum())}
        tri['base_rate'] = float(y_eu.mean())
        order = np.argsort(p); low = order[:int(len(order) * 0.2)]; high = order[-int(len(order) * 0.2):]
        tri['adopt90_bottom20_rate'] = float(y[low].mean()); tri['adopt90_top20_rate'] = float(y[high].mean())
        G['triage'] = tri
        out[grp] = G
    (V2 / 'results/metrics_main.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for grp in ['test_seen', 'test_unseen']:
        print(grp, out[grp]['n'], out[grp]['adoption_rate'])
        for h in HORIZONS:
            print(' ', h, {n: (round(v['brier'], 4), round(v['auc'], 4)) for n, v in out[grp]['adoption'][str(h)].items()})
        print('  causes', {k: (round(v['brier'], 4), round(v['brier_aj'], 4), round(v['auc'], 3)) for k, v in out[grp]['causes@90'].items()})
        print('  triage', out[grp]['triage'])


if __name__ == '__main__':
    main()
