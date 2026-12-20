"""Stage 4 — synthetic notices: generator, similarity evidence, quantity and utility.

Generator (sequential conditional synthesis).  The joint distribution is factorised by the chain rule
    p(x_1, ..., x_m, cause, interval) = prod_j p(col_j | col_1..col_{j-1})
and every factor is a LightGBM classifier fitted on real training rows; a synthetic row is drawn by
ancestral sampling (sampling from each predicted distribution, never taking the arg-max).  Numeric
columns are discretised into quantile bins and a real value of the sampled bin is drawn, which keeps
heaping (e.g. 5.0 kg).  The chain starts from the agency (empirical marginal); region and jurisdiction
are empirical tables given the agency, and every later column is conditioned on the agency as well.
Baselines: 'independent' samples every column from its marginal; 'real' is a second real sample.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import EDGES, J, K, HORIZONS, interval_of, event_by, brier
import models
from train_eval import load, V2, T0
from evaluate import fast_auc

COLORS = ['color_white', 'color_black', 'color_brown', 'color_yellow', 'color_gray', 'color_tricolor', 'color_tabby', 'color_spotted']
# (column, kind): cat = categorical, int = small integer class, bin = quantile-binned numeric, table = empirical conditional
CHAIN = [('agency', 'cat'), ('sido', 'table'), ('org', 'table'), ('species', 'cat'), ('under_60d', 'int'), ('age_years', 'int'),
         ('sex', 'cat'), ('neuter', 'cat'), ('weight_kg', 'bin'), ('breed', 'cat')] + [(c, 'int') for c in COLORS] + [
         ('month', 'int'), ('dow', 'int'), ('notice_lag', 'int'), ('agency_load_30d', 'bin'), ('cause', 'int'), ('interval', 'int')]
COLS = [c for c, _ in CHAIN]
N_BINS = 30
PARAMS = dict(learning_rate=0.1, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.9, lambda_l2=1.0,
              cat_smooth=10, max_cat_to_onehot=4, num_threads=6, verbose=-1, seed=0)


def schema_frame(d):
    """Real rows with complete 180-day follow-up on T0, expressed in the synthetic schema."""
    d = d[d.split.isin(['train', 'valid']) & (d.intake <= pd.Timestamp(T0) - pd.Timedelta(days=181))]
    s = d[[c for c in COLS if c not in ('cause', 'interval')]].copy()
    top = s.breed.value_counts().index[:60]
    s['breed'] = s.breed.where(s.breed.isin(top), '기타 품종')
    s['age_years'] = s.age_years.fillna(-1).clip(upper=20); s['notice_lag'] = s.notice_lag.fillna(-1).clip(upper=10)
    s['cause'] = np.where(d.days <= 180, d.cause_final, 0)
    s['interval'] = np.where(s.cause > 0, interval_of(d.days.clip(upper=180)), J)
    s['days'] = np.where(s.cause > 0, d.days, 999)
    return s.reset_index(drop=True)


class Generator:
    def fit(self, s):
        self.models, self.codes, self.bins, self.pool = {}, {}, {}, {}
        X = pd.DataFrame(index=s.index)
        for col, kind in CHAIN:
            if kind == 'bin':
                v = s[col].fillna(-1)
                q = np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1))); q[-1] += 1e-9
                y = np.clip(np.searchsorted(q, v, 'right') - 1, 0, len(q) - 2)
                self.bins[col] = q; self.pool[col] = [v.values[y == b] for b in range(len(q) - 1)]
            else:
                cats = pd.Index(sorted(s[col].unique())); self.codes[col] = cats
                y = cats.get_indexer(s[col])
            if kind == 'table':
                parents = ['agency']
                key = s[parents].astype(str).agg('|'.join, axis=1)
                tab = pd.crosstab(key, y); self.models[col] = (parents, tab.index, tab.values / tab.values.sum(1, keepdims=True), tab.columns.values)
            elif X.shape[1] == 0:
                self.models[col] = np.bincount(y) / len(y)
            else:
                n_class = int(y.max()) + 1
                p = dict(PARAMS, objective='multiclass', num_class=n_class) if n_class > 2 else dict(PARAMS, objective='binary')
                rounds = 60 if n_class > 30 else (300 if col == 'cause' else 120)
                cat_cols = [c for c in X.columns if dict(CHAIN)[c] in ('cat', 'table')]
                self.models[col] = lgb.train(p, lgb.Dataset(X, y, categorical_feature=cat_cols), rounds)
            X[col] = y.astype(np.float32)
        self.day_pool = {(k, j): s.days[(s.cause == k) & (s.interval == j)].values for k in range(1, K + 1) for j in range(J)}
        return self

    def sample(self, n, seed=0):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(index=range(n)); out = {}
        def draw(P):
            P = P / P.sum(1, keepdims=True)
            return (rng.random((len(P), 1)) > np.cumsum(P, 1)).sum(1).clip(max=P.shape[1] - 1)
        for col, kind in CHAIN:
            m = self.models[col]
            if kind == 'table':
                parents, keys, P, classes = m
                key = pd.DataFrame({p: out[p] for p in parents}).astype(str).agg('|'.join, axis=1)
                pos = keys.get_indexer(key)
                Pk = np.where((pos >= 0)[:, None], P[np.maximum(pos, 0)], P.mean(0, keepdims=True))
                y = classes[draw(Pk)]
            elif isinstance(m, np.ndarray):
                y = rng.choice(len(m), n, p=m)
            else:
                P = m.predict(X)
                P = np.column_stack([1 - P, P]) if P.ndim == 1 else P
                if col == 'interval':                                   # structural zero: no event -> no interval
                    P = np.where((X['cause'].values == 0)[:, None], np.eye(P.shape[1])[-1], P)
                    P[X['cause'].values > 0, -1] = 0
                y = draw(P)
            X[col] = y.astype(np.float32)
            if kind == 'bin':
                pool = self.pool[col]; val = np.array([rng.choice(pool[b]) for b in y]); out[col] = np.where(val < 0, np.nan, val)
            else:
                out[col] = self.codes[col][y].values
        o = pd.DataFrame(out)
        o['days'] = [rng.choice(self.day_pool[(k, j)]) if k > 0 and len(self.day_pool.get((k, j), [])) else 999 for k, j in zip(o.cause, o.interval)]
        o.loc[o.days == 999, 'cause'] = 0
        return o


def independent(s, n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({c: s[c].values[rng.integers(0, len(s), n)] for c in COLS + ['days']})


def to_model_frame(s):
    """Synthetic schema -> the columns the hazard model expects."""
    f = s.copy(); f['age_years'] = f.age_years.where(f.age_years >= 0); f['notice_lag'] = f.notice_lag.where(f.notice_lag >= 0)
    f['color_n'] = f[COLORS].sum(axis=1)
    y = (f.days.values, f.cause.values.astype(int), np.full(len(f), 180))
    return f, y


def discretise(a, b):
    """Common integer coding of two frames for distribution comparisons (numerics -> real deciles)."""
    A, B = pd.DataFrame(), pd.DataFrame()
    for c, kind in CHAIN:
        if kind == 'bin':
            q = np.unique(np.quantile(a[c].fillna(-1), np.linspace(0, 1, 11)))
            A[c] = np.searchsorted(q, a[c].fillna(-1)); B[c] = np.searchsorted(q, b[c].fillna(-1))
        else:
            cats = pd.Index(pd.concat([a[c], b[c]]).unique()); A[c] = cats.get_indexer(a[c]); B[c] = cats.get_indexer(b[c])
    return A, B


def tv(x, y):
    n = int(max(x.max(), y.max())) + 1
    return 0.5 * np.abs(np.bincount(x, minlength=n) / len(x) - np.bincount(y, minlength=n) / len(y)).sum()


def fidelity(real, other, seed=0):
    A, B = discretise(real, other)
    marg = {c: tv(A[c].values, B[c].values) for c in COLS}
    pair = []
    for i, a in enumerate(COLS):
        for b in COLS[i + 1:]:
            base = int(max(A[b].max(), B[b].max())) + 1
            pair.append(tv(A[a].values * base + A[b].values, B[a].values * base + B[b].values))
    # classifier two-sample test: can a GBDT tell the two samples apart? (0.5 = indistinguishable)
    X = pd.concat([A, B]).values.astype(np.float32); y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    rng = np.random.default_rng(seed); fold = rng.integers(0, 5, len(y)); p = np.zeros(len(y))
    cat = [i for i, (c, k) in enumerate(CHAIN) if k in ('cat', 'table')]
    for f in range(5):
        m = lgb.train(dict(PARAMS, objective='binary'), lgb.Dataset(X[fold != f], y[fold != f], categorical_feature=cat), 150)
        p[fold == f] = m.predict(X[fold == f])
    gain = pd.Series(m.feature_importance('gain'), index=COLS); gain = (gain / gain.sum()).sort_values(ascending=False)
    # outcome structure: 90-day adoption rate in species x age-group x sex cells
    def cells(f):
        g = f.assign(a=np.digitize(f.age_years, [0, 1, 3, 8]), y=((f.cause == 1) & (f.days <= 90)).astype(int))
        return g.groupby(['species', 'a', 'sex']).y.agg(['mean', 'size'])
    ca, cb = cells(real), cells(other); j = ca.join(cb, lsuffix='_r', rsuffix='_s').dropna(); j = j[j.size_r >= 100]
    return {'marginal_tv_mean': float(np.mean(list(marg.values()))), 'marginal_tv_max': float(max(marg.values())),
            'pairwise_tv_mean': float(np.mean(pair)), 'c2st_auc': fast_auc(p, y),
            'subgroup_adopt90_mae': float(np.abs(j.mean_r - j.mean_s).mean()), 'subgroup_cells': int(len(j)),
            'subgroup_corr': float(np.corrcoef(j.mean_r, j.mean_s)[0, 1]),
            'c2st_top_gain': gain.head(4).round(3).to_dict(),
            'cause_share': {str(k): float((other.cause == k).mean()) for k in range(K + 1)}}


def exact_match_rate(train, other):
    key = lambda f: pd.util.hash_pandas_object(f[COLS + ['days']].round(3), index=False)
    return float(key(other).isin(set(key(train))).mean())


def tstr(train_frame, test, Y, rounds=None, seed=0):
    f, y = to_model_frame(train_frame)
    if rounds is None:                                       # rounds chosen on a random 15 % of the training frame
        rng = np.random.default_rng(seed); v = rng.random(len(f)) < 0.15
        part = lambda m: tuple(a[m] for a in y)
        rounds = max(models.DTGBM().fit(f[~v], part(~v), valid=(f[v], part(v))).rounds, 10)
    cif = models.DTGBM(rounds=rounds).fit(f, y).cif(test)[:, list(HORIZONS.values()), 0]
    return {str(h): {'brier': brier(cif[:, i], Y[h]), 'auc': fast_auc(cif[:, i], Y[h])} for i, h in enumerate(HORIZONS)}


def main():
    d = load(); s = schema_frame(d)
    rng = np.random.default_rng(0); hold = rng.random(len(s)) < 0.2
    tr, ho = s[~hold].reset_index(drop=True), s[hold].reset_index(drop=True)
    out = {'n_generator_train': len(tr), 'n_real_holdout': len(ho), 'columns': len(COLS)}
    t = time.time(); gen = Generator().fit(tr); out['fit_seconds'] = round(time.time() - t, 1)
    syn = gen.sample(400_000, seed=1); out['sample_seconds_400k'] = round(time.time() - t, 1)
    n = len(ho)
    out['fidelity'] = {'synthetic': fidelity(ho, syn.iloc[:n]), 'independent marginals': fidelity(ho, independent(tr, n)),
                       'real (second sample)': fidelity(ho, tr.sample(n, random_state=0))}
    out['privacy_exact_match'] = {'synthetic_vs_train': exact_match_rate(tr, syn.iloc[:n]), 'holdout_vs_train': exact_match_rate(tr, ho)}
    # sampling error vs generator bias: similarity metrics as a function of the synthetic sample size
    out['fidelity_by_n'] = {}
    mtv = lambda a, b: float(np.mean([tv(x[c].values, y[c].values) for x, y in [discretise(a, b)] for c in COLS]))
    for m in [300, 1000, 3000, 10000, n]:
        ref = ho.sample(m, random_state=5)
        out['fidelity_by_n'][str(m)] = {'synthetic': mtv(ref, syn.iloc[:m]), 'real': mtv(ref, tr.sample(m, random_state=7))}
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)
    (V2 / 'results/synthetic.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    pub = V2 / 'data_synthetic'; pub.mkdir(exist_ok=True)
    syn.iloc[:100_000].to_csv(pub / 'synthetic_notices_100k.csv.gz', index=False)
    import pickle; pickle.dump(gen, open(V2 / 'artifacts/generator.pkl', 'wb'))
    if '--fidelity-only' in sys.argv: return
    # ---- utility and quantity: train on synthetic, test on the real 2025 intakes
    te = d[d.split.str.startswith('test')].copy(); top = set(tr.breed); te['breed'] = te.breed.where(te.breed.isin(top), '기타 품종')
    Y = {h: event_by(te.days, te.cause, h) for h in HORIZONS}
    util = {'real': {}, 'synthetic': {}, 'independent': {}}
    for m in [1000, 3000, 10000, 30000, len(tr), 200_000, 400_000]:
        reps = 3 if m <= 10000 else 1
        if m <= len(tr):
            util['real'][str(m)] = [tstr(tr.sample(m, random_state=r), te, Y, seed=r) for r in range(reps)]
        util['synthetic'][str(m)] = [tstr(syn.sample(m, random_state=r) if m < len(syn) else syn, te, Y, seed=r) for r in range(reps)]
        print(m, util['synthetic'][str(m)][0]['90'], util['real'].get(str(m), [{}])[0].get('90'), flush=True)
        out['utility'] = util; (V2 / 'results/synthetic.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    util['independent'][str(len(tr))] = [tstr(independent(tr, len(tr)), te, Y)]
    util['real+synthetic'] = [tstr(pd.concat([tr, syn.iloc[:len(tr)]], ignore_index=True), te, Y)]
    out['utility'] = util
    (V2 / 'results/synthetic.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
