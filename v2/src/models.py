"""Hazard models that share one likelihood (survival.expand) and differ only in function class.

  AJ          no covariates                         -> value of using any feature
  DTLogit     multinomial logistic, additive        -> discrete-time analogue of cause-specific Cox
  DTGBM       gradient-boosted trees (LightGBM)     -> non-linear, time-varying effects  [main model]
  DTMLP       embeddings + 2-layer MLP              -> neural alternative under the same likelihood
  BinaryGBM   LightGBM on "adopted by h" labels     -> same function class, censoring-unaware target
All encoders / imputers are fitted inside .fit() on the rows passed to it (training rows only).
"""
import numpy as np, pandas as pd, lightgbm as lgb
from survival import EDGES, J, K, HORIZONS, expand, cif_from_hazard, aalen_johansen

CAT = ['species', 'breed', 'sex', 'neuter', 'sido', 'org', 'agency']
NUM = ['age_years', 'under_60d', 'weight_kg', 'color_white', 'color_black', 'color_brown', 'color_yellow',
       'color_gray', 'color_tricolor', 'color_tabby', 'color_spotted', 'color_n', 'month', 'dow',
       'notice_lag', 'agency_load_30d']
THREADS = 6


class Encoder:
    """Category -> integer codes learned on training rows; unseen categories become -1 (missing)."""
    def __init__(self, cat=CAT, num=NUM, min_count=1):
        self.cat, self.num, self.min_count = list(cat), list(num), min_count

    def fit(self, df):
        self.maps = {}
        for c in self.cat:
            vc = df[c].value_counts()
            self.maps[c] = {v: i for i, v in enumerate(vc[vc >= self.min_count].index)}
        return self

    def transform(self, df):
        out = np.empty((len(df), len(self.cat) + len(self.num)), dtype=np.float32)
        for i, c in enumerate(self.cat):
            out[:, i] = df[c].map(self.maps[c]).fillna(-1).values
        for i, c in enumerate(self.num):
            out[:, len(self.cat) + i] = df[c].values
        return out

    @property
    def names(self): return self.cat + self.num


def _stack_intervals(X):
    """Repeat every row for the J intervals and append the interval index as the last column."""
    rep = np.repeat(X, J, axis=0)
    return np.column_stack([rep, np.tile(np.arange(J, dtype=np.float32), len(X))])


class AJ:
    def fit(self, df, y, valid=None):
        self.h = aalen_johansen(*y); return self
    def hazard(self, df): return np.broadcast_to(self.h, (len(df), J, K + 1)).copy()
    def cif(self, df): return cif_from_hazard(self.hazard(df))[0]


class DTGBM:
    def __init__(self, cat=CAT, num=NUM, extra=None, rounds=None, **params):
        self.enc = Encoder(cat, num); self.extra = extra; self.rounds = rounds
        self.params = dict(objective='multiclass', num_class=K + 1, learning_rate=0.05, num_leaves=31,
                           min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                           lambda_l2=1.0, cat_smooth=10, cat_l2=10, max_cat_to_onehot=4, max_bin=255,
                           num_threads=THREADS, verbose=-1, seed=0)
        self.params.update(params)

    def _x(self, df, extra):
        X = self.enc.transform(df)
        return X if extra is None else np.column_stack([X, extra])

    def _pp(self, df, y, extra):
        idx, itv, lab = expand(*y)
        return np.column_stack([self._x(df, extra)[idx], itv.astype(np.float32)]), lab

    def fit(self, df, y, valid=None, extra=None, valid_extra=None):
        self.enc.fit(df)
        X, lab = self._pp(df, y, extra)
        cat_idx = list(range(len(self.enc.cat)))
        dtrain = lgb.Dataset(X, lab, categorical_feature=cat_idx, free_raw_data=False)
        if valid is not None and self.rounds is None:
            Xv, lv = self._pp(valid[0], valid[1], valid_extra)
            self.booster = lgb.train(self.params, dtrain, 3000, valid_sets=[lgb.Dataset(Xv, lv, reference=dtrain)],
                                     callbacks=[lgb.early_stopping(50, verbose=False)])
            self.rounds = self.booster.best_iteration
            self.valid_nll = self.booster.best_score['valid_0']['multi_logloss']
        else:
            self.booster = lgb.train(self.params, dtrain, self.rounds)
        return self

    def hazard(self, df, extra=None):
        X = _stack_intervals(self._x(df, extra))
        return self.booster.predict(X, num_iteration=self.rounds).reshape(len(df), J, K + 1)

    def cif(self, df, extra=None): return cif_from_hazard(self.hazard(df, extra))[0]

    def contrib(self, df, interval, cls=1):
        """TreeSHAP contributions to the log-odds of class `cls` in a given interval."""
        X = np.column_stack([self.enc.transform(df), np.full(len(df), interval, dtype=np.float32)])
        c = self.booster.predict(X, num_iteration=self.rounds, pred_contrib=True)
        return c.reshape(len(df), K + 1, -1)[:, cls, :]


class DTLogit:
    """Additive multinomial-logit hazards: interval dummies + one-hot categories + standardised numerics."""
    def __init__(self, C=1.0, cat=CAT, num=NUM, tol=1e-4, max_iter=300):
        self.C, self.cat, self.num, self.tol, self.max_iter = C, list(cat), list(num), tol, max_iter

    def _design(self, df, itv, fit=False):
        from sklearn.preprocessing import OneHotEncoder
        import scipy.sparse as sp
        num = df[self.num].astype(float)
        if fit:
            self.med = num.median(); self.mu = num.fillna(self.med).mean(); self.sd = num.fillna(self.med).std() + 1e-9
            self.ohe = OneHotEncoder(handle_unknown='ignore', min_frequency=20, dtype=np.float32).fit(df[self.cat])
        miss = num[['age_years', 'weight_kg', 'notice_lag']].isna().astype(np.float32).values
        z = ((num.fillna(self.med) - self.mu) / self.sd).values.astype(np.float32)
        z = np.column_stack([z, z[:, :3] ** 2, miss])            # quadratic age / weight terms
        time = sp.csr_matrix((np.ones(len(itv), np.float32), (np.arange(len(itv)), itv)), shape=(len(itv), J))
        return sp.hstack([time, sp.csr_matrix(z), self.ohe.transform(df[self.cat])], format='csr')

    def fit(self, df, y, valid=None):
        from sklearn.linear_model import LogisticRegression
        idx, itv, lab = expand(*y)
        X = self._design(df.iloc[idx], itv, fit=True)
        self.clf = LogisticRegression(C=self.C, max_iter=self.max_iter, tol=self.tol, fit_intercept=False).fit(X, lab)
        return self

    def nll(self, df, y):
        from sklearn.metrics import log_loss
        idx, itv, lab = expand(*y)
        return log_loss(lab, self._proba(self._design(df.iloc[idx], itv)), labels=np.arange(K + 1))

    def _proba(self, X):
        out = np.zeros((X.shape[0], K + 1))                 # causes absent from training get hazard 0
        out[:, self.clf.classes_] = self.clf.predict_proba(X)
        return out

    def hazard(self, df):
        n = len(df)
        X = self._design(df.iloc[np.repeat(np.arange(n), J)], np.tile(np.arange(J), n))
        return self._proba(X).reshape(n, J, K + 1)

    def cif(self, df): return cif_from_hazard(self.hazard(df))[0]


class DTMLP:
    """Entity embeddings + MLP soft-max hazards, same person-period likelihood."""
    def __init__(self, epochs=None, width=256, seed=0):
        self.epochs, self.width, self.seed, self.enc = epochs, width, seed, Encoder(min_count=5)

    def _tensors(self, df, itv):
        import torch
        X = self.enc.transform(df)
        nc = len(self.enc.cat)
        cat = torch.tensor(X[:, :nc] + 1, dtype=torch.long)                  # 0 = unseen
        num = X[:, nc:].astype(np.float64)
        miss = np.isnan(num[:, self.miss_cols])
        num = (np.where(np.isnan(num), self.med, num) - self.mu) / self.sd
        return cat, torch.tensor(np.column_stack([num, miss]), dtype=torch.float32), torch.tensor(itv, dtype=torch.long)

    def _build(self):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed)
        sizes = [len(self.enc.maps[c]) + 1 for c in self.enc.cat]
        dims = [min(32, int(np.ceil(s ** 0.5)) + 1) for s in sizes]
        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb = nn.ModuleList([nn.Embedding(a, b) for a, b in zip(sizes, dims)])
                s.time = nn.Embedding(J, 8)
                d = sum(dims) + 8 + len(self.enc.num) + len(self.miss_cols)
                s.net = nn.Sequential(nn.Linear(d, self.width), nn.SiLU(), nn.Dropout(0.1),
                                      nn.Linear(self.width, self.width), nn.SiLU(), nn.Dropout(0.1),
                                      nn.Linear(self.width, K + 1))
            def forward(s, cat, num, itv):
                e = [m(cat[:, i]) for i, m in enumerate(s.emb)]
                return s.net(torch.cat(e + [s.time(itv), num], 1))
        return Net()

    def fit(self, df, y, valid=None):
        import torch, torch.nn.functional as F
        self.enc.fit(df)
        num = df[self.enc.num].astype(float)
        self.med = num.median().values; filled = num.fillna(num.median())
        self.mu, self.sd = filled.mean().values, filled.std().values + 1e-9
        self.miss_cols = [self.enc.num.index(c) for c in ['age_years', 'weight_kg', 'notice_lag']]
        idx, itv, lab = expand(*y)
        cat, numt, it = self._tensors(df.iloc[idx], itv); lab = torch.tensor(lab, dtype=torch.long)
        if valid is not None:
            vi, vt, vl = expand(*valid[1]); vcat, vnum, vit = self._tensors(valid[0].iloc[vi], vt)
            vl = torch.tensor(vl, dtype=torch.long)
        self.net = self._build()
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        max_ep = self.epochs or 30
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=max_ep * (len(lab) // 4096 + 1))
        best, best_state, bad = np.inf, None, 0
        gen = torch.Generator().manual_seed(self.seed)
        for ep in range(max_ep):
            self.net.train()
            perm = torch.randperm(len(lab), generator=gen)
            for b in perm.split(4096):
                opt.zero_grad(); F.cross_entropy(self.net(cat[b], numt[b], it[b]), lab[b]).backward(); opt.step(); sched.step()
            if valid is not None and self.epochs is None:
                self.net.eval()
                with torch.no_grad():
                    v = float(np.mean([F.cross_entropy(self.net(vcat[b], vnum[b], vit[b]), vl[b]).item()
                                       for b in torch.arange(len(vl)).split(65536)]))
                if v < best - 1e-5: best, bad, self.best_epoch = v, 0, ep + 1; best_state = {k: t.clone() for k, t in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 4: break
        if best_state is not None: self.net.load_state_dict(best_state); self.valid_nll = best
        return self

    def hazard(self, df):
        import torch
        n = len(df); out = []
        self.net.eval()
        with torch.no_grad():
            for s in range(0, n, 20000):
                part = df.iloc[s:s + 20000]; m = len(part)
                cat, num, it = self._tensors(part.iloc[np.repeat(np.arange(m), J)], np.tile(np.arange(J), m))
                out.append(torch.softmax(self.net(cat, num, it), 1).numpy().reshape(m, J, K + 1))
        return np.concatenate(out)

    def cif(self, df): return cif_from_hazard(self.hazard(df))[0]


class BinaryGBM:
    """Direct classifier for 'adopted within h days'.

    mode='complete'  : train only on animals whose h-day label is fully known at the cut-off
    mode='naive'     : keep everyone and label not-yet-adopted animals as negatives
    """
    def __init__(self, horizon, mode='complete', rounds=None, **params):
        self.h, self.mode, self.rounds, self.enc = horizon, mode, rounds, Encoder()
        self.params = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
                           feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=10,
                           cat_l2=10, max_cat_to_onehot=4, num_threads=THREADS, verbose=-1, seed=0)
        self.params.update(params)

    def _xy(self, df, y):
        days, cause, follow = map(np.asarray, y)
        label = ((cause == 1) & (days <= follow) & (days <= self.h)).astype(int)
        # 'complete': only animals taken in at least h days before the cut-off have a known label.
        # (Adding recent animals whose event was already observed would select on the outcome.)
        keep = (follow >= self.h) if self.mode == 'complete' else np.ones(len(df), bool)
        return self.enc.transform(df)[keep], label[keep]

    def fit(self, df, y, valid=None):
        """Rows must be in chronological order: the last 15 % of usable rows select the number of rounds,
        then the model is refitted on all usable rows."""
        self.enc.fit(df)
        X, lab = self._xy(df, y)
        self.n_train = len(lab)
        if len(lab) < 500 or lab.min() == lab.max():
            self.booster, self.const = None, float(lab.mean()) if len(lab) else 0.0; return self
        cat = list(range(len(self.enc.cat)))
        if self.rounds is None:
            cut = int(len(lab) * 0.85)
            d = lgb.Dataset(X[:cut], lab[:cut], categorical_feature=cat, free_raw_data=False)
            if lab[cut:].min() != lab[cut:].max() and lab[:cut].min() != lab[:cut].max():
                b = lgb.train(self.params, d, 3000, valid_sets=[lgb.Dataset(X[cut:], lab[cut:], reference=d)],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
                self.rounds = max(b.best_iteration, 10)
            else:
                self.rounds = 200
        self.booster = lgb.train(self.params, lgb.Dataset(X, lab, categorical_feature=cat), self.rounds)
        return self

    def predict(self, df):
        if self.booster is None: return np.full(len(df), self.const)
        return self.booster.predict(self.enc.transform(df), num_iteration=self.rounds)


def labels_asof(df, cutoff):
    """(days, cause, follow) as they would be known on `cutoff` (administrative censoring)."""
    follow = np.minimum((pd.Timestamp(cutoff) - df.intake).dt.days.values - 1, 180)
    days = df.days.values
    cause = np.where((df.cause_final.values > 0) & (days <= follow), df.cause_final.values, 0)
    return days, cause, follow
