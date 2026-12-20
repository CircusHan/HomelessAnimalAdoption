"""Experiment B — which inputs matter, and are the conclusions robust to label/feature doubts?

All variants use the main model class (DT-GBM, chosen hyper-parameters), early stopping on the
temporal validation split, refit on train + valid, evaluation on the 2025 test intakes.
  B1 tabular feature groups (drop-one / animal-only)
  B2 description text  : char 2-4-gram TF-IDF -> SVD(32) fitted on training rows, outcome words masked
  B3 intake photo      : frozen SigLIP 2 embedding -> PCA(32) fitted on training rows, compared on
                         the *same* animals (regions whose photo collection is complete)
  B4 label sensitivity : agency batch-edited records removed from training and test
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import HORIZONS, event_by, brier, cluster_bootstrap
import models
from models import labels_asof, CAT, NUM
from train_eval import load, V2, T0
from evaluate import fast_auc, ci

HJ = list(HORIZONS.values())
ANIMAL_CAT, ANIMAL_NUM = ['species', 'breed', 'sex', 'neuter'], [c for c in NUM if c not in ('month', 'dow', 'notice_lag', 'agency_load_30d')]


def run(d, cat=CAT, num=NUM, extra=None, params=None, keep=None):
    """extra: optional (n_rows, p) array aligned with d.  Returns test predictions (n_test, 3, K)."""
    if keep is not None:
        d = d[keep]; extra = None if extra is None else extra[keep.values]
    idx = {s: np.flatnonzero((d.split == s).values) for s in ['train', 'valid']}
    idx['dev'] = np.flatnonzero(d.split.isin(['train', 'valid']).values); idx['test'] = np.flatnonzero(d.split.str.startswith('test').values)
    part = lambda s: d.iloc[idx[s]]; ex = lambda s: None if extra is None else extra[idx[s]]
    m = models.DTGBM(cat, num, **params).fit(part('train'), labels_asof(part('train'), T0), valid=(part('valid'), labels_asof(part('valid'), T0)),
                                             extra=ex('train'), valid_extra=ex('valid'))
    m2 = models.DTGBM(cat, num, rounds=m.rounds, **params).fit(part('dev'), labels_asof(part('dev'), T0), extra=ex('dev'))
    return part('test'), m2.cif(part('test'), ex('test'))[:, HJ, :], m.valid_nll


def score(te, cif, boots=None, ref=None):
    out = {}
    for grp in ['test_seen', 'test_unseen']:
        m = (te.split == grp).values; out[grp] = {'n': int(m.sum())}
        for i, h in enumerate(HORIZONS):
            y = event_by(te.days, te.cause, h)[m]; p = cif[m, i, 0]
            out[grp][str(h)] = {'brier': brier(p, y), 'auc': fast_auc(p, y)}
            if ref is not None:
                q = ref[m, i, 0]
                bs = np.array([[np.mean((p[b] - y[b]) ** 2) - np.mean((q[b] - y[b]) ** 2), fast_auc(p[b], y[b]) - fast_auc(q[b], y[b])]
                               for b in cluster_bootstrap(te.agency.values[m], 500, seed=3)])
                out[grp][str(h)].update(d_brier=float(bs[:, 0].mean()), d_brier_ci=ci(bs[:, 0]), d_auc_ci=ci(bs[:, 1]),
                                        d_brier_point=brier(p, y) - brier(q, y), d_auc_point=fast_auc(p, y) - fast_auc(q, y))
    return out


def text_features(d):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    tr = (d.split == 'train').values
    tf = TfidfVectorizer(analyzer='char', ngram_range=(2, 4), max_features=20000, min_df=5, sublinear_tf=True, dtype=np.float32)
    Xtr = tf.fit_transform(d.text[tr]); svd = TruncatedSVD(32, random_state=0).fit(Xtr)
    return svd.transform(tf.transform(d.text)).astype(np.float32)


def photo_features(d):
    from sklearn.decomposition import PCA
    ids, embs = [], []
    for p in sorted((V2 / 'artifacts/photo_emb').glob('part_*.npz')):
        z = np.load(p, allow_pickle=True); ids.append(z['ids']); embs.append(z['emb'])
    emb = pd.DataFrame(np.concatenate(embs).astype(np.float32), index=np.concatenate(ids))
    emb = emb[~emb.index.duplicated()]
    has = d.animal_id.isin(emb.index)
    E = emb.reindex(d.animal_id[has]).values
    pca = PCA(32, random_state=0).fit(E[(d.split[has] == 'train').values])
    out = np.full((len(d), 32), np.nan, dtype=np.float32); out[has.values] = pca.transform(E)
    return out, has


def main(which):
    d = load(); sel = json.loads((V2 / 'results/selection.json').read_text())['gbm']['chosen']
    params = dict(num_leaves=sel['num_leaves'], min_data_in_leaf=sel['min_data_in_leaf'])
    path = V2 / 'results/exp_ablation.json'
    out = json.loads(path.read_text()) if path.exists() else {}
    save = lambda: path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if 'tab' in which:
        te, base, nll = run(d, params=params)
        out['full'] = {**score(te, base), 'valid_nll': nll}
        variants = {'animal only': (ANIMAL_CAT, ANIMAL_NUM),
                    'no agency id': ([c for c in CAT if c != 'agency'], NUM),
                    'no geography (agency, org, sido)': (ANIMAL_CAT, NUM),
                    'no shelter-process (load, notice lag, calendar)': (CAT, ANIMAL_NUM),
                    'no neuter status': ([c for c in CAT if c != 'neuter'], NUM),
                    'no breed / colour / weight / age': (['species', 'sex', 'neuter', 'sido', 'org', 'agency'], ['month', 'dow', 'notice_lag', 'agency_load_30d'])}
        for name, (cat, num) in variants.items():
            _, cif, nll = run(d, cat, num, params=params)
            out[name] = {**score(te, cif, ref=base), 'valid_nll': nll}; print(name, out[name]['test_seen']['90'], flush=True); save()
    if 'text' in which:
        te, base, _ = run(d, params=params)
        T = text_features(d)
        _, cif, nll = run(d, extra=T, params=params)
        out['+ text'] = {**score(te, cif, ref=base), 'valid_nll': nll}; print('text', out['+ text']['test_seen']['90'], flush=True); save()
    if 'batch' in which:
        keep = ~d.agency_batch
        te, base, _ = run(d, params=params, keep=keep)
        out['sensitivity: agency batch edits removed'] = {**score(te, base), 'removed_dev': int((d.agency_batch & d.split.isin(['train', 'valid'])).sum()),
                                                         'removed_test': int((d.agency_batch & d.split.str.startswith('test')).sum())}
        aj = models.AJ().fit(d[keep & d.split.isin(['train', 'valid'])], labels_asof(d[keep & d.split.isin(['train', 'valid'])], T0)).cif(te)[:, HJ, :]
        out['sensitivity: agency batch edits removed']['aj'] = score(te, aj); save()
    if 'photo' in which:
        Pm, has = photo_features(d)
        cover = d.assign(has=has).groupby('sido').has.mean()
        regions = cover[cover > 0.9].index.tolist()
        keep = has & d.sido.isin(regions)
        T = text_features(d)
        te, base, n0 = run(d, params=params, keep=keep)
        res = {'regions': regions, 'n_dev': int((keep & d.split.isin(['train', 'valid'])).sum()), 'tabular': {**score(te, base), 'valid_nll': n0}}
        for name, X in [('+ photo', Pm), ('+ text', T), ('+ photo + text', np.column_stack([Pm, T]))]:
            _, cif, nll = run(d, extra=X, params=params, keep=keep)
            res[name] = {**score(te, cif, ref=base), 'valid_nll': nll}; print(name, res[name]['test_seen']['90'], flush=True)
        _, cif, nll = run(d, ANIMAL_CAT, ANIMAL_NUM, params=params, keep=keep)
        res['animal only'] = {**score(te, cif, ref=base), 'valid_nll': nll}
        _, cif, nll = run(d, ANIMAL_CAT, ANIMAL_NUM, extra=Pm, params=params, keep=keep)
        res['animal only + photo'] = {**score(te, cif, ref=base), 'valid_nll': nll}
        out['photo_matched'] = res; save()


if __name__ == '__main__':
    main(sys.argv[1:] or ['tab', 'text', 'batch'])
