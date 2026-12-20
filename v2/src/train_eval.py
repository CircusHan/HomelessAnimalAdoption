"""Stage 2 — main experiment.  Train every candidate on information available on T0 = 2025-01-01
(labels censored at T0), select hyper-parameters on the temporal validation split, refit on
train + valid, and predict the 2025 test intakes (complete 180-day follow-up).

Usage: python train_eval.py [aj gbm mlp binary logit]   (stages are independent processes because
PyTorch and LightGBM ship separate OpenMP runtimes that dead-lock when both train in one process)
Outputs: artifacts/pred/<model>.npy, artifacts/model_gbm.pkl, results/selection.json
"""
import json, os, pickle, sys, time
if 'mlp' in sys.argv:            # load PyTorch's OpenMP runtime first; importing LightGBM first seg-faults on macOS
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
    import torch
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import J, K, HORIZONS, expand
import models
from models import labels_asof

V2 = Path(__file__).resolve().parents[1]
T0 = '2025-01-01'
HJ = list(HORIZONS.values())
PRED = V2 / 'artifacts/pred'
SEL = V2 / 'results/selection.json'
GRID = [dict(num_leaves=15, min_data_in_leaf=100), dict(num_leaves=31, min_data_in_leaf=100),
        dict(num_leaves=31, min_data_in_leaf=400), dict(num_leaves=63, min_data_in_leaf=400)]


def load():
    d = pd.read_parquet(V2 / 'artifacts/episodes.parquet')
    return d[d.eligible].sort_values(['intake', 'animal_id']).reset_index(drop=True)


def update_log(**kw):
    log = json.loads(SEL.read_text()) if SEL.exists() else {}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(log.get(k), dict): log[k].update(v)
        else: log[k] = v
    SEL.write_text(json.dumps(log, indent=1, default=float))


def main(stages):
    d = load(); PRED.mkdir(parents=True, exist_ok=True)
    tr, va = d[d.split == 'train'], d[d.split == 'valid']
    dev = d[d.split.isin(['train', 'valid'])]
    te = d[d.split.str.startswith('test')]
    y_tr, y_va, y_dev = labels_asof(tr, T0), labels_asof(va, T0), labels_asof(dev, T0)
    np.save(PRED / 'animal_id.npy', te.animal_id.values.astype(str))
    update_log(T0=T0, n={'train': len(tr), 'valid': len(va), 'dev': len(dev), 'test': len(te)},
               person_period_rows_dev=int(len(expand(*y_dev)[0])), censored_share_dev=float(np.mean(y_dev[1] == 0)),
               dev_follow_lt_180_share=float(np.mean(y_dev[2] < 180)))
    save = lambda name, a: np.save(PRED / f'{name}.npy', a.astype(np.float32))
    for stage in stages:
        tic = time.time()
        if stage == 'aj':
            save('AJ', models.AJ().fit(dev, y_dev).cif(te)[:, HJ, :])
            _, itv, lab = expand(*y_va)
            update_log(valid_nll={'AJ': float(-np.mean(np.log(models.AJ().fit(tr, y_tr).h[itv, lab] + 1e-12)))})
        if stage == 'gbm':                                     # boosted-tree hazards (main model)
            res = []
            for g in GRID:
                m = models.DTGBM(**g).fit(tr, y_tr, valid=(va, y_va))
                res.append({**g, 'rounds': m.rounds, 'valid_nll': float(m.valid_nll)}); print(res[-1], flush=True)
            best = min(res, key=lambda r: r['valid_nll'])
            gbm = models.DTGBM(num_leaves=best['num_leaves'], min_data_in_leaf=best['min_data_in_leaf'], rounds=best['rounds']).fit(dev, y_dev)
            pickle.dump(gbm, open(V2 / 'artifacts/model_gbm.pkl', 'wb'))
            update_log(gbm={'grid': res, 'chosen': best}, valid_nll={'DT-GBM': best['valid_nll']})
        if stage in ('gbm', 'gbm-predict'):
            gbm = pickle.load(open(V2 / 'artifacts/model_gbm.pkl', 'rb'))
            cif = gbm.cif(te); save('DT-GBM', cif[:, HJ, :]); save('DT-GBM_full', cif)
        if stage == 'mlp':                                     # neural hazards
            mlp = models.DTMLP().fit(tr, y_tr, valid=(va, y_va))
            update_log(mlp={'epochs': mlp.best_epoch, 'valid_nll': mlp.valid_nll}, valid_nll={'DT-MLP': mlp.valid_nll})
            save('DT-MLP', models.DTMLP(epochs=mlp.best_epoch).fit(dev, y_dev).cif(te)[:, HJ, :])
        if stage == 'binary':                                  # censoring-unaware binary targets (adoption only)
            info = {}
            for mode in ['complete', 'naive']:
                out = np.zeros((len(te), 3))
                for i, h in enumerate(HORIZONS):
                    b = models.BinaryGBM(h, mode).fit(dev, y_dev)
                    out[:, i] = b.predict(te); info[f'{mode}@{h}'] = {'n_train': b.n_train, 'rounds': b.rounds}
                save(f'Binary-GBM ({mode})', out)
            update_log(binary=info)
        if stage == 'logit':                                   # additive logit hazards
            sel = {C: models.DTLogit(C=C).fit(tr, y_tr).nll(va, y_va) for C in [0.1, 1.0]}
            bestC = min(sel, key=sel.get)
            update_log(logit={'valid_nll': {str(k): v for k, v in sel.items()}, 'C': bestC}, valid_nll={'DT-Logit': sel[bestC]})
            save('DT-Logit', models.DTLogit(C=bestC).fit(dev, y_dev).cif(te)[:, HJ, :])
        update_log(seconds={stage: round(time.time() - tic, 1)}); print(stage, round(time.time() - tic, 1), flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
