"""Stage 5 — export what the demo app needs: model, option lists, synthetic in-care animals.
No real notice is shipped with the app; the demo list is drawn from the synthetic generator."""
import json, pickle, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_eval import load, V2
from synth import to_model_frame

def main():
    out = V2 / 'app/model'; out.mkdir(parents=True, exist_ok=True)
    shutil.copy(V2 / 'artifacts/model_gbm.pkl', out / 'model_gbm.pkl')
    d = load(); dev = d[d.split.isin(['train', 'valid'])]
    ag = dev.groupby('agency').agg(name=('agency_name', lambda s: s.mode()[0]), sido=('sido', lambda s: s.mode()[0]),
                                   org=('org', lambda s: s.mode()[0]), n=('animal_id', 'size'), load=('agency_load_30d', 'median')).reset_index()
    ag = ag[ag.n >= 200]
    opts = {'agencies': ag.to_dict('records'),
            'breeds': {sp: dev[dev.species == sp].breed.value_counts().index[:40].tolist() for sp in ['개', '고양이']},
            'weight_median': dev.groupby('species').weight_kg.median().to_dict()}
    (out / 'options.json').write_text(json.dumps(opts, ensure_ascii=False))
    syn = pd.read_csv(V2 / 'data_synthetic/synthetic_notices_100k.csv.gz', dtype={'agency': str})
    f, _ = to_model_frame(syn); f = f[f.agency.isin(ag.agency)]
    rng = np.random.default_rng(7)
    demo = f.groupby('agency', group_keys=False).apply(lambda g: g.sample(min(len(g), 40), random_state=1)).reset_index(drop=True)
    demo['days_in_care'] = rng.integers(0, 25, len(demo))
    demo['tag'] = ['S-%05d' % i for i in rng.permutation(len(demo))]
    demo.drop(columns=['cause', 'interval', 'days']).to_csv(out / 'demo_animals.csv', index=False)
    print(len(demo), 'demo animals,', len(ag), 'agencies')

if __name__ == '__main__':
    main()
