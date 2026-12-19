"""Export the repository's trained Cox model and research examples; no retraining."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from features_kr import FeaturizerKR
from models import CoxPH
out = ROOT / 'web/data'
out.mkdir(exist_ok=True)
z = np.load(ROOT / 'results/kr/cox_model.npz', allow_pickle=False)
meta = json.loads(str(z['meta']))
model = {k: z[k].tolist() for k in ('w', 'times', 'H0', 'names')}
model['meta'] = meta
model['source'] = 'results/kr/cox_model.npz'
(out / 'model.json').write_text(json.dumps(model, ensure_ascii=False), encoding='utf-8')
df = pd.read_csv(ROOT / 'data/test_samples_kr.csv', dtype={'animal_id': str}).fillna('')
# Free text is not used by the primary model; do not republish historical behavior claims.
records = df.drop(columns=['special_mark']).to_dict(orient='records')
(out / 'animals.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
fz = FeaturizerKR.from_state(meta)
cox = CoxPH()
cox.w, cox.times, cox.H0 = z['w'], z['times'], z['H0']
X = fz.transform(df)
expected = {'features': X.tolist(), 'probabilities': (1-cox.survival(X, np.array([30.,90.,180.]))).tolist()}
(ROOT/'web/tests/model-reference.json').write_text(json.dumps(expected), encoding='utf-8')
print(f'Exported {len(records)} research samples and {len(model["w"])} model coefficients.')
