"""Export the aggregate v2 results shown on the website's research page -> web/data/v2_summary.json,
and the aggregates behind the notebook's model chapters -> web/data/v2_notebook.json.
Only aggregates from v2/results/*.json are written; no row-level data."""
import json
from pathlib import Path
V2 = Path(__file__).resolve().parents[1]
R = lambda n: json.loads((V2 / 'results' / n).read_text())
MODELS = [('AJ', '집단 기준선 · AJ'), ('DT-Logit', '가법 로짓 위험률 (DT-Logit)'), ('DT-MLP', '신경망 위험률 (DT-MLP)'), ('DT-GBM', '부스팅 위험률 (DT-GBM) · 채택'),
          ('Binary-GBM (complete)', '이진 분류 · 완전관측만'), ('Binary-GBM (naive)', '이진 분류 · 미종료=음성')]


def main():
    A, S, M, Y = R('data_audit.json'), R('selection.json'), R('metrics_main.json'), R('synthetic.json')
    out = {'version': 'v2_dtgbm_20261220', 'model': 'DT-GBM', 'page': 'https://homeless.streamlit.app/?page=prognosis',
           'dataset': {'rows': A['source_rows'], 'eligible': A['eligible'], 'excluded': A['excluded_bulk']},
           'training': {'dev': S['n']['dev'], 'test': S['n']['test'], 'cutoff': '2025-01-01', 'num_leaves': S['gbm']['chosen']['num_leaves'], 'rounds': S['gbm']['chosen']['rounds']},
           'splits': [], 'synthetic': {'rows': 100000, 'c2st_auc': Y['fidelity']['synthetic']['c2st_auc']}}
    for key, label in [('test_seen', '2025년 입소 · 학습에 포함된 보호소'), ('test_unseen', '2025년 입소 · 학습에서 제외한 보호소')]:
        G = M[key]; ad = G['adoption']; d = ad['90']['AJ']['gbm_minus_this']
        out['splits'].append({'key': key, 'label': label, 'n': G['n'], 'agencies': G['agencies'], 'adoption_rate_90': G['adoption_rate']['90'] if isinstance(G['adoption_rate'], dict) else None,
                              'rows': [{'model': m, 'label': lab, 'brier30': ad['30'][m]['brier'], 'brier90': ad['90'][m]['brier'], 'brier180': ad['180'][m]['brier'],
                                        'auc90': ad['90'][m]['auc'], 'ece90': ad['90'][m]['ece']} for m, lab in MODELS],
                              'gbm_vs_aj_90': {'delta': d['brier'], 'lo': d['brier_ci'][0], 'hi': d['brier_ci'][1]},
                              'euthanasia_top20': {'base_rate': G['triage']['base_rate'], **G['triage']['DT-GBM']['top20%']}})
    notebook = {'meta': {'version': out['version'], 'model': out['model']}, 'audit': A, 'selection': S, 'metrics': M,
                'structure': R('exp_structure.json'), 'ablation': R('exp_ablation.json'), 'synthetic': Y, 'simulation': R('simulation.json')}
    (V2.parent / 'web/data/v2_notebook.json').write_text(json.dumps(notebook, ensure_ascii=False, allow_nan=False))
    path = V2.parent / 'web/data/v2_summary.json'; path.write_text(json.dumps(out, ensure_ascii=False, indent=1)); print('saved', path)


if __name__ == '__main__':
    main()
