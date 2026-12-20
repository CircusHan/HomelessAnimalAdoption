"""Regressions for visible cleaning evidence and understandable conclusions."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd
import pyarrow as pa
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


def mark_types(spec):
    if isinstance(spec, dict):
        if 'mark' in spec:
            mark = spec['mark']
            yield mark if isinstance(mark, str) else mark['type']
        for value in spec.values():
            yield from mark_types(value)
    elif isinstance(spec, list):
        for value in spec:
            yield from mark_types(value)


class ExplainedNotebookScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30)
        cls.app.query_params['page'] = 'notebook'
        cls.app.run()

    def test_cleaning_chart_keeps_all_three_stages_and_visible_zero_values(self):
        self.assertEqual(len(self.app.exception), 0, [e.message for e in self.app.exception])
        expected = [0, 0, 0, 0, 0, 38, 672, 1254, 2524]
        matching = []
        for chart in self.app.get('vega_lite_chart'):
            for dataset in chart.proto.datasets:
                frame = pa.ipc.open_stream(dataset.data.data).read_pandas()
                if len(frame) != 9:
                    continue
                if any(sorted(frame[column].tolist()) == expected
                       for column in frame.select_dtypes(include='number')):
                    matching.append(json.loads(chart.proto.spec))
        self.assertEqual(len(matching), 1, 'The cleaning chart must retain all 9 field/stage counts, including five zeros.')
        marks = set(mark_types(matching[0]))
        self.assertIn('text', marks, 'Zero counts need explicit labels, not zero-length bars alone.')
        self.assertTrue({'point', 'circle', 'tick'} & marks, 'Zero counts need a visible mark.')

    def test_reading_guides_and_final_conclusions_render(self):
        from web.science_notebook import SECTIONS

        text = '\n'.join(item.value for item in self.app.markdown)
        guides = [item for item in self.app.markdown if item.value.startswith('**읽는 법**')]
        findings = [item for item in self.app.markdown if item.value.startswith('**이 결과는**')]
        self.assertGreaterEqual(len(guides), len(self.app.get('vega_lite_chart')))
        self.assertEqual(len(guides), len(findings))
        self.assertEqual(self.app.header[-1].value, SECTIONS[-1][2])
        for required in ['핵심 발견', '데이터의 한계', '우선할 개선', '프로젝트의 결론']:
            self.assertIn(required, text)

    def test_model_filter_updates_the_explanation_values(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30)
        app.query_params['page'] = 'notebook'
        app.run()
        for split in ['test_seen', 'test_heldout']:
            app.selectbox(key='model_split').select(split).run()
            self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
            models = json.loads((ROOT / 'web/data/science_models.json').read_text())
            best = min((r for r in models['performance'] if r['split'] == split), key=lambda r: r['brier'])
            current = '\n'.join(item.value for item in app.markdown
                                if '현재 선택한 집합의 가장 낮은' in item.value)
            self.assertIn(models['model_labels'][best['model']], current)
            self.assertIn(f"{best['brier']:.5f}", current)


class CleaningAndConclusionEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from web.science_notebook import load_report
        cls.report = load_report()

    def test_missingness_helper_preserves_stage_counts_and_denominators(self):
        from web.science_notebook import missingness_comparison_data, MISSING_STAGES

        rows = self.report['missingness']
        data = missingness_comparison_data(rows)
        expected = {(row['field'], stage): (row[stage], row['total'])
                    for row in rows for stage in MISSING_STAGES}
        actual = {(row['field'], row['stage_key']): (row['count'], row['total'])
                  for row in data.to_dict('records')}
        self.assertEqual(actual, expected)
        self.assertEqual(len(data), len(expected))
        self.assertEqual(int(data['count'].eq(0).sum()), 5)

    def test_conclusion_contains_actual_metrics_and_actionable_limits(self):
        from web.notebook_findings import conclusion_markdown

        text = conclusion_markdown(self.report)
        rows = self.report['models']['performance']
        for model in ['nn_tabular_raw', 'hist_boost']:
            for split in ['test_seen', 'test_heldout']:
                value = next(r['brier'] for r in rows if r['model'] == model and r['split'] == split)
                self.assertIn(f'{value:.4f}', text)
        for required in ['수정일', '입소 당시', '실제 입양·종료일', '재검증',
                         '입양이 늘어난다는 뜻은 아닙니다', '합성']:
            self.assertIn(required, text)

    def test_conclusion_uses_the_report_values(self):
        from web.notebook_findings import conclusion_markdown

        changed = json.loads(json.dumps(self.report))
        for row in changed['models']['performance']:
            if row['split'] == 'test_heldout' and row['model'] == 'hist_boost':
                row['brier'] = .1
        self.assertIn('부스팅 0.1000', conclusion_markdown(changed))


class ModelExplanationValueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = json.loads((ROOT / 'web/data/science_models.json').read_text())

    def test_metric_explanations_follow_each_selected_cohort(self):
        from web.notebook_models import _metric_finding

        performance = pd.DataFrame(self.models['performance'])
        performance['model_label'] = performance['model'].map(self.models['model_labels'])
        winners = []
        for split in ['test_seen', 'test_heldout']:
            frame = performance[performance['split'] == split]
            best = frame.loc[frame['brier'].idxmin()]
            winners.append(best['model'])
            explanation = _metric_finding(frame, 'brier')
            self.assertIn(best['model_label'], explanation)
            self.assertIn(f"{best['brier']:.5f}", explanation)
            baseline = frame.loc[frame['model'] == 'AJ', 'brier'].iloc[0]
            self.assertIn(f"{(baseline - best['brier']) / baseline:.1%}", explanation)
            best_auc = frame.loc[frame['auc'].idxmax()]
            auc_explanation = _metric_finding(frame, 'auc')
            self.assertIn(best_auc['model_label'], auc_explanation)
            self.assertIn(f"{best_auc['auc']:.4f}", auc_explanation)
        self.assertEqual(winners, ['nn_tabular_raw', 'hist_boost'])

    def test_metric_explanation_is_computed_not_frozen_in_prose(self):
        from web.notebook_models import _metric_finding

        frame = pd.DataFrame([
            {'model': 'AJ', 'model_label': '기준 모델', 'brier': .2, 'auc': .5},
            {'model': 'logistic', 'model_label': '바뀐 최적 모델', 'brier': .15, 'auc': .81},
        ])
        result = _metric_finding(frame, 'brier')
        self.assertIn('바뀐 최적 모델', result)
        self.assertIn('0.15000', result)
        self.assertIn('25.0%', result)
        self.assertIn('0.8100', _metric_finding(frame, 'auc'))

    def test_importance_explanation_matches_selected_model_and_cohort(self):
        from web.notebook_models import _importance_finding

        importance = pd.DataFrame(self.models['importance'])
        for split in ['test_seen', 'test_heldout']:
            for model in ['hist_boost', 'nn_tabular_raw']:
                frame = importance[(importance['split'] == split) & (importance['model'] == model)]
                top = frame.loc[frame['delta_mean'].idxmax()]
                explanation = _importance_finding(frame, self.models['model_labels'][model])
                self.assertIn(top['label'], explanation)
                self.assertIn(f"{top['baseline_brier']:.5f}", explanation)
                self.assertIn(f"{top['delta_mean']:+.5f}", explanation)
                self.assertIn(f"{top['delta_std']:.5f}", explanation)


class ExplainedDownloadTests(unittest.TestCase):
    def test_download_includes_the_same_findings_and_reading_guides(self):
        from web.science_notebook import build_notebook, load_report
        from web.notebook_findings import conclusion_markdown, project_context_markdown

        report = load_report()
        document = json.loads(build_notebook(report))
        markdown = '\n'.join(''.join(cell['source']) for cell in document['cells']
                             if cell['cell_type'] == 'markdown')
        self.assertIn(conclusion_markdown(report), markdown)
        self.assertIn(project_context_markdown(report), markdown)
        self.assertIn('정답률이나 오류율이 아닙니다', markdown)
        self.assertIn('정확도가 아닙니다', markdown)
        self.assertIn('셔플', markdown)

    def test_download_runs_all_public_aggregate_code_cells(self):
        from web.science_notebook import build_notebook, load_report

        notebook = build_notebook(load_report())
        document = json.loads(notebook)
        cells = [cell for cell in document['cells'] if cell['cell_type'] == 'code']
        for index, cell in enumerate(cells):
            compile(''.join(cell['source']), f'explained-notebook-cell-{index}', 'exec')
        if all(importlib.util.find_spec(name) is not None for name in ['matplotlib', 'IPython']):
            python = sys.executable
        else:
            python = str(ROOT / '.venv-research/bin/python')
            if not Path(python).exists():
                self.skipTest('Notebook execution requires matplotlib and IPython; syntax was checked.')
        script = """
import contextlib, io, json, sys
document = json.load(sys.stdin)
namespace = {'__name__': '__main__'}
count = 0
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    for index, cell in enumerate(document['cells']):
        if cell['cell_type'] == 'code':
            exec(compile(''.join(cell['source']), f'cell-{index}', 'exec'), namespace)
            count += 1
assert len(namespace['performance']) == 8
assert len(namespace['importance']) == 80
print(count)
"""
        env = dict(os.environ, MPLBACKEND='Agg',
                   MPLCONFIGDIR=str(Path(tempfile.gettempdir()) / 'homeless-notebook-test-mpl'))
        run = subprocess.run([python, '-c', script], input=notebook,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             env=env, cwd=ROOT, timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr.decode())
        self.assertEqual(int(run.stdout), len(cells))


if __name__ == '__main__':
    unittest.main()
