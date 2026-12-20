"""Check the public model report and its integration into the notebook."""
import json
import math
from pathlib import Path
import statistics
import unittest

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / 'web/data/science_models.json'


class PublicModelReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(ARTIFACT.read_text(encoding='utf-8'))

    def test_contains_executed_model_evidence(self):
        for field in ['meta', 'performance', 'importance', 'verification',
                      'history', 'selection', 'protocol', 'feature_groups']:
            with self.subTest(field=field):
                self.assertTrue(self.report[field])

    def test_public_report_contains_no_individual_record_keys(self):
        forbidden = {'animal_id', 'desertionNo', 'care_id', 'care_name',
                     'special_mark', 'special_mark_clean', 'careTel', 'careAddr'}

        def walk(value):
            if isinstance(value, dict):
                self.assertFalse(forbidden.intersection(value), forbidden.intersection(value))
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(self.report)

    def test_download_report_contains_same_model_snapshot(self):
        from web.science_notebook import build_notebook, load_report

        report = load_report()
        self.assertEqual(report['models'], self.report)
        notebook = json.loads(build_notebook(report))
        code = [''.join(cell['source']) for cell in notebook['cells']
                if cell['cell_type'] == 'code']
        self.assertTrue(any('models' in source for source in code))
        for index, source in enumerate(code):
            compile(source, f'model-notebook-cell-{index}', 'exec')

    def test_model_cohorts_and_data_match_the_eda_snapshot(self):
        eda = json.loads((ROOT / 'web/data/science_notebook.json').read_text())
        meta = self.report['meta']
        self.assertEqual(meta['data_sha256'], eda['meta']['master_sha256'])
        self.assertEqual(meta['source_rows'], eda['meta']['source_rows'])
        self.assertEqual(meta['eligible_rows'], eda['meta']['eligible_rows'])
        self.assertEqual(meta['final_train'], meta['split_counts']['train'] + meta['split_counts']['validation'])
        expected = {(split, model) for split in ['test_seen', 'test_heldout']
                    for model in ['AJ', 'logistic', 'hist_boost', 'nn_tabular_raw']}
        self.assertEqual({(row['split'], row['model']) for row in self.report['performance']}, expected)
        for row in self.report['performance']:
            self.assertEqual(row['horizon'], 90)
            self.assertEqual(row['n'], meta['split_counts'][row['split']])
            for score in ['brier', 'auc', 'logloss']:
                self.assertTrue(math.isfinite(row[score]))

    def test_permutation_baseline_and_degradation_match_reported_performance(self):
        metrics = {(row['split'], row['model']): row for row in self.report['performance']}
        groups = {row['feature'] for row in self.report['feature_groups']}
        observed = set()
        for row in self.report['importance']:
            key = row['split'], row['model']
            base = metrics[key]
            observed.add((*key, row['feature']))
            self.assertEqual(row['n'], base['n'])
            self.assertAlmostEqual(row['baseline_brier'], base['brier'], places=10)
            self.assertAlmostEqual(row['baseline_auc'], base['auc'], places=10)
            self.assertAlmostEqual(row['permuted_brier_mean'] - base['brier'], row['delta_mean'], places=10)
            self.assertEqual(len(row['deltas']), row['repeats'])
            self.assertAlmostEqual(sum(row['deltas']) / row['repeats'], row['delta_mean'], places=10)
            self.assertAlmostEqual(statistics.stdev(row['deltas']), row['delta_std'], places=10)
            self.assertLessEqual(row['delta_min'], row['delta_mean'] + 1e-12)
            self.assertGreaterEqual(row['delta_max'], row['delta_mean'] - 1e-12)
            if row['model'] == 'AJ':
                self.assertAlmostEqual(row['delta_mean'], 0, places=12)
        self.assertEqual(observed, {(*key, group) for key in metrics for group in groups})
        self.assertEqual(len(self.report['importance']), len(observed))
        self.assertEqual(sum(row['transformed_columns_count'] for row in self.report['feature_groups']),
                         self.report['meta']['feature_count'])

    def test_model_selection_uses_recorded_validation_minimum(self):
        selection = self.report['selection']
        for model in ['logistic', 'hist_boost']:
            recorded = selection[model]
            best = min(recorded['candidates'], key=lambda row: row['validation_brier'])
            self.assertEqual(recorded['selected_parameter'], best['parameter'])
        neural = selection['neural']
        self.assertEqual(neural['chosen'], min(neural['candidates'], key=lambda row: row['validation_brier_90']))
        self.assertGreater(neural['chosen']['epochs'], 0)
        self.assertLessEqual(neural['chosen']['epochs'], self.report['protocol']['max_epochs'])

    def test_model_choice_explanation_uses_validation_not_test_ranking(self):
        from copy import deepcopy
        from web.notebook_models import _validation_assessment

        text = _validation_assessment(self.report)
        selected = self.report['selection']
        for model in ['logistic', 'hist_boost']:
            value = min(row['validation_brier'] for row in selected[model]['candidates'])
            self.assertIn(f'{value:.6f}', text)
        self.assertIn('**히스토그램 부스팅** 후보의 값이 가장 낮아', text)
        changed = deepcopy(self.report)
        for row in changed['performance']:
            row['brier'] = 0 if row['model'] == 'nn_tabular_raw' else 1
        self.assertEqual(_validation_assessment(changed), text)
        for row in changed['selection']['logistic']['candidates']:
            row['validation_brier'] = .01
        self.assertIn('**로지스틱** 후보의 값이 가장 낮아', _validation_assessment(changed))
        self.assertIn('최종 3-seed 앙상블의 검증값은 기록하지 않았으므로', text)
        self.assertIn('정형 신경망 · seed 0 0.156943', text)
        self.assertNotIn('정형 신경망 앙상블 0.156943', text)

    def test_censoring_explanation_distinguishes_complete_and_incomplete_cohorts(self):
        import pandas as pd
        from web.notebook_models import _censoring_context

        frame = pd.DataFrame(self.report['performance'])
        frame = frame[frame['split'] == 'test_seen'].copy()
        text = _censoring_context(frame)
        self.assertIn('16,694건 모두', text)
        self.assertIn('가중치는 모두 1', text)
        self.assertIn('추가 이득을 입증하지는 않습니다', text)
        frame['known'] = frame['n'] - 1
        frame['effective_n'] = frame['n'] - 2
        changed = _censoring_context(frame)
        self.assertIn('16,693건', changed)
        self.assertNotIn('가중치는 모두 1', changed)

    def test_download_preserves_review_qualifiers_and_budget_limits(self):
        from web.notebook_models import (
            append_model_notebook_cells, _validation_assessment, _comparison_scope,
            TRAIN_CAUTION, TRIAL_SCOPE,
        )

        markdown = []
        append_model_notebook_cells(self.report, markdown.append, lambda source: None)
        text = '\n'.join(markdown)
        for expected in [_validation_assessment(self.report), _comparison_scope(self.report),
                         TRAIN_CAUTION, TRIAL_SCOPE]:
            self.assertIn(expected, text)
        self.assertIn('각각 2·2·2개', text)
        self.assertIn('가중치가 모두 1인 현재 시험에서는 전체 산술평균과 같습니다', text)
        self.assertNotIn('단순 전체 산술평균이 아닙니다', text)

    def test_training_history_records_validation_and_every_refit_seed(self):
        history = self.report['history']
        selected = self.report['selection']['neural']['chosen']
        for width in self.report['protocol']['neural_width_candidates']:
            validation = [row for row in history if row['phase'] == 'selection' and row['width'] == width]
            self.assertTrue(validation)
            self.assertTrue(all(math.isfinite(row['validation_nll']) for row in validation))
        for seed in self.report['protocol']['seeds']:
            refit = [row for row in history if row['phase'] == 'refit' and row['seed'] == seed]
            self.assertEqual([row['epoch'] for row in refit], list(range(1, selected['epochs'] + 1)))
            self.assertTrue(all(row['width'] == selected['width'] for row in refit))
            self.assertTrue(all(math.isfinite(row['train_nll']) for row in refit))

    def test_checkpoint_verification_covers_all_evaluation_models_and_rows(self):
        metrics = {(row['split'], row['model']): row for row in self.report['performance']}
        self.assertEqual({(row['split'], row['model']) for row in self.report['verification']}, set(metrics))
        for row in self.report['verification']:
            self.assertTrue(row['passed'])
            self.assertEqual(row['checked_rows'], metrics[(row['split'], row['model'])]['n'])
            self.assertLessEqual(row['max_prediction_difference'], 1e-7)
            self.assertLessEqual(row['brier_difference'], 1e-9)


class ModelNotebookScreenTests(unittest.TestCase):
    def test_model_sections_render_in_existing_notebook(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30)
        app.query_params['page'] = 'notebook'
        app.run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        headings = '\n'.join(item.value for item in [*app.header, *app.subheader])
        self.assertIn('학습', headings)
        self.assertIn('성능', headings)
        self.assertIn('예측', headings)
        self.assertEqual(len(app.get('iframe')), 0)

    def test_model_and_importance_selectors_remain_usable(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30)
        app.query_params['page'] = 'notebook'
        app.run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        for key, value in [('model_split', 'test_heldout'),
                           ('importance_split', 'test_heldout'),
                           ('importance_model', 'hist_boost'),
                           ('importance_model', 'nn_tabular_raw'),
                           ('importance_model', 'AJ')]:
            app.selectbox(key=key).select(value).run()
            self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])
        training = app.selectbox(key='training_run')
        training.select_index(len(training.options) - 1).run()
        self.assertEqual(len(app.exception), 0, [item.message for item in app.exception])


if __name__ == '__main__':
    unittest.main()
