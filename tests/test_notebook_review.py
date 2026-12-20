"""Review evidence must be complete, aligned, and visible in both deliverables."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from web.science_notebook import load_report, build_notebook
from web.notebook_review import review_markdown

ROOT = Path(__file__).resolve().parents[1]


class ReviewEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load_report()

    def test_split_accounting_and_all_primary_test_weights_are_explicit(self):
        review = self.report['review']
        self.assertEqual(sum(r['n'] for r in review['split_accounting']), self.report['meta']['source_rows'])
        coverage = review['evaluation_coverage']
        self.assertEqual(coverage['primary_test_n'] + coverage['omitted_test_n'], coverage['eligible_test_window_n'])
        for row in review['horizon_diagnostics']:
            self.assertEqual(row['n'], row['adoption_by_90'] + row['competing_by_90'] + row['no_event_by_90'] + row['censored_before_90'])
            if row['cohort'] in ('validation', 'final_fit', 'test_seen', 'test_heldout'):
                self.assertTrue(row['weights_all_one'])
                self.assertEqual(row['max_weight'], 1)
        text = review_markdown(self.report)
        self.assertIn(f"{coverage['omitted_test_n']:,}", text)
        self.assertIn('전체 수집본', text)
        self.assertIn('사후 진단', text)

    def test_pairwise_intervals_match_original_model_point_differences(self):
        metrics = {(r['split'], r['model']): r['brier'] for r in self.report['models']['performance']}
        for row in self.report['review']['pairwise_comparisons']:
            self.assertAlmostEqual(row['delta'], metrics[row['split'], row['model']] - metrics[row['split'], row['reference']], places=12)
            self.assertIn(f"{row['delta']:+.5f}", review_markdown(self.report))
            self.assertTrue(row['posthoc'])
        nn = [r for r in self.report['review']['pairwise_comparisons'] if r['model'] == 'nn_tabular_raw']
        self.assertTrue(all(r['lo'] < 0 < r['hi'] for r in nn))

    def test_sensitivity_is_validation_only_and_explains_confounding(self):
        sensitivity = self.report['sensitivity']
        self.assertFalse(sensitivity['protocol']['test_evaluated'])
        self.assertFalse(sensitivity['protocol']['parameter_search_performed'])
        self.assertEqual({r['evaluation_split'] for r in sensitivity['performance']}, {'validation'})
        text = review_markdown(self.report)
        for row in sensitivity['performance']:
            self.assertIn(f"{row['brier']:.5f}", text)
        for required in ['계절 구성', '분리할 수 없습니다', '이미 설정 선택에 사용한', '3시드 앙상블이 아닙니다']:
            self.assertIn(required, text)
        self.assertIn('정형 신경망 · seed 0', text)
        changed = copy.deepcopy(self.report)
        changed['sensitivity']['performance'][0]['brier'] = .12345
        self.assertIn('0.12345', review_markdown(changed))

    def test_review_rejects_mixed_model_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for name in ['science_notebook.json', 'science_models.json', 'science_review.json', 'science_sensitivity.json']:
                (target / name).write_bytes((ROOT / 'web/data' / name).read_bytes())
            review = json.loads((target / 'science_review.json').read_text())
            review['meta']['models_sha256'] = 'different'
            (target / 'science_review.json').write_text(json.dumps(review))
            with patch('web.science_notebook.REPORT_PATH', target / 'science_notebook.json'):
                with self.assertRaisesRegex(ValueError, 'different snapshots'):
                    load_report()

    def test_public_supplements_do_not_export_record_fields(self):
        forbidden = {'animal_id', 'care_id', 'care_name', 'special_mark', 'special_mark_clean', 'predictions'}
        def visit(obj):
            if isinstance(obj, dict):
                self.assertFalse(forbidden.intersection(obj))
                for value in obj.values():
                    visit(value)
            elif isinstance(obj, list):
                for value in obj:
                    visit(value)
        visit(self.report['review'])
        visit(self.report['sensitivity'])

    def test_review_is_visible_and_download_uses_identical_review(self):
        app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=30)
        app.query_params['page'] = 'notebook'
        app.run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        text = '\n'.join(item.value for item in app.markdown)
        self.assertIn('리뷰 판정', text)
        self.assertIn('58,894', text)
        self.assertIn('설계 검토와 검증 근거', [item.value for item in app.header])
        notebook = json.loads(build_notebook(self.report))
        md = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'markdown')
        self.assertIn(review_markdown(self.report), md)


if __name__ == '__main__':
    unittest.main()
