"""The notebook's model chapters must show the final (v2) experiment, on the same snapshot as the EDA."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_KEYS = {'desertionNo', 'noticeNo', 'careTel', 'careAddr', 'happenPlace', 'specialMark', 'popfile1', 'popfile2', 'careNm', 'officetel'}


def keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from keys(item)


class FinalModelNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from web.science_notebook import load_report
        cls.report = load_report()
        cls.v2 = cls.report['v2']

    def test_model_evidence_uses_the_same_snapshot_as_the_eda(self):
        meta, audit = self.report['meta'], self.v2['audit']
        self.assertEqual(audit['source_sha256'], meta['source_sha256'])
        self.assertEqual(audit['source_rows'], meta['source_rows'])
        self.assertEqual(audit['eligible'], meta['eligible_rows'])
        self.assertEqual(audit['excluded_bulk'], meta['excluded_rows'])
        self.assertEqual(sum(audit['split_rows'].values()), meta['source_rows'])

    def test_mixed_snapshots_are_rejected(self):
        import web.science_notebook as notebook
        original = notebook.REPORT_PATH.with_name('v2_notebook.json').read_text(encoding='utf-8')
        changed = json.loads(original)
        changed['audit']['source_sha256'] = '0' * 64
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as folder:
            shutil.copy(notebook.REPORT_PATH, Path(folder) / notebook.REPORT_PATH.name)
            (Path(folder) / 'v2_notebook.json').write_text(json.dumps(changed), encoding='utf-8')
            saved, notebook.REPORT_PATH = notebook.REPORT_PATH, Path(folder) / notebook.REPORT_PATH.name
            try:
                with self.assertRaises(ValueError):
                    notebook.load_report()
            finally:
                notebook.REPORT_PATH = saved

    def test_public_aggregates_contain_no_record_fields(self):
        self.assertFalse(PRIVATE_KEYS & set(keys(self.v2)))

    def test_exported_file_matches_the_experiment_results(self):
        results = ROOT / 'v2/results'
        for name, key in [('metrics_main', 'metrics'), ('selection', 'selection'), ('exp_structure', 'structure'),
                          ('exp_ablation', 'ablation'), ('synthetic', 'synthetic'), ('simulation', 'simulation'), ('data_audit', 'audit')]:
            self.assertEqual(json.loads((results / f'{name}.json').read_text(encoding='utf-8')), self.v2[key], name)

    def test_summary_site_and_notebook_report_the_same_headline(self):
        summary = json.loads((ROOT / 'web/data/v2_summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['version'], self.v2['meta']['version'])
        block = self.v2['metrics']['test_seen']['adoption']['90']
        self.assertLess(block['DT-GBM']['brier'], block['AJ']['brier'])
        self.assertLess(block['AJ']['gbm_minus_this']['brier_ci'][1], 0)

    def test_chosen_configuration_is_the_validation_minimum(self):
        gbm = self.v2['selection']['gbm']
        self.assertEqual(min(row['valid_nll'] for row in gbm['grid']), gbm['chosen']['valid_nll'])

    def test_structure_table_marks_untrainable_baselines(self):
        from web.notebook_v2 import structure_frame
        frame = structure_frame(self.v2, 180)
        self.assertEqual(len(frame), 3 * len(self.v2['structure']))
        self.assertFalse(frame[frame['학습 구조'].str.contains('완전관측')]['학습 가능'].all())
        self.assertTrue(frame[~frame['학습 구조'].str.contains('완전관측')]['학습 가능'].all())

    def test_old_experiment_is_no_longer_shown(self):
        text = '\n'.join((ROOT / path).read_text(encoding='utf-8') for path in
                         ['web/science_notebook.py', 'web/notebook_v2.py', 'web/notebook_findings.py', 'web/notebook_design.py'])
        for stale in ['science_models', 'notebook90', 'nn_tabular_raw', 'hist_boost', '탐색 분석입니다']:
            self.assertNotIn(stale, text)


if __name__ == '__main__':
    unittest.main()
