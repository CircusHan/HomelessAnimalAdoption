"""Checks for the validation-only admission-date sensitivity experiment."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from research.notebook_censoring_sensitivity import mature_training, cohort_summary, load_development
from research.notebook_model_export import sha256

ROOT = Path(__file__).resolve().parents[2]


class CensoringSensitivityTests(unittest.TestCase):
    def test_maturity_selection_uses_admission_not_observed_exit(self):
        frame = pd.DataFrame({'intake_time': pd.to_datetime(['2023-10-03', '2023-10-04', '2023-12-01']),
                              'outcome_type': ['보호중', '입양', '입양']})
        result = mature_training(frame)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0].outcome_type, '보호중')
        self.assertEqual(len(frame), 3)

    def test_complete_90_cohort_can_include_known_competing_exits(self):
        frame = pd.DataFrame({'intake_time': pd.to_datetime(['2023-01-01', '2023-01-01']),
                              'end_time': pd.to_datetime(['2023-01-11', '2024-01-01']),
                              'duration_days': [10., 365.], 'outcome_type': ['반환', '보호중']})
        summary = cohort_summary(frame, '2024-01-01')
        self.assertEqual(summary['unknown_90'], 0)
        self.assertEqual(summary['g90_before'], 1)
        self.assertEqual(summary['weight_max'], 1)

    def test_loader_discards_non_development_rows_before_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = pd.DataFrame({
                'animal_id': ['a', 'b', 'c'], 'primary_eligible': [True, True, False],
                'intake_time': ['2023-01-01', '2024-01-01', 'not a date'],
                'end_time': ['2023-02-01', '2024-02-01', 'not a date'],
                'outcome_type': ['입양', '반환', 'must not analyze'],
                'duration_days': [31., 31., -99.], 'animal_type': ['개'] * 3,
                'breed': ['믹스'] * 3, 'color': ['흰'] * 3, 'sex': ['M'] * 3,
                'neuter': ['U'] * 3, 'sido': ['A'] * 3, 'age_years': [1.] * 3,
                'weight_kg': [3.] * 3, 'under_60d': [0.] * 3, 'care_name': ['센터'] * 3,
            })
            source = directory / 'episodes.csv.gz'; data.to_csv(source, index=False)
            manifest = directory / 'split_manifest.csv.gz'
            pd.DataFrame({'animal_id': ['a', 'b', 'c'], 'split': ['train', 'validation', 'unused']}).to_csv(manifest, index=False)
            audit = directory / 'audit.json'
            audit.write_text(json.dumps({'files': {'episodes.csv.gz': {'sha256': sha256(source)},
                'split_manifest.csv.gz': {'sha256': sha256(manifest)}},
                'split': {'counts': {'train': 1, 'validation': 1}}}))
            parts, hashes = load_development(source, manifest, audit)
            self.assertEqual(set(parts), {'train', 'validation'})
            self.assertEqual(sum(map(len, parts.values())), 2)
            self.assertEqual(hashes['data_sha256'], sha256(source))
            data.to_csv(source, index=False, compression={'method': 'gzip', 'mtime': 0})
            with self.assertRaises(ValueError):
                load_development(source, manifest, audit)

    def test_generated_artifact_has_matched_validation_and_no_tuning(self):
        path = ROOT / 'results/notebook_exploration_archive/science_sensitivity.json'
        if not path.exists():
            self.skipTest('Sensitivity run has not completed')
        report = json.loads(path.read_text())
        self.assertFalse(report['protocol']['test_evaluated'])
        self.assertFalse(report['protocol']['parameter_search_performed'])
        self.assertEqual(len(report['performance']), 6)
        self.assertEqual({r['evaluation_split'] for r in report['performance']}, {'validation'})
        self.assertEqual({r['n'] for r in report['performance']}, {report['validation']['n']})
        cohorts = {r['cohort']: r for r in report['training_cohorts']}
        self.assertGreater(cohorts['all_2023']['unknown_90'], 0)
        self.assertEqual(cohorts['mature_90']['unknown_90'], 0)
        self.assertLess(cohorts['mature_90']['n'], cohorts['all_2023']['n'])
        for diff in report['differences']:
            rows = {r['cohort']: r for r in report['performance'] if r['model'] == diff['model']}
            self.assertAlmostEqual(diff['delta_brier_mature_minus_all'], rows['mature_90']['brier'] - rows['all_2023']['brier'])
            self.assertTrue(np.isfinite(diff['delta_auc_mature_minus_all']))


if __name__ == '__main__':
    unittest.main()
