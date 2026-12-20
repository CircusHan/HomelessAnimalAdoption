"""Functional checks for grouped permutation diagnostics and score semantics."""
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from research.cpu_survival import TabularFeatures
from research.notebook_model_export import feature_groups, grouped_importance, permute_group, scores, bootstrap_delta

ROOT=Path(__file__).resolve().parents[2]


def frame():
    return pd.DataFrame(dict(animal_type=['개','고양이','개','고양이'],breed=['믹스','고양이','믹스','고양이'],
        color=['흰색','검정','흰색','회색'],sex=['M','F','M','Q'],neuter=['Y','N','U','N'],
        sido=['A','B','A','B'],age_years=[1.,2.,np.nan,4.],weight_kg=[4.,5.,6.,np.nan],
        under_60d=[0,0,np.nan,0],intake_time=pd.to_datetime(['2023-01-01','2023-03-01','2023-07-01','2023-12-01']),
        care_name=['테스트 센터','예시 병원','테스트 센터','예시 병원']))


class ModelNotebookTests(unittest.TestCase):
    def test_groups_partition_only_model_inputs(self):
        f=TabularFeatures().fit(frame()); groups=feature_groups(f.names)
        indexes=[i for group in groups for i in group['indices']]
        self.assertEqual(sorted(indexes),list(range(len(f.names))))
        self.assertEqual(len(set(indexes)),len(indexes))
        self.assertEqual(len(groups),10)
        self.assertFalse(any(any(x in name for x in ['animal_id','adopted','duration_days','end_time','outcome_type']) for name in f.names))

    def test_group_transform_equals_raw_field_permutation_with_masks(self):
        d=frame(); f=TabularFeatures().fit(d); x=f.transform(d)
        groups={g['feature']:g for g in feature_groups(f.names)}
        order=np.array([2,0,3,1])
        for key,columns in [('age',['age_years','under_60d']),('season',['intake_time']),('weight',['weight_kg']),('breed',['breed'])]:
            changed=d.copy()
            changed[columns]=d.iloc[order][columns].to_numpy()
            np.testing.assert_array_equal(permute_group(x,groups[key]['indices'],order),f.transform(changed))
        np.testing.assert_array_equal(x,f.transform(d))

    def test_whole_onehot_block_stays_valid(self):
        f=TabularFeatures().fit(frame()); x=f.transform(frame())
        group=next(g for g in feature_groups(f.names) if g['feature']=='animal_type')
        changed=permute_group(x,group['indices'],np.array([3,2,1,0]))
        np.testing.assert_array_equal(changed[:,group['indices']].sum(1),np.ones(len(x)))
        outside=[i for i in range(x.shape[1]) if i not in group['indices']]
        np.testing.assert_array_equal(x[:,outside],changed[:,outside])

    def test_target_fixed_signal_feature_is_important_and_noise_zero(self):
        y=np.tile([0.,1.],100); x=np.column_stack([y,np.arange(len(y))]); w=np.ones(len(y))
        groups=[dict(feature='signal',label='signal',indices=[0]),dict(feature='unused',label='unused',indices=[1])]
        original_y=y.copy(); original_w=w.copy()
        result=grouped_importance(x,y,w,lambda a:a[:,0],groups,repeats=5)
        self.assertGreater(result[0]['delta_mean'],.4)
        self.assertEqual(result[1]['delta_mean'],0.)
        self.assertEqual(result[1]['delta_std'],0.)
        np.testing.assert_array_equal(y,original_y); np.testing.assert_array_equal(w,original_w)

    def test_worse_than_constant_model_can_have_negative_importance(self):
        y=np.tile([0.,1.],100); x=y[:,None]; groups=[dict(feature='bad',label='bad',indices=[0])]
        result=grouped_importance(x,y,np.ones(len(y)),lambda a:1-a[:,0],groups,repeats=5)
        self.assertLess(result[0]['delta_mean'],0.)

    def test_permutation_determinism_and_repeat_variation(self):
        y=np.tile([0.,1.],100); x=y[:,None]; groups=[dict(feature='x',label='x',indices=[0])]
        a=grouped_importance(x,y,np.ones(len(y)),lambda z:z[:,0],groups,repeats=5,seed=42)
        b=grouped_importance(x,y,np.ones(len(y)),lambda z:z[:,0],groups,repeats=5,seed=42)
        self.assertEqual(a,b); self.assertGreater(a[0]['delta_std'],0.)
        self.assertEqual(a[0]['repeats'],5)

    def test_ipcw_brier_denominator_is_all_rows_not_weight_sum(self):
        y=np.array([0.,1.,1.]); p=np.array([.1,.8,.9]); w=np.array([2.,0.,3.])
        self.assertAlmostEqual(scores(y,p,w)['brier'],float(np.sum(w*(y-p)**2)/len(y)))
        self.assertEqual(scores(y,p,w)['known'],2)

    def test_invalid_permutation_rejected(self):
        with self.assertRaises(ValueError): permute_group(np.zeros((3,2)),[0],[0,0,2])
        with self.assertRaises(ValueError): grouped_importance(np.zeros((3,1)),np.zeros(3),np.ones(3),lambda x:x[:,0],[],repeats=1)

    def test_cluster_bootstrap_reproduces_fixed_constant_delta(self):
        result=bootstrap_delta(['a','a','b','c'],np.full(4,.1),repeats=20)
        self.assertAlmostEqual(result['delta'],.1); self.assertAlmostEqual(result['lo'],.1)
        self.assertAlmostEqual(result['hi'],.1); self.assertEqual(result['clusters'],3)

    def test_saved_public_artifact_matches_frozen_dataset_and_parity(self):
        path=ROOT/'results/notebook_exploration_archive/science_models.json'
        if not path.exists(): self.skipTest('full experiment artifact not generated yet')
        report=json.loads(path.read_text())
        self.assertEqual(report['meta']['source_rows'],285777)
        self.assertEqual(report['meta']['final_train'],113511)
        self.assertEqual(set(r['model'] for r in report['performance']),{'AJ','logistic','hist_boost','nn_tabular_raw'})
        self.assertEqual(len(report['performance']),8)
        self.assertEqual(len(report['importance']),80)
        self.assertTrue(all(r['passed'] and r['max_prediction_difference']<=1e-7 for r in report['verification']))
        self.assertTrue(all(r['repeats']>=5 and len(r['deltas'])==r['repeats'] for r in report['importance']))
        for r in report['importance']:
            self.assertGreaterEqual(r['delta_std'],0)
            self.assertLessEqual(r['delta_min'],r['delta_mean']+1e-14)
            self.assertLessEqual(r['delta_mean'],r['delta_max']+1e-14)
        self.assertFalse(any('animal_id' in r for r in report['importance']))

if __name__=='__main__': unittest.main()
