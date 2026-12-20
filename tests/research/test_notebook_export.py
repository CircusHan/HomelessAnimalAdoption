"""Aggregate integrity, statistical edges and public-data boundaries."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from research.notebook_export import build_report, bool_values, cramers_v, export, field_dictionary, raw_numeric, wilson_interval


def fixtures():
    n=80
    d=pd.DataFrame(dict(animal_id=[f'PRIVATE-IDENTIFIER-{i}' for i in range(n)],
        intake_time=['2025-01-01']*n,animal_type=['개']*40+['고양이']*40,breed=['믹스견']*40+['한국 고양이']*40,
        sex=['M','F']*40,neuter=['N']*n,sido=['서울특별시']*n,outcome_type=['입양','반환']*40,
        age_years=[1.]*n,weight_kg=[5.]*n,duration_days=[30.]*n,raw_age=['2024(년생)']*n,
        raw_weight=['5(Kg)']*n,raw_duration_days=[30.]*n,primary_eligible=['True']*70+['False']*10,
        adopted=[1.,0.]*40,special_mark=['PRIVATE-NARRATIVE-SENTINEL']*n,
        care_name=['PRIVATE-SHELTER-SENTINEL']*n,photo_url=['PRIVATE-URL-SENTINEL']*n))
    d.loc[0,['raw_age','age_years']]=['2026(년생)',np.nan]
    d.loc[1,['raw_weight','weight_kg']]=['2~3(Kg)',np.nan]
    fields=pd.DataFrame([dict(field=name,role=role,rows=n,missing_or_whitespace=0,missing_fraction=0.,distinct_including_blank=2)
        for name,role in [('age','candidate_retrospective_input'),('careRegNo','candidate_retrospective_input'),('careTel','audit_or_link_only'),('adptnTxt','audit_or_link_only')]])
    audit=dict(schema_version='fixture',population=dict(source_rows=n,master_rows=n,primary_eligible=70,primary_excluded=10),
        quality_flags=dict(text_privacy_redacted=0),source=dict(observed_start='2026-12-20T10:00:00Z',observed_end='2026-12-20T10:20:00Z',sha256='fixture'),
        files={'episodes.csv.gz':{'sha256':'fixture'}},agency_audit={'unique_current_ids':1},region_exclusions=[],
        split={'counts':{'train':70,'excluded':10},'agencies':{'train':1,'excluded':1}},photos_at_freeze={'statuses':{'downloaded':0}})
    return d,audit,fields


class NotebookExportTests(unittest.TestCase):
    def test_public_report_excludes_identifiers_narrative_and_shelter(self):
        report=build_report(*fixtures()); serialized=json.dumps(report,ensure_ascii=False,allow_nan=False)
        for secret in ['PRIVATE-IDENTIFIER','PRIVATE-NARRATIVE','PRIVATE-SHELTER','PRIVATE-URL']:
            self.assertNotIn(secret,serialized)
        self.assertEqual((report['meta']['clean_rows'],report['meta']['eligible_rows'],report['meta']['excluded_rows']),(80,70,10))

    def test_histograms_preserve_rows_and_missingness_distinguishes_parsing(self):
        report=build_report(*fixtures())
        for cohort,n in [('raw',80),('clean_all',80),('eligible',70)]:
            for feature in ['age_years','weight_kg','duration_days']:
                self.assertEqual(sum(r['count'] for r in report['distributions'] if r['cohort']==cohort and r['feature']==feature),n)
        age=next(r for r in report['missingness'] if r['field']=='age_years')
        self.assertEqual((age['before_missing'],age['parsed_before_missing'],age['after_missing']),(0,0,1))
        weight=next(r for r in report['missingness'] if r['field']=='weight_kg')
        self.assertEqual((weight['before_missing'],weight['parsed_before_missing'],weight['after_missing']),(0,1,1))

    def test_correlation_uses_eligible_pairwise_complete_rows(self):
        report=build_report(*fixtures())
        pair=next(r for r in report['correlations'] if r['feature_x']=='age_years' and r['feature_y']=='weight_kg')
        self.assertEqual(pair['n'],68); self.assertIsNone(pair['r'])

    def test_boolean_false_string(self):
        self.assertEqual(bool_values(pd.Series(['True','False',None])).tolist(),[True,False,False])
        with self.assertRaises(ValueError): bool_values(pd.Series(['bad']))

    def test_wilson_bounds(self):
        lo,hi=wilson_interval(50,100)
        self.assertAlmostEqual(lo,.40383153,places=6); self.assertAlmostEqual(hi,.59616847,places=6)
        self.assertLess(wilson_interval(0,10)[0],1e-14); self.assertAlmostEqual(wilson_interval(10,10)[1],1.)
        with self.assertRaises(ValueError): wilson_interval(1,0)

    def test_cramers_v_known_cases(self):
        self.assertEqual(cramers_v([[20,20],[20,20]]),0.)
        self.assertAlmostEqual(cramers_v([[40,0],[0,40]]),1.)
        self.assertEqual(cramers_v([[40,40]]),0.)

    def test_raw_values_do_not_guess_ambiguous_weights(self):
        raw=raw_numeric(fixtures()[0])
        self.assertEqual(raw.loc[0,'age_years'],-1); self.assertTrue(pd.isna(raw.loc[1,'weight_kg']))

    def test_dictionary_overrides_stale_roles(self):
        rows={r['field']:r for r in field_dictionary(fixtures()[2])}
        self.assertEqual(rows['careRegNo']['role'],'agency_split_only')
        self.assertEqual(rows['careTel']['role'],'private_excluded')
        self.assertEqual(rows['adptnTxt']['role'],'shared_guidance_excluded')

    def test_duplicate_counts_and_unknown_outcomes_rejected(self):
        d,audit,fields=fixtures(); d.loc[1,'animal_id']=d.loc[0,'animal_id']
        with self.assertRaisesRegex(ValueError,'unique ID'): build_report(d,audit,fields)
        d,audit,fields=fixtures(); audit['population']['primary_eligible']=1
        with self.assertRaisesRegex(ValueError,'Eligibility'): build_report(d,audit,fields)
        d,audit,fields=fixtures(); d.loc[0,'outcome_type']='unknown'
        with self.assertRaisesRegex(ValueError,'Unknown final'): build_report(d,audit,fields)
        d,audit,fields=fixtures(); fields.loc[0,'rows']=1
        with self.assertRaisesRegex(ValueError,'Field audit'): build_report(d,audit,fields)

    def test_wrong_hash_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); master=root/'master.csv'; master.write_text('bad')
            audit=root/'audit.json'; audit.write_text(json.dumps({'files':{'episodes.csv.gz':{'sha256':'wrong'}}}))
            output=root/'public.json'
            with self.assertRaisesRegex(ValueError,'hash'): export(master,audit,root/'fields.csv',output)
            self.assertFalse(output.exists())

if __name__=='__main__': unittest.main()
