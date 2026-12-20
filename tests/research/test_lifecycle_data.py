"""Tests for source preservation, honest targets, and actual agency exposure."""
import unittest

import numpy as np
import pandas as pd

from research.lifecycle_data import build_episodes, held_agency, make_splits


OBSERVED = "2026-12-20T10:20:05+00:00"


def record(ident="a", **changes):
    row = dict(desertionNo=ident, happenDt="20250101", updTm="2025-02-01 12:00:00",
               processState="종료(입양)", upKindNm="개", kindNm="믹스견", colorCd="흰색",
               sexCd="M", neuterYn="U", age="2024(년생)", weight="5.0(Kg)",
               orgNm="서울특별시 테스트구", careNm="테스트 보호소", careRegNo="1000",
               specialMark="온순함")
    row.update(changes)
    return row


class LifecycleDataTests(unittest.TestCase):
    def build(self, rows):
        return build_episodes(pd.DataFrame(rows), "2026-12-20", OBSERVED)[0].set_index("animal_id")

    def test_future_birth_year_is_missing_not_zero_and_raw_values_survive(self):
        d = self.build([record(age="2026(60일미만)(년생)")])
        self.assertTrue(pd.isna(d.loc["a", "age_years"]))
        self.assertTrue(pd.isna(d.loc["a", "under_60d"]))
        self.assertTrue(d.loc["a", "age_invalid_future"])
        self.assertEqual(d.loc["a", "raw_age"], "2026(60일미만)(년생)")
        self.assertTrue(d.loc["a", "primary_eligible"])

    def test_ambiguous_negative_and_wrong_unit_weights_do_not_become_valid(self):
        rows = [record("range", weight="2~3(Kg)"), record("negative", weight="-5(Kg)"),
                record("unit", weight="500g"), record("valid", weight=" .5 (kg) ")]
        d = self.build(rows)
        self.assertTrue(d.loc["range", "weight_ambiguous"])
        self.assertTrue(d.loc["negative", "weight_out_of_range"])
        self.assertTrue(d.loc["unit", "weight_format_invalid"])
        self.assertTrue(d.loc[["range", "negative", "unit"], "weight_kg"].isna().all())
        self.assertEqual(d.loc["valid", "weight_kg"], .5)

    def test_unknown_state_is_retained_and_excluded_not_censored(self):
        d = self.build([record(processState="알수없음")])
        self.assertEqual(len(d), 1)
        self.assertEqual(d.loc["a", "outcome_type"], "unknown")
        self.assertEqual(d.loc["a", "label_source"], "unknown")
        self.assertFalse(d.loc["a", "primary_eligible"])
        self.assertTrue(np.isnan(d.loc["a", "duration_days"]))

    def test_negative_duration_is_not_clipped_into_a_same_day_event(self):
        d = self.build([record(updTm="2024-12-01")])
        self.assertEqual(d.loc["a", "raw_duration_days"], -31.)
        self.assertTrue(np.isnan(d.loc["a", "duration_days"]))
        self.assertFalse(d.loc["a", "primary_eligible"])

    def test_active_censoring_and_same_day_convention_are_explicit(self):
        d = self.build([record("active", processState="공고중"), record("day", updTm="2025-01-01")])
        self.assertEqual(d.loc["active", "label_source"], "administrative_censor")
        self.assertEqual(d.loc["active", "end_time"], pd.Timestamp("2026-12-20"))
        self.assertEqual(d.loc["active", "outcome_type"], "보호중")
        self.assertEqual(d.loc["day", "duration_days"], .5)
        self.assertTrue(d.loc["day", "same_day_proxy"])
        self.assertFalse(d.physical_event_date_verified.any())
        self.assertFalse(d.intake_feature_version_verified.any())

    def test_future_same_day_is_not_restored_to_valid_half_day(self):
        d = self.build([record(happenDt="20270101", updTm="2027-01-01")])
        self.assertTrue(pd.isna(d.loc["a", "duration_days"]))
        self.assertFalse(d.loc["a", "primary_eligible"])

    def test_mass_update_rows_survive_but_are_ineligible(self):
        normal = [record(str(i), updTm=f"2025-02-{i+1:02d}") for i in range(10)]
        bulk = [record("bulk" + str(i), updTm="2026-07-01") for i in range(8)]
        d = self.build(normal + bulk)
        self.assertEqual(len(d), 18)
        self.assertEqual(int(d.bulk_update.sum()), 8)
        self.assertEqual(int(d.primary_eligible.sum()), 10)
        self.assertTrue(d.loc["bulk0", "exclusion_reason"].endswith("bulk_update_time"))

    def test_duplicate_ids_fail_instead_of_arbitrarily_selecting_a_version(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.build([record("same"), record("same", age="2023(년생)")])

    def test_rule_redaction_preserves_outcome_flag_without_claiming_anonymity(self):
        d = self.build([record(specialMark="온순함 입양 완료 연락 010-1234-5678 https://example.com")])
        text = d.loc["a", "special_mark_clean"]
        self.assertNotIn("010-1234-5678", text)
        self.assertNotIn("example.com", text)
        self.assertIn("온순", text)
        self.assertTrue(d.loc["a", "text_outcome_flag"])
        self.assertTrue(d.loc["a", "text_privacy_redacted"])
        self.assertTrue(d.loc["a", "text_privacy_review_required"])
        self.assertFalse(d.loc["a", "text_initial_prediction_eligible"])

    def test_code_is_used_instead_of_same_shelter_name(self):
        d = self.build([record("a", careRegNo="001"), record("b", careRegNo="002")])
        self.assertNotEqual(d.loc["a", "care_id"], d.loc["b", "care_id"])
        self.assertEqual(d.loc["a", "care_id"], "code:001")

    def test_missing_code_is_flagged_and_deterministically_falls_back(self):
        d = self.build([record("a", careRegNo=""), record("b", careRegNo="")])
        self.assertTrue(d.care_code_fallback.all())
        self.assertTrue(d.loc["a", "care_id"].startswith("name:"))
        self.assertEqual(d.loc["a", "care_id"], d.loc["b", "care_id"])

    def test_seen_calibration_only_and_unseen_are_mutually_distinct(self):
        regular = [str(i) for i in range(1, 100) if not held_agency("code:" + str(i))][:3]
        held = next(str(i) for i in range(1, 100) if held_agency("code:" + str(i)))
        rows = [record("fit", happenDt="20230101", careRegNo=regular[0]),
                record("cal", happenDt="20240801", careRegNo=regular[1]),
                record("seen", happenDt="20250801", updTm="20250901", careRegNo=regular[0]),
                record("calonly", happenDt="20250801", updTm="20250901", careRegNo=regular[1]),
                record("new", happenDt="20250801", updTm="20250901", careRegNo=regular[2]),
                record("held", happenDt="20250801", updTm="20250901", careRegNo=held),
                record("heldold", happenDt="20230101", careRegNo=held)]
        episodes = self.build(rows).reset_index()
        manifest, audit = make_splits(episodes)
        got = manifest.set_index("animal_id").split
        self.assertEqual(got["fit"], "train")
        self.assertEqual(got["seen"], "test_seen")
        self.assertEqual(got["calonly"], "test_calibration_only")
        self.assertEqual(got["new"], "test_unseen_other")
        self.assertEqual(got["held"], "test_heldout")
        self.assertEqual(got["heldold"], "unused")
        self.assertEqual(audit["seen_absent_from_final_fit"], 0)
        self.assertEqual(audit["unseen_overlapping_development"], 0)


if __name__ == "__main__":
    unittest.main()
