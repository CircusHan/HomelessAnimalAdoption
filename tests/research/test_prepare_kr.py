import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from src.prepare_kr import COLLECTED, build


class PrepareKoreaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "animals.csv"
        common = {
            "upKindNm": "개", "updTm": "2026-12-19 12:00:00",
            "happenDt": "20261201", "age": "2025(년생)", "weight": "5.0(Kg)",
            "kindNm": "믹스견", "colorCd": "흰색", "sexCd": "M", "neuterYn": "U",
            "orgNm": "서울특별시 강남구", "careNm": "테스트 보호소",
        }
        self.records = [
            {**common, "desertionNo": "care", "processState": "보호중"},
            {**common, "desertionNo": "notice", "processState": "공고중"},
            {**common, "desertionNo": "adopted", "processState": "종료(입양)"},
        ]
        pd.DataFrame(self.records).to_csv(self.path, index=False)

    def prepare(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return build(self.path, **kwargs).set_index("animal_id")

    def test_collection_date_applies_to_open_records_only(self):
        result = self.prepare(collected="2026-12-21")
        for animal_id in ["care", "notice"]:
            self.assertEqual(result.loc[animal_id, "end_time"], pd.Timestamp("2026-12-21"))
            self.assertEqual(result.loc[animal_id, "duration_days"], 20)
            self.assertEqual(result.loc[animal_id, "outcome_type"], "보호중")
            self.assertEqual(result.loc[animal_id, "adopted"], 0)
        self.assertEqual(result.loc["adopted", "end_time"], pd.Timestamp("2026-12-19"))
        self.assertEqual(result.loc["adopted", "outcome_type"], "입양")
        self.assertEqual(result.loc["adopted", "adopted"], 1)

    def test_whitelisted_csv_without_free_text_is_supported(self):
        result = self.prepare()
        self.assertEqual(result["special_mark"].tolist(), ["", "", ""])

    def test_existing_call_preserves_default_date_and_free_text(self):
        pd.DataFrame([
            {**record, "specialMark": "기존 특징" if index == 0 else None}
            for index, record in enumerate(self.records)
        ]).to_csv(self.path, index=False)
        result = self.prepare()
        self.assertEqual(result.loc["care", "end_time"], COLLECTED)
        self.assertEqual(result.loc["care", "special_mark"], "기존 특징")
        self.assertEqual(result.loc["notice", "special_mark"], "")

    def test_date_only_and_timestamp_updates_can_coexist(self):
        updates = ["2026-12-19", "2026-12-20 12:30:00", "2026-12-21"]
        pd.DataFrame([
            {**record, "processState": "종료(입양)", "updTm": updated}
            for record, updated in zip(self.records, updates)
        ]).to_csv(self.path, index=False)
        result = self.prepare()
        for animal_id, expected in zip(["care", "notice", "adopted"], ["2026-12-19", "2026-12-20", "2026-12-21"]):
            self.assertEqual(result.loc[animal_id, "end_time"], pd.Timestamp(expected))

    def test_numeric_fields_missing_age_and_zero_prefixed_ids(self):
        identifiers = ["00123", "00456", "00999"]
        ages = [None, "2025", "2026(60일미만)"]
        weights = ["5.0", "12", "0.2"]
        pd.DataFrame([
            {**record, "desertionNo": ident, "age": age, "weight": weight}
            for record, ident, age, weight in zip(self.records, identifiers, ages, weights)
        ]).to_csv(self.path, index=False)
        result = self.prepare()
        self.assertEqual(list(result.index), identifiers)
        self.assertEqual(result["weight_kg"].tolist(), [5.0, 12.0, 0.2])
        self.assertTrue(pd.isna(result.loc["00123", "age_years"]))
        self.assertEqual(result["under_60d"].tolist(), [0, 0, 1])

    def test_cli_keeps_positional_output_and_accepts_collection_date(self):
        output = Path(self.temp.name) / "episodes.csv.gz"
        script = Path(__file__).resolve().parents[2] / "src" / "prepare_kr.py"
        subprocess.run(
            [sys.executable, str(script), str(self.path), str(output), "--collected", "2026-12-21"],
            check=True, capture_output=True, text=True,
        )
        result = pd.read_csv(output).set_index("animal_id")
        self.assertEqual(result.loc["notice", "end_time"], "2026-12-21")
        self.assertEqual(result.loc["adopted", "end_time"], "2026-12-19")


if __name__ == "__main__":
    unittest.main()
