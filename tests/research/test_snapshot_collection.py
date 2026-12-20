import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import traceback
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from research import snapshots


def animal(index, state="보호중", species="개"):
    return {
        "desertionNo": f"animal-{index:04d}", "happenDt": "20250101",
        "processState": state, "upKindNm": species, "updTm": "2026-12-20",
        "popfile1": f"https://images.example.test/{index}/first.jpg",
        "popfile8": f"https://images.example.test/{index}/eighth.jpg",
        "filename": f"https://images.example.test/{index}/thumb.jpg",
        "careTel": "private-phone", "chargeNm": "private-name",
        "specialMark": "private-free-text", "careAddr": "private-address",
    }


def page(total, records):
    return {"totalCount": total, "items": {"item": records}}


class SnapshotCollectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "snapshot.json"
        self.args = SimpleNamespace(start="20230101", end="20250930", output=str(self.output))
        self.fake_key = "fixture-key-not-a-real-credential"
        env = patch.dict("os.environ", {"DATA_GO_KR_SERVICE_KEY": self.fake_key})
        env.start()
        self.addCleanup(env.stop)

    def collect_pages(self, pages):
        with patch.object(snapshots, "fetch_page", side_effect=pages) as fetch:
            with patch.object(snapshots.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
                snapshots.collect(self.args)
        return fetch

    def test_two_pages_keep_photos_and_audit_log_without_private_fields(self):
        records = [animal(index) for index in range(1001)]
        fetch = self.collect_pages([page(1001, records[:1000]), page(1001, records[1000:])])
        snap = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(len(snap["records"]), 1001)
        meta = snap["metadata"]
        self.assertTrue(meta["complete"])
        self.assertEqual(meta["total"], 1001)
        self.assertEqual(meta["pages"], 2)
        self.assertEqual(meta["query"], {"bgnde": "20230101", "endde": "20250930"})
        self.assertEqual([entry["returned_count"] for entry in meta["page_log"]], [1000, 1])
        self.assertEqual([entry["page"] for entry in meta["page_log"]], [1, 2])
        for entry in meta["page_log"]:
            self.assertEqual(entry["total_count"], 1001)
            self.assertLessEqual(entry["requested_at"], entry["received_at"])
        self.assertLessEqual(meta["observed_start"], meta["observed_end"])
        self.assertEqual([call.args[0]["pageNo"] for call in fetch.call_args_list], [1, 2])
        for call in fetch.call_args_list:
            self.assertNotIn("state", call.args[0])
        first = snap["records"][0]
        self.assertEqual(first["popfile1"], records[0]["popfile1"])
        self.assertEqual(first["popfile8"], records[0]["popfile8"])
        self.assertEqual(first["filename"], records[0]["filename"])
        for private in ["careTel", "chargeNm", "specialMark", "careAddr"]:
            self.assertNotIn(private, first)
        text = self.output.read_text(encoding="utf-8")
        self.assertNotIn(self.fake_key, text)
        self.assertNotIn("private-", text)

    def test_changed_total_never_publishes_snapshot(self):
        with self.assertRaisesRegex(SystemExit, "count changed"):
            self.collect_pages([page(1001, [animal(i) for i in range(1000)]), page(1002, [animal(1000)])])
        self.assertFalse(self.output.exists())

    def test_incomplete_pages_never_publish_snapshot(self):
        with self.assertRaisesRegex(SystemExit, "Incomplete pagination"):
            self.collect_pages([page(1001, [animal(i) for i in range(1000)]), page(1001, [])])
        self.assertFalse(self.output.exists())

    def test_duplicate_across_pages_never_publishes_snapshot(self):
        with self.assertRaisesRegex(ValueError, "duplicate episode ID"):
            self.collect_pages([page(1001, [animal(i) for i in range(1000)]), page(1001, [animal(0)])])
        self.assertFalse(self.output.exists())

    def test_existing_snapshot_is_immutable_and_does_not_request_api(self):
        self.output.write_text("original", encoding="utf-8")
        with patch.object(snapshots, "fetch_page") as fetch:
            with self.assertRaisesRegex(SystemExit, "immutable"):
                snapshots.collect(self.args)
        fetch.assert_not_called()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "original")

    def test_atomic_writer_preserves_existing_file_and_cleans_temporary_file(self):
        self.output.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            snapshots.write_exclusive(self.output, "replacement")
        self.assertEqual(self.output.read_text(encoding="utf-8"), "original")
        self.assertEqual(list(self.root.iterdir()), [self.output])

    def test_request_failure_hides_credential_url_and_writes_nothing(self):
        secret_url = f"https://api.example.test/records?serviceKey={self.fake_key}"
        with patch.object(snapshots, "urlopen", side_effect=OSError(secret_url)) as request:
            with patch.object(snapshots.time, "sleep"):
                try:
                    snapshots.collect(self.args)
                except SystemExit as exc:
                    display = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                else:
                    self.fail("Network failure must abort collection")
        self.assertEqual(request.call_count, 3)
        self.assertIn("API request failed", display)
        self.assertNotIn(self.fake_key, display)
        self.assertNotIn(secret_url, display)
        self.assertFalse(self.output.exists())

    def test_api_error_does_not_echo_provider_message_or_key(self):
        response = {"response": {"header": {"resultCode": "30", "resultMsg": self.fake_key}}}
        with patch.object(snapshots, "urlopen", return_value=io.StringIO(json.dumps(response))):
            with self.assertRaises(SystemExit) as raised:
                snapshots.collect(self.args)
        self.assertNotIn(self.fake_key, str(raised.exception))
        self.assertFalse(self.output.exists())


class SnapshotExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "snapshot.json"
        self.output = self.root / "animals.csv"
        self.states = sorted(snapshots.ACTIVE | snapshots.TERMINAL)
        self.records = [animal(index, state, "개" if index % 2 == 0 else "고양이")
                        for index, state in enumerate(self.states)]
        self.records.append(animal(99, "보호중", "기타축종"))
        self.meta = {
            "complete": True, "total": len(self.records),
            "observed_start": "2026-12-20T00:00:00+00:00",
            "observed_end": "2026-12-20T00:02:00+00:00",
        }
        self.write_snapshot()

    def write_snapshot(self):
        self.source.write_text(json.dumps({"metadata": self.meta, "records": self.records}), encoding="utf-8")

    def export(self, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            count = snapshots.export_csv(self.source, self.output, **kwargs)
        with self.output.open(encoding="utf-8", newline="") as stream:
            return count, list(csv.DictReader(stream))

    def test_export_keeps_every_outcome_photos_and_observation_times(self):
        count, rows = self.export()
        self.assertEqual(count, len(self.states))
        self.assertEqual({row["processState"] for row in rows}, set(self.states))
        self.assertEqual({row["upKindNm"] for row in rows}, {"개", "고양이"})
        for original, row in zip(self.records, rows):
            self.assertEqual(row["popfile1"], original["popfile1"])
            self.assertEqual(row["popfile8"], original["popfile8"])
            self.assertEqual(row["snapshot_observed_start"], self.meta["observed_start"])
            self.assertEqual(row["snapshot_observed_end"], self.meta["observed_end"])
            self.assertNotIn("specialMark", row)
            self.assertNotIn("careTel", row)

    def test_all_species_option_includes_other_species(self):
        count, rows = self.export(all_species=True)
        self.assertEqual(count, len(self.records))
        self.assertIn("기타축종", {row["upKindNm"] for row in rows})

    def test_export_rejects_incomplete_or_inconsistent_snapshot(self):
        for changes in [{"complete": False}, {"total": len(self.records) + 1}]:
            with self.subTest(changes=changes):
                original = self.meta.copy()
                self.meta.update(changes)
                self.write_snapshot()
                with self.assertRaises(ValueError):
                    self.export()
                self.assertFalse(self.output.exists())
                self.meta = original

    def test_export_does_not_overwrite_existing_csv(self):
        self.output.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
