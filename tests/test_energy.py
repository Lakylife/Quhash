"""Offline wall-power comparison tests."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.energy import compare, measure, read_json, report


def result(**changes):
    base = dict(protocol="Quhash/1", profile="demo", device="CPU", batch_size=100,
                samples_s=[1, 1, 4], median_attempts_s=100, setup_s=20, table_bytes=0)
    return dict(base, **changes)


class EnergyTests(unittest.TestCase):
    def test_total_work_over_total_energy(self):
        key, row = measure(result(), 10)
        self.assertEqual(key, ("Quhash/1", "demo", 100))
        self.assertEqual(row["median"], 100)
        self.assertEqual(row["attempts_per_joule"], 5)
        self.assertEqual(row["joules_per_attempt"], 0.2)

    def test_accepts_bench_rounding(self):
        times = [0.000123456, 0.000123487]
        bench = result(samples_s=[round(t, 7) for t in times],
                       median_attempts_s=round(200 / sum(times), 2))
        measure(bench, 100)

    def test_rejects_mismatched_comparisons(self):
        for changes in (dict(profile="lab"), dict(protocol="Quhash/2"),
                        dict(batch_size=200, median_attempts_s=200)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare({"source": "measured", "devices": [
                    {"bench": result(), "wall_watts": 20, "label": "A"},
                    {"bench": result(**changes), "wall_watts": 30, "label": "B"}]})

    def test_matching_timed_operations(self):
        for timed in ("digests", "search"):
            with self.subTest(timed=timed):
                entries = [{"bench": result(timed=timed), "wall_watts": 10, "label": label}
                           for label in ("A", "B")]
                source, key, rows = compare({"source": "synthetic", "devices": entries})
                self.assertEqual(key, ("Quhash/1", "demo", 100))
                self.assertEqual([row["timed"] for row in rows], [timed, timed])
                self.assertEqual(rows[0]["attempts_per_joule"], 5)
                out = StringIO()
                with redirect_stdout(out):
                    report(source, key, rows)
                self.assertIn(f"Timed operation | {timed}", out.getvalue())

    def test_compares_cpu_digests_with_device_search(self):
        source, key, rows = compare({"source": "synthetic", "devices": [
            {"bench": result(timed="digests"), "wall_watts": 10, "label": "CPU"},
            {"bench": result(timed="search"), "wall_watts": 20, "label": "GPU"}]})
        self.assertEqual([row["attempts_per_joule"] for row in rows], [5, 2.5])
        out = StringIO()
        with redirect_stdout(out):
            report(source, key, rows)
        self.assertIn("compute every attempt", out.getvalue())
        cpu, gpu = out.getvalue().split("\nGPU")
        self.assertIn("Timed operation | digests", cpu)
        self.assertIn("Timed operation | search", gpu)

    def test_rejects_unlabeled_timings_beside_labeled_ones(self):
        legacy, digests, search = result(), result(timed="digests"), result(timed="search")
        for first, second in [(legacy, digests), (search, legacy)]:
            with self.subTest(first=first.get("timed"), second=second.get("timed")):
                with self.assertRaisesRegex(ValueError, "without a timed field"):
                    compare({"source": "synthetic", "devices": [
                        {"bench": first, "wall_watts": 10, "label": "A"},
                        {"bench": second, "wall_watts": 20, "label": "B"}]})

    def test_rejects_invalid_timed_operations(self):
        for bad in (None, True, 1, [], {}, "", "legacy", "Search", "digests "):
            with self.subTest(timed=bad), self.assertRaisesRegex(ValueError, "timed"):
                measure(result(timed=bad), 10)

    def test_numbers_are_positive_finite_and_never_booleans(self):
        for bad in [None, "1", True, 0, -1, float("nan"), float("inf")]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    measure(result(), bad)
                for changes in (dict(samples_s=[1, bad, 1]), dict(batch_size=bad),
                                dict(median_attempts_s=bad)):
                    with self.assertRaises(ValueError):
                        measure(result(**changes), 50)

    def test_rejects_incomplete_or_contradictory_data(self):
        for bench in [result(samples_s=[]), result(samples_s=[1]*31), result(profile="x"),
                      result(device=""), result(median_attempts_s=101)]:
            with self.assertRaises(ValueError):
                measure(bench, 50)
        item = {"bench": result(), "wall_watts": 10}
        for data in [{"devices": [item]}, {"source": "estimated", "devices": []},
                     {"source": "measured", "devices": [item, item]}]:
            with self.assertRaises(ValueError):
                compare(data)

    def test_relative_file_and_disclosure(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "run.json").write_text(json.dumps(result()), encoding="utf-8")
            entry = {"bench": "run.json", "wall_watts": 90, "label": "Desktop"}
            for source, heading in [("measured", "USER-REPORTED MEASUREMENTS"),
                                    ("estimated", "ESTIMATES")]:
                out = StringIO()
                with redirect_stdout(out):
                    report(*compare({"source": source, "devices": [entry]}, directory))
                self.assertIn(heading, out.getvalue())
                self.assertIn("Desktop (CPU)", out.getvalue())

    def test_demo_is_identified_as_synthetic(self):
        example = Path(__file__).resolve().parents[1] / "examples" / "power.json"
        source, key, rows = compare(read_json(example), example.parent)
        out = StringIO()
        with redirect_stdout(out):
            report(source, key, rows)
        self.assertIn("SYNTHETIC EXAMPLE", out.getvalue())
        self.assertIn("Timed operation | unspecified (legacy)", out.getvalue())
        self.assertAlmostEqual(rows[0]["attempts_per_joule"], 102.4)
        self.assertAlmostEqual(rows[1]["attempts_per_joule"], 81.92)
