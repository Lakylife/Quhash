"""Cross-check native CPU scans and the line-oriented worker against Quhash/1."""
import json
import os
from pathlib import Path
import subprocess
import unittest

import quhash as q


@unittest.skipUnless("QUHASH_NATIVE" in os.environ, "Set QUHASH_NATIVE to the absolute CLI path")
class ScanTests(unittest.TestCase):
    def cli(self, ctx, action, *args, data=b"", status=0):
        binary = os.environ["QUHASH_NATIVE"]
        self.assertTrue(Path(binary).is_absolute())
        fields = ("profile", "network", "height", "anchor", "header", "target")
        cmd = [binary, action, *(str(ctx[k]) for k in fields), *map(str, args)]
        result = subprocess.run(cmd, input=data, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, status, result.stderr[:500])
        return [json.loads(line) for line in result.stdout.splitlines()]

    def check_batch(self, row, ctx, mode, first, count, workers):
        job = q.Job.parse(ctx)
        self.assertEqual((row["first"], row["count"], row["workers"]), (str(first), count, workers))
        self.assertEqual(row["table_bytes"], job.size if mode == "full" else 0)
        self.assertGreaterEqual(row["setup_s"], 0)
        self.assertGreater(row["elapsed_s"], 0)
        self.assertEqual(len(row["parts"]), workers)
        hits = []
        start = first
        for i, part in enumerate(row["parts"]):
            size = count // workers + (i < count % workers)
            self.assertEqual((part["first"], part["count"]), (str(start), size))
            self.assertTrue(0 < part["elapsed_s"] <= row["elapsed_s"])
            valid = [n for n in range(start, start + size) if job.digest(n) <= job.target]
            self.assertEqual(part["hits"], len(valid))
            hits.extend(valid)
            start += size
        self.assertEqual(row["hits"], len(hits))
        proof = dict(nonce=str(hits[0]), digest=job.digest(hits[0]).hex()) if hits else None
        self.assertEqual(row["proof"], proof)

    def test_known_proof_and_uneven_parts(self):
        ctx = q.example()
        for mode in ("light", "full"):
            row, = self.cli(ctx, "scan", 175, 19, mode, 3)
            self.check_batch(row, ctx, mode, 175, 19, 3)
            self.assertEqual(row["proof"]["nonce"], "182")

    def test_all_hits_through_last_uint64_nonce(self):
        ctx = dict(q.example(), target="ff" * 32)
        row, = self.cli(ctx, "scan", q.MAX - 8, 9, "light", 4)
        self.check_batch(row, ctx, "light", q.MAX - 8, 9, 4)
        self.assertEqual(row["hits"], 9)

    def test_worker_reuses_table_and_handles_eof(self):
        ctx = q.example()
        rows = self.cli(ctx, "worker", "full", data=b"0 11 2\r\n182 1 1\n4294967294 5 3")
        self.assertEqual(len(rows), 3)
        for row, args in zip(rows, [(0, 11, 2), (182, 1, 1), (2**32 - 2, 5, 3)]):
            self.check_batch(row, ctx, "full", *args)
        self.assertIsNone(rows[0]["proof"])
        self.assertEqual([r["setup_s"] for r in rows[1:]], [0, 0])

    def test_invalid_ranges_and_worker_counts(self):
        for first, count, workers in [(0, 0, 1), (0, 65537, 1), (q.MAX, 2, 1),
                                       (0, 1, 0), (0, 1, 2), (0, 65, 65)]:
            with self.subTest(first=first, count=count, workers=workers):
                self.assertEqual(self.cli(q.example(), "scan", first, count, "light",
                                          workers, status=2), [])

    def test_worker_stops_at_first_malformed_line(self):
        for bad in (b"", b"0  1 1", b"00 1 1", b"0 1 1\x00", b"0 1 1 1", b"9" * 80):
            with self.subTest(line=bad):
                data = b"182 1 1\n" + bad + b"\n0 1 1\n"
                row, = self.cli(q.example(), "worker", "light", data=data, status=2)
                self.assertEqual(row["proof"]["nonce"], "182")
