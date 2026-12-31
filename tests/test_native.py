"""Cross-check the optional C++ CLI against the Quhash/1 Python reference."""
from contextlib import redirect_stderr
from io import StringIO
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import quhash as q
from benchmarks.energy import measure
from native import runner as native_runner
from tests.test_quhash import KNOWN


@unittest.skipUnless("QUHASH_NATIVE" in os.environ, "Set QUHASH_NATIVE to the absolute CLI path")
class NativeTests(unittest.TestCase):
    def cli(self, action, ctx, *args, status=0, prefix=()):
        binary = os.environ["QUHASH_NATIVE"]
        self.assertTrue(Path(binary).is_absolute(), "QUHASH_NATIVE must be an absolute path")
        fields = ("profile", "network", "height", "anchor", "header", "target")
        cmd = [binary, action, *(str(ctx[k]) for k in fields), *map(str, args)]
        result = subprocess.run([*prefix, *cmd], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, status, f"{cmd[1:]}\n{result.stderr[:500]}")
        return result.stdout

    def test_published_vectors(self):
        for profile, height, nonce, expected in KNOWN:
            with self.subTest(profile=profile, height=height, nonce=nonce):
                ctx = dict(q.example(profile), height=str(height))
                self.assertEqual(self.cli("digest", ctx, nonce).splitlines(), [expected])
                proof = {"nonce": str(nonce), "digest": expected}
                self.cli("verify", ctx, nonce, expected, status=0 if q.verify(ctx, proof) else 1)

    def test_custom_epoch_boundaries(self):
        for network, height in [(42, 4095), (42, 4096), (42, 8191), (42, 8192), (2**32-1, q.MAX)]:
            with self.subTest(network=network, height=height):
                ctx = dict(q.example(), network=network, height=str(height), anchor="09"*32,
                           header=bytes(range(32)).hex(), target="ff"*32)
                digest = q.Job.parse(ctx).digest(q.MAX).hex()
                self.assertEqual(self.cli("digest", ctx, q.MAX).splitlines(), [digest])
                self.cli("verify", ctx, q.MAX, digest)

    def test_wrong_digest_context_and_target(self):
        ctx = q.example()
        _, _, nonce, digest = KNOWN[0]
        self.cli("verify", ctx, nonce, "00"*32, status=1)
        self.cli("verify", dict(ctx, network=2), nonce, digest, status=1)
        job = q.Job.parse(ctx)
        exact = job.digest(181)
        self.assertGreater(exact, job.target)
        self.cli("verify", ctx, 181, exact.hex(), status=1)

    def test_malformed_context_and_proof(self):
        ctx = q.example()
        for field, value in [("network", 0), ("network", 2**32), ("network", "01"),
                             ("profile", "unknown"), ("height", q.MAX+1), ("height", "00"),
                             ("anchor", "AA"*32), ("header", "ab"*31), ("target", "00"*32)]:
            with self.subTest(field=field, value=value):
                self.cli("digest", dict(ctx, **{field: value}), 0, status=2)
        for nonce in ["", "+1", "-1", "0182", "182 ", q.MAX+1]:
            with self.subTest(nonce=nonce):
                self.cli("verify", ctx, nonce, KNOWN[0][3], status=2)
        for digest in ["", "AA"*32, "zz"*32, "0"*63, "0"*65]:
            with self.subTest(digest=digest):
                self.cli("verify", ctx, 182, digest, status=2)

    def test_batch_across_integer_boundaries(self):
        ctx = q.example()
        job = q.Job.parse(ctx)
        for first in (0, 2**32-2, q.MAX-3):
            expected = [job.digest(first + i).hex() for i in range(4)]
            for mode in ("light", "full"):
                with self.subTest(first=first, mode=mode):
                    output = self.cli("batch", ctx, first, 4, mode)
                    self.assertEqual(output.splitlines(), expected)

    if sys.platform == "linux" and shutil.which("prlimit"):
        def test_full_batch_with_thread_limit(self):
            # Limit only the child. Linux counts threads against the process limit.
            ctx = q.example()
            expected = self.cli("batch", ctx, 0, 256, "light")
            output = self.cli("batch", ctx, 0, 256, "full", prefix=("prlimit", "--nproc=1", "--"))
            self.assertEqual(output, expected)

    def test_invalid_ranges_and_modes(self):
        for args in [(0, 0, "light"), (-1, 1, "light"), (q.MAX, 2, "full"),
                     (0, 65537, "light"), (0, 1, "other")]:
            with self.subTest(batch=args):
                self.cli("batch", q.example(), *args, status=2)
        for args in [("light", 0, 2), ("light", 1, 0), ("full", 1, 31), ("other", 1, 2)]:
            with self.subTest(bench=args):
                self.cli("bench", q.example(), *args, status=2)

    def test_write_failures_are_runtime_errors(self):
        ctx = q.example()
        fields = [str(ctx[k]) for k in ("profile", "network", "height", "anchor", "header", "target")]
        commands = [
            ["--help"], ["digest", *fields, "182"], ["batch", *fields, "0", "1", "light"],
            ["bench", *fields, "light", "1", "1"], ["scan", *fields, "0", "1", "light", "1"],
            ["worker", *fields, "light"], ["verify", *fields, "182", KNOWN[0][3]],
            ["verify", *fields, "183", KNOWN[0][3]],
        ]
        # A read-only file makes even a buffered, single-line write fail on flush.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "read-only"
            path.touch()
            for args in commands:
                with self.subTest(args=args), path.open("rb") as sink:
                    result = subprocess.run([os.environ["QUHASH_NATIVE"], *args],
                                            input=b"0 1 1\n", stdout=sink,
                                            stderr=subprocess.PIPE, timeout=15)
                    self.assertEqual(result.returncode, 3, result.stderr)
                    self.assertIn(b"Unable to write", result.stderr)

    def test_runner_preserves_native_errors(self):
        for status in (2, 3):
            failure = subprocess.CompletedProcess([], status, "", "Native process failed")
            with self.subTest(status=status), patch("native.runner.subprocess.run", return_value=failure):
                with redirect_stderr(StringIO()) as errors:
                    self.assertEqual(native_runner.main(["demo"]), status)
                self.assertIn(failure.stderr, errors.getvalue())

    def test_benchmark_compatible_with_energy_report(self):
        ctx = q.example()
        for mode in ("light", "full"):
            with self.subTest(mode=mode):
                output = json.loads(self.cli("bench", ctx, mode, 32, 3))
                self.assertEqual(output["timed"], "digests")
                key, _ = measure(output, watts=100)  # Placeholder for a format check only.
                self.assertEqual(key, ("Quhash/1", "demo", 32))
                self.assertEqual(len(output["samples_s"]), 3)
                self.assertEqual(len(output["sample_start_unix_us"]), 3)
                for start in output["sample_start_unix_us"]:
                    self.assertIs(type(start), int)
                    self.assertGreater(start, 0)
                self.assertTrue(math.isfinite(output["setup_s"]) and output["setup_s"] >= 0)
                self.assertEqual(output["table_bytes"], q.Job.parse(ctx).size if mode == "full" else 0)

    def test_json_runner_and_node_interoperability(self):
        def runner(*args, expected=0):
            command = [sys.executable, "-B", "-m", "native.runner", *map(str, args)]
            proc = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, expected, proc.stderr)
            return proc.stdout.strip()

        obj = json.loads(runner("demo"))
        self.assertTrue(obj["verified"])
        self.assertEqual(obj["proof"]["nonce"], "182")
        self.assertTrue(q.verify(obj["context"], obj["proof"]))
        with tempfile.TemporaryDirectory() as tmp:
            context, proof = Path(tmp) / "ctx.json", Path(tmp) / "proof.json"
            context.write_text(json.dumps(obj["context"]), encoding="utf-8")
            proof.write_text(json.dumps(obj["proof"]), encoding="utf-8")
            self.assertEqual(runner("digest", context, 182), obj["proof"]["digest"])
            runner("verify", context, proof)
            if shutil.which("node"):
                verifier = Path(__file__).resolve().parents[1] / "verify.mjs"
                subprocess.run(["node", verifier, context, proof], check=True,
                               capture_output=True, timeout=15)
            proof.write_text(json.dumps(dict(obj["proof"], nonce="183")), encoding="utf-8")
            runner("verify", context, proof, expected=1)
            proof.write_text('{"nonce":"1","nonce":"2"}', encoding="utf-8")
            runner("verify", context, proof, expected=2)
            runner("digest", context, "0182", expected=2)

    def test_three_implementations(self):
        if not shutil.which("node"):
            self.skipTest("Node.js is not installed")
        jobs = []
        for i in range(24):
            ctx = dict(q.example(("demo", "lab", "field")[i % 3]),
                       height=str(4095 + i * 4097), network=1 + i * 7919,
                       anchor=q.h(b"anchor" + bytes([i])).hex(),
                       header=q.h(b"header" + bytes([i])).hex())
            nonce = q.MAX - (1 << i)
            jobs.append((ctx, str(nonce)))
        program = """
import {digest} from './verify.mjs';
import {readFileSync} from 'node:fs';
const jobs = JSON.parse(readFileSync(0,'utf8'));
console.log(JSON.stringify(jobs.map(([ctx,n]) => digest(ctx,n))));
"""
        node = subprocess.run(["node", "--input-type=module", "-e", program],
                              cwd=Path(__file__).resolve().parents[1], text=True, check=True,
                              input=json.dumps(jobs), capture_output=True, timeout=15)
        reference = [q.Job.parse(c).digest(int(n)).hex() for c, n in jobs]
        self.assertEqual(json.loads(node.stdout), reference)
        self.assertEqual([self.cli("digest", c, n).strip() for c, n in jobs], reference)
