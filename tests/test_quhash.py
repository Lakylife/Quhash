"""Portable vectors and integration tests. No external servers or live accounts."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import quhash as q

HERE = Path(__file__).resolve().parents[1]
KNOWN = [
    ("demo", 4096, 182, "00e9d8cc813393721ae3f93a2c5df0fc32a6b577ca21ab9524beaf52e32c24fa"),
    ("demo", 0, 0, "b0fdfcada0e8240c323a69cde785b59cbe82d60ae1da2c748604ca0b86a32674"),
    ("lab", 4095, 2**32, "24552d23a8fb62e24782b89b7cd268f42a129f9d86fec25e970d5c91cd7bf898"),
    ("lab", 4096, 0, "2e53226bdc3661a084149ad0f73b53ba6180ec78c5a6d4116691a8f436d35cba"),
    ("field", q.MAX, q.MAX, "29f718f2204c85ad431d057d6311ec8cb2759c0089a9e69d63cbfef699227542"),
]
PROOF = {"nonce": "182", "digest": KNOWN[0][3]}


class Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.job = q.Job.parse(q.example())
        cls.cpu = q.CPU(cls.job, full=True)

    def test_digest_vectors(self):
        for profile, height, nonce, expected in KNOWN:
            ctx = dict(q.example(profile), height=str(height))
            self.assertEqual(q.Job.parse(ctx).digest(nonce).hex(), expected)

    def test_first_proof(self):
        self.assertIsNone(q.solve(q.example(), self.cpu, 0, 182))
        self.assertEqual(q.solve(q.example(), self.cpu, 0, 183), PROOF)
        self.assertTrue(q.verify(q.example(), PROOF))

    def test_solve_rejects_mismatched_engine_before_scanning(self):
        context = q.example()
        for change in (dict(height="4097"), dict(profile="lab"), dict(target="ff" * 32)):
            stale = q.CPU(q.Job.parse(dict(context, **change)))
            with self.subTest(change=change), patch.object(stale, "batch") as batch:
                with self.assertRaisesRegex(ValueError, "context"):
                    q.solve(context, stale, 182, 1)
                batch.assert_not_called()
        self.assertEqual(q.solve(context, self.cpu, 182, 1), PROOF)

    def test_proof_cannot_change_context(self):
        for name, value in [("network", 2), ("height", "4097"), ("header", "ab"*32),
                            ("target", "ff"*32), ("anchor", "01"*32), ("profile", "lab")]:
            self.assertFalse(q.verify(dict(q.example(), **{name: value}), PROOF))
            self.assertFalse(q.verify(q.example(), dict(PROOF, **{name: value})))

    def test_invalid_claims(self):
        for n in [182, "0182", "-1", "182 ", "0", str(2**64), None, True]:
            self.assertFalse(q.verify(q.example(), dict(PROOF, nonce=n)))
        for d in [None, "00"*32, PROOF["digest"].upper(), PROOF["digest"][:-1]]:
            self.assertFalse(q.verify(q.example(), dict(PROOF, digest=d)))
        exact = self.job.digest(181)
        self.assertGreater(exact, self.job.target)
        self.assertFalse(q.verify(q.example(), {"nonce": "181", "digest": exact.hex()}))

    def test_bad_context(self):
        for name, value in [("network", True), ("network", 0), ("network", 2**32),
                            ("height", 4096), ("height", "01"), ("profile", []),
                            ("header", "ff"), ("height", str(2**64)), ("target", "00"*32)]:
            self.assertFalse(q.verify(dict(q.example(), **{name: value}), PROOF))

    def test_bank_coverage(self):
        for p in q.PROFILES:
            job = q.Job.parse(q.example(p))
            for n in (0, 1, 182, q.MAX):
                trace = []
                job.digest(n, trace=trace)
                self.assertEqual(len(trace), 32)
                for k in range(0, 32, 8):
                    self.assertEqual(sorted(i >> (job.log_rows-3) for i in trace[k:k+8]),
                                     list(range(8)))

    def test_epoch(self):
        parsed = [q.Job.parse(dict(q.example(), height=str(n))) for n in (4095,4096,8191,8192)]
        self.assertEqual(parsed[1].seed, parsed[2].seed)
        self.assertEqual(len(set(x.seed for x in parsed)), 3)
        self.assertEqual(len(set(x.work for x in parsed)), 4)

    def test_full_and_light(self):
        for n in (0, 2**32-1, q.MAX-2):
            self.assertEqual(self.cpu.batch(n, 3), q.CPU(self.job).batch(n, 3))

    def test_invalid_ranges(self):
        for a,b in [(0,0), (0,65537), (-1,1), (q.MAX,2), (1,True)]:
            with self.assertRaises(ValueError):
                self.cpu.batch(a,b)

    def test_untrusted_device_output(self):
        class Fault:
            job = self.job
            def batch(self, start, count):
                return [bytes(32)] * count
        with self.assertRaises(ValueError):
            q.solve(q.example(), Fault(), 0, 1)

    def test_file_formats(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"test.json"
            p.write_text(json.dumps(PROOF), encoding="utf-8-sig")
            self.assertEqual(q.load(p), PROOF)
            for raw in (b'{"nonce":"10","nonce":"182"}', b' '*4096+b'{}', b'\xff'):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    q.load(p)

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_node_import_from_stdin(self):
        program = """import {digest, verify} from './verify.mjs';
        console.log(typeof digest, typeof verify);"""
        result = subprocess.run(["node", "--input-type=module", "-"], cwd=HERE,
                                input=program, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "function function")

    @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
    def test_node_verifier(self):
        program = """import {digest} from './verify.mjs';
        import {readFileSync} from 'node:fs';
        for(const [ctx,n] of JSON.parse(readFileSync(0,'utf8'))) console.log(digest(ctx,n));"""
        inputs = [[dict(q.example(p),height=str(ht)),str(n)] for p,ht,n,_ in KNOWN]
        result = subprocess.run(["node","--input-type=module","-e",program],cwd=HERE,
                                input=json.dumps(inputs),text=True,capture_output=True,check=True)
        self.assertEqual(result.stdout.splitlines(),[v[-1] for v in KNOWN])
        with tempfile.TemporaryDirectory() as td:
            c, p = Path(td)/"ctx.json", Path(td)/"proof.json"
            c.write_text(json.dumps(q.example()), encoding="utf-8")
            for proof, code in [(json.dumps(PROOF),0), (json.dumps(dict(PROOF,nonce="0")),1),
                                ('{"nonce":"0",'+json.dumps(PROOF)[1:],1), (' '*4097,1)]:
                p.write_text(proof, encoding="utf-8-sig")
                run = subprocess.run(["node", str(HERE/"verify.mjs"), str(c), str(p)],
                                     capture_output=True)
                self.assertEqual(run.returncode,code)

    if os.name == "posix":
        @unittest.skipUnless(shutil.which("node"), "Node.js is not installed")
        def test_node_verifier_through_symlink(self):
            # Exiting with 0 before checking anything would accept every proof.
            with tempfile.TemporaryDirectory() as td:
                link, c, p = (Path(td)/name for name in ("link.mjs", "ctx.json", "proof.json"))
                link.symlink_to(HERE/"verify.mjs")
                c.write_text(json.dumps(q.example()), encoding="utf-8")
                for proof, code, reply in [(PROOF, 0, "Valid"), (dict(PROOF, nonce="0"), 1, "Invalid")]:
                    p.write_text(json.dumps(proof), encoding="utf-8")
                    for flags in ([], ["--preserve-symlinks-main"]):
                        with self.subTest(code=code, flags=flags):
                            run = subprocess.run(["node", *flags, str(link), str(c), str(p)],
                                                 text=True, capture_output=True, timeout=15)
                            self.assertEqual(run.returncode, code, run.stderr)
                            self.assertTrue(run.stdout.startswith(reply))

    @unittest.skipUnless("QUHASH_TEST_DEVICE" in os.environ, "Set QUHASH_TEST_DEVICE to run the OpenCL test")
    def test_opencl(self):
        from opencl_backend import OpenCL
        index = int(os.environ["QUHASH_TEST_DEVICE"])
        engine = OpenCL(self.job, index)
        for start in [0,2**32-32,q.MAX-63]:
            self.assertEqual(engine.batch(start,64), self.cpu.batch(start,64))
        self.assertEqual(q.solve(q.example(),engine,0,256),PROOF)
        self.assertIsNone(engine.search(0,182))
        self.assertEqual(engine.search(0,65536),182)
        for start in [1000,2**32-300,q.MAX-999]:
            hits = [n for n, d in enumerate(self.cpu.batch(start,1000), start) if d <= self.job.target]
            self.assertEqual(engine.search(start,1000), hits[0] if hits else None)
        # A lab table spans multiple prepare launches with nonzero offsets.
        lab = q.Job.parse(q.example("lab"))
        self.assertEqual(OpenCL(lab, index).batch(2**32 - 2, 5), q.CPU(lab).batch(2**32 - 2, 5))
        # Repeat with the table in four buffers, as on a device with a low allocation limit.
        with patch("opencl_backend._parts", return_value=4):
            engine, lab_engine = OpenCL(self.job, index), OpenCL(lab, index)
        for start in [0,2**32-32,q.MAX-63]:
            self.assertEqual(engine.batch(start,64), self.cpu.batch(start,64))
            self.assertEqual(lab_engine.batch(start,64), q.CPU(lab).batch(start,64))
        self.assertIsNone(engine.search(0,182))
        self.assertEqual(engine.search(0,65536),182)
