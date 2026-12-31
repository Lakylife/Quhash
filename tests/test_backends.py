"""Check the units shared by CLI device selection, batch execution and verification."""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import quhash as q

ADAPTERS = (("opencl", "opencl_backend", "OpenCL"),
            ("cuda", "gpu.cuda", "CUDA"),
            ("metal", "gpu.metal", "Metal"))


class BackendSelection(unittest.TestCase):
    def cli(self, *args):
        buf = io.StringIO()
        with patch("sys.argv", ["quhash.py", *args]), redirect_stdout(buf):
            self.assertEqual(q.main(), 0)
        return json.loads(buf.getvalue())

    def test_device_lists(self):
        for backend, module, _ in ADAPTERS:
            with self.subTest(backend=backend), patch(f"{module}.devices") as devices:
                devices.return_value = [{"index": 2, "type": "GPU", "name": "fixture"}]
                self.assertEqual(self.cli("devices", "--backend", backend), devices.return_value)
                devices.assert_called_once_with()

    def test_device_index_requires_device_backend(self):
        for backend in ("full", "light"):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "--device"):
                self.cli("bench", "--backend", backend, "--device", "0")

    def test_bench_records_wall_time_only_for_measured_batches(self):
        with patch("quhash.time.time_ns", side_effect=[123456789, 345678912]):
            result = self.cli("bench", "--backend", "light", "--count", "2", "--runs", "2")
        self.assertEqual(result["sample_start_unix_us"], [123456, 345678])
        self.assertEqual(len(result["samples_s"]), 2)

    def test_demo_dispatch(self):
        for backend, module, name in ADAPTERS:
            with self.subTest(backend=backend), patch(f"{module}.{name}") as engine:
                engine.side_effect = lambda job, index: q.CPU(job, full=True)
                result = self.cli("demo", "--backend", backend, "--device", "3")
                engine.assert_called_once_with(q.Job.parse(q.example()), 3)
                self.assertTrue(result["verified"])
                self.assertEqual(result["proof"]["nonce"], "182")

    def test_backend_errors_never_switch_to_cpu(self):
        for backend, module, name in ADAPTERS:
            with patch(f"{module}.{name}", side_effect=RuntimeError("unavailable")):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    self.cli("bench", "--backend", backend)
        with self.assertRaises(ValueError):
            q.engine_for(q.Job.parse(q.example()), SimpleNamespace(backend="unknown"))

    def test_incomplete_or_extra_batch_is_invalid(self):
        engine = q.CPU(q.Job.parse(q.example()))
        for size in (0, 3):
            with patch.object(engine, "batch", return_value=[bytes(32)] * size):
                with self.assertRaisesRegex(ValueError, "incomplete batch"):
                    q.solve(q.example(), engine, 0, 2)
