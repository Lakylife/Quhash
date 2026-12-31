"""Check the units shared by CLI device selection, batch execution and verification."""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import quhash as q

ADAPTERS = (("opencl", "opencl_backend", "OpenCL"),
            ("cuda", "gpu.cuda", "CUDA"),
            ("metal", "gpu.metal", "Metal"))


class Device(q.CPU):
    """A CPU engine with the search method of a device backend."""

    def search(self, first, count):
        q.window(first, count)
        return q.first_hit(first, bytes(d <= self.job.target for d in self.batch(first, count)))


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

    def test_device_search_uses_large_launches(self):
        ctx = q.example()
        engine = Device(q.Job.parse(ctx))
        self.assertEqual(q.solve(ctx, engine, 0, 256)["nonce"], "182")
        self.assertIsNone(q.solve(ctx, engine, 0, 182))
        with patch.object(engine, "batch") as batch, patch.object(engine, "search") as search:
            search.return_value = None
            self.assertIsNone(q.solve(ctx, engine, 5, 2 * q.BATCH + 1))
            self.assertEqual(search.call_args_list, [
                call(5, q.BATCH), call(5 + q.BATCH, q.BATCH), call(5 + 2 * q.BATCH, 1)])
            search.reset_mock()
            self.assertIsNone(q.solve(ctx, engine, q.MAX - 2, 3, batch=2))
            self.assertEqual(search.call_args_list, [call(q.MAX - 2, 2), call(q.MAX, 1)])
            search.return_value = 181  # Above the target.
            with self.assertRaisesRegex(ValueError, "light verifier"):
                q.solve(ctx, engine, 0, 256)
            batch.assert_not_called()
            for first, count in [(0, 0), (-1, 1), (q.MAX, 2), (0, True)]:
                self.assertRaises(ValueError, q.solve, ctx, engine, first, count)

    def test_device_nonce_must_belong_to_current_batch(self):
        ctx = q.example()
        engine = Device(q.Job.parse(ctx))
        # 182 is a valid proof, including when a faulty device reports it too early.
        for first, count, batch, replies in [
                (0, 1, 1, [182]), (183, 1, 1, [182]), (181, 2, 1, [182]),
                (179, 3, 2, [None, 182]), (182, 2, 1, [None, 182]),
                (0, 2, 2, [True]), (182, 1, 1, [182.0]), (182, 1, 1, ["182"])]:
            with self.subTest(first=first, count=count, replies=replies), \
                    patch.object(engine, "search", side_effect=replies), \
                    patch.object(q.Job, "digest") as digest:
                with self.assertRaisesRegex(ValueError, "current batch"):
                    q.solve(ctx, engine, first, count, batch)
                digest.assert_not_called()
        with patch.object(engine, "search", side_effect=[None, 182]):
            self.assertEqual(q.solve(ctx, engine, 181, 2, batch=1)["nonce"], "182")

    def test_device_nonce_accepts_uint64_endpoints(self):
        ctx = dict(q.example(), target="ff" * 32)
        engine = Device(q.Job.parse(ctx))
        for nonce in (0, q.MAX):
            with self.subTest(nonce=nonce):
                self.assertEqual(q.solve(ctx, engine, nonce, 1)["nonce"], str(nonce))

    def test_cpu_search_can_exceed_one_batch(self):
        ctx = q.example()
        engine = q.CPU(q.Job.parse(ctx))
        with patch.object(engine, "batch", side_effect=lambda first, count: [b"\xff" * 32] * count) as batch:
            self.assertIsNone(q.solve(ctx, engine, 0, q.BATCH + 1))
            self.assertEqual(batch.call_args_list[0], call(0, 128))
            self.assertEqual(batch.call_args_list[-1], call(q.BATCH, 1))

    def test_bench_times_and_checks_device_search(self):
        args = ("bench", "--backend", "opencl", "--count", "300", "--runs", "2")
        with patch("opencl_backend.OpenCL", side_effect=lambda job, index: Device(job)):
            self.assertEqual(self.cli(*args)["timed"], "search")
        self.assertEqual(self.cli("bench", "--backend", "light", "--count", "2")["timed"], "digests")
        for wrong in (None, 181):
            engine = Device(q.Job.parse(q.example()))
            engine.search = Mock(side_effect=[engine.search(q.MAX - 299, 300), wrong])
            with patch("opencl_backend.OpenCL", return_value=engine):
                with self.assertRaisesRegex(ValueError, "Search differs"):
                    self.cli(*args)

    def test_bench_rejects_invalid_device_nonce(self):
        args = ("bench", "--backend", "opencl", "--count", "183", "--runs", "1")
        for replies in ([182], [None, 182.0], [None, 183]):
            engine = Device(q.Job.parse(q.example()))
            engine.search = Mock(side_effect=replies)
            with self.subTest(replies=replies), patch("opencl_backend.OpenCL", return_value=engine):
                with self.assertRaisesRegex(ValueError, "current batch"):
                    self.cli(*args)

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
