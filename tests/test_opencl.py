"""Exercise the OpenCL host adapter without requiring a driver or NumPy."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import opencl_backend as backend
import quhash as q


class OpenCLTests(unittest.TestCase):
    job = q.Job.parse(q.example())

    def setUp(self):
        self.device = SimpleNamespace(available=True, type=1, name="Test GPU", driver_version="1",
                                      max_mem_alloc_size=8 << 20, global_mem_size=16 << 20)
        cl = self.cl = MagicMock()
        cl.Error = RuntimeError
        cl.device_type.GPU = 1
        platform = MagicMock()
        platform.get_devices.return_value = [self.device]
        cl.get_platforms.return_value = [platform]
        np = SimpleNamespace(uint32=int, uint64=int)
        bindings = patch.multiple(backend, cl=cl, np=np)
        bindings.start()
        self.addCleanup(bindings.stop)

    def test_missing_bindings(self):
        with patch.object(backend, "cl", None):
            self.assertRaisesRegex(RuntimeError, "PyOpenCL", backend.devices)
            self.assertRaisesRegex(RuntimeError, "PyOpenCL", backend.OpenCL, self.job)

    def test_import_failure_keeps_its_reason(self):
        reason = "libOpenCL.so.1: cannot open shared object file"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "numpy.py").touch()
            (Path(tmp) / "pyopencl.py").write_text(f"raise ImportError({reason!r})", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", "quhash.py", "devices", "--backend", "opencl"],
                cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, PYTHONPATH=tmp),
                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1)
        self.assertIn(reason, result.stderr)

    def test_invalid_inputs_before_discovery(self):
        for job in (replace(self.job, log_rows=0), replace(self.job, log_rows=63),
                    replace(self.job, seed=b""), replace(self.job, work=b"x" * 31),
                    replace(self.job, target=bytes(32)), replace(self.job, seed=bytearray(32)),
                    SimpleNamespace(**vars(self.job), size=1)):
            self.assertRaises(ValueError, backend.OpenCL, job)
        for index in (True, -1, 0.0, "0"):
            self.assertRaises(ValueError, backend.OpenCL, self.job, index)
        self.cl.get_platforms.assert_not_called()
        engine = object.__new__(backend.OpenCL)
        for first, count in [(0, 0), (0, 65537), (-1, 1), (q.MAX, 2), (True, 1), (0, False)]:
            self.assertRaises(ValueError, engine.batch, first, count)
            self.assertRaises(ValueError, engine.search, first, count)

    def test_selection_and_memory_limits_before_allocation(self):
        self.assertEqual(backend.devices()[0]["type"], "GPU")
        self.assertRaises(ValueError, backend.OpenCL, self.job, 1)
        self.device.max_mem_alloc_size = self.job.size  # Too small for the output buffer.
        self.assertRaisesRegex(ValueError, "memory", backend.OpenCL, self.job)
        self.device.max_mem_alloc_size = 8 << 20
        self.device.global_mem_size = 4 << 20
        self.assertRaisesRegex(ValueError, "memory", backend.OpenCL, self.job)
        self.cl.Context.assert_not_called()
        self.cl.Buffer.assert_not_called()

    def test_shared_kernel_and_readback_are_serialized(self):
        engine = backend.OpenCL(self.job, 0)
        launched = threading.Event()
        second_started = threading.Event()
        operations = []

        def evaluate(queue, size, local, work, table, log_rows, first, output):
            self.assertTrue(engine._lock.locked())
            operations.append(("launch", first))
            output.data = bytes([first]) * 32
            if first == 1:
                launched.set()
                self.assertTrue(second_started.wait(5))

        def copy(queue, host, output, is_blocking):
            self.assertTrue(engine._lock.locked())
            self.assertTrue(is_blocking)
            host[:] = output.data
            operations.append(("copy", host[0]))

        engine.evaluate.side_effect = evaluate
        self.cl.enqueue_copy.side_effect = copy
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(engine.batch, 1, 1)
            self.assertTrue(launched.wait(5))
            second_started.set()
            self.assertEqual(engine.batch(2, 1), [bytes([2]) * 32])
            self.assertEqual(first.result(), [bytes([1]) * 32])
        self.assertEqual(operations, [("launch", 1), ("copy", 1), ("launch", 2), ("copy", 2)])

    def test_failed_copy_releases_lock(self):
        engine = backend.OpenCL(self.job)
        self.cl.enqueue_copy.side_effect = self.cl.Error("readback")
        for call in (engine.batch, engine.search):
            with self.assertRaisesRegex(RuntimeError, "OpenCL execution failed"):
                call(0, 1)
            self.assertFalse(engine._lock.locked())

    def test_search_reads_one_flag_per_nonce(self):
        engine = backend.OpenCL(self.job)
        for flags, expected in [(bytes(5), None), (b"\0\0\1\0\1", 102), (b"\1" * 5, 100)]:
            def copy(queue, host, output, is_blocking):
                self.assertTrue(engine._lock.locked() and is_blocking)
                self.assertEqual(len(host), 5)
                host[:] = flags

            self.cl.enqueue_copy.side_effect = copy
            self.assertEqual(engine.search(100, 5), expected)
        engine.find.assert_called_with(engine.queue, (5,), None, engine.work, *engine.tables,
                                       self.job.log_rows, 100, engine.target, engine.output)

    def test_table_splits_above_the_allocation_limit(self):
        # A 4 GB card can permit slightly less than the 1 GiB field table in one buffer.
        self.assertEqual([backend._parts(1 << 30, n) for n in (1 << 30, (1 << 30) - 65536)], [1, 4])
        lab = q.Job.parse(q.example("lab"))
        self.cl.Buffer.side_effect = lambda *args, **options: SimpleNamespace(size=args[2:])
        prepare = self.cl.Kernel.return_value
        for limit, parts in [(lab.size, 1), (lab.size - 65536, 4)]:
            with self.subTest(parts=parts):
                prepare.reset_mock()
                self.device.max_mem_alloc_size = limit
                engine = backend.OpenCL(lab)
                self.assertEqual([t.size for t in engine.tables], [(lab.size // parts,)] * parts)
                self.assertEqual(
                    [(c.kwargs["global_offset"], c.args[1], c.args[4]) for c in prepare.call_args_list],
                    [((n * 32768,), (32768,), engine.tables[n * parts // 8]) for n in range(8)])
                self.assertEqual("table3" in self.cl.Program.call_args.args[1], parts == 4)
        self.device.max_mem_alloc_size = lab.size // 4 - 1
        self.assertRaisesRegex(ValueError, "memory", backend.OpenCL, lab)

    def test_split_rejects_an_unknown_kernel(self):
        source = Path(backend.__file__).with_name("quhash.cl").read_text(encoding="utf-8")
        for changed in (source * 2, source.replace("bank * per_bank", "per_bank * bank"),
                        backend._split(source, 1024)):
            self.assertRaises(RuntimeError, backend._split, changed, 1024)

    def test_only_cpu_devices_use_small_groups(self):
        self.cl.device_type.CPU, self.cl.device_type.ACCELERATOR = 2, 4
        kernel = self.cl.Kernel.return_value
        kernel.get_work_group_info.return_value = 4096
        self.assertIsNone(backend.OpenCL(self.job)._group(128))
        kernel.get_work_group_info.assert_not_called()
        self.device.type = 2
        engine = backend.OpenCL(self.job, 0)
        self.assertEqual([engine._group(n) for n in (64, 65536, 1, 65)], [(64,), (64,), None, None])
        kernel.get_work_group_info.return_value = 1
        self.assertIsNone(backend.OpenCL(self.job, 0)._group(64))
