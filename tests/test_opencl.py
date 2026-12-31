"""Exercise the OpenCL host adapter without requiring a driver or NumPy."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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
        with self.assertRaisesRegex(RuntimeError, "OpenCL execution failed"):
            engine.batch(0, 1)
        self.assertFalse(engine._lock.locked())
