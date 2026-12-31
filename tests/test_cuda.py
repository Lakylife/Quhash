"""Portable adapter checks plus an opt-in comparison on an NVIDIA device."""
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import quhash as q
from gpu import cuda


class Adapter(unittest.TestCase):
    def setUp(self):
        self.job = q.Job.parse(q.example())

    def test_source_has_cuda_entry_points_and_explicit_width(self):
        code = cuda.source()
        for name in ("prepare", "evaluate", "search"):
            self.assertEqual(code.count(f'extern "C" __global__ void {name}('), 1)
        self.assertIn("unsigned long long first", code)
        self.assertNotIn("get_global_id", code)
        self.assertNotIn("__kernel ", code)

    def test_fail_closed_if_kernel_layout_changes(self):
        with patch.object(Path, "read_text", return_value="__kernel void changed() {}"):
            with self.assertRaises(RuntimeError):
                cuda.source()

    def test_no_implicit_fallback(self):
        with patch.dict(sys.modules, {"cupy": None}):
            with self.assertRaisesRegex(RuntimeError, "CuPy"):
                cuda.CUDA(self.job)

    def test_device_selection_and_memory(self):
        cp = MagicMock()
        cp.cuda.runtime.getDeviceCount.return_value = 1
        cp.cuda.Device.return_value.mem_info = (self.job.size - 1, self.job.size * 16)
        with patch.object(cuda, "_cupy", return_value=cp):
            for bad in (True, -1, 1, "0"):
                with self.subTest(index=bad), self.assertRaises(ValueError):
                    cuda.CUDA(self.job, bad)
            with self.assertRaisesRegex(ValueError, "memory"):
                cuda.CUDA(self.job)
        cp.cuda.Device.assert_called_once_with(0)
        cp.empty.assert_not_called()

    def test_unsafe_inputs_are_rejected_before_launch(self):
        for job in (replace(self.job, seed=b""), replace(self.job, work=b"x"*33),
                    replace(self.job, log_rows=0), replace(self.job, log_rows=63)):
            with self.assertRaises(ValueError):
                cuda.CUDA(job)
        engine = cuda.CUDA.__new__(cuda.CUDA)
        for first, count in [(0, 0), (0, 65537), (-1, 1), (q.MAX, 2), (True, 1), (0, False)]:
            with self.subTest(first=first, count=count):
                self.assertRaises(ValueError, engine.batch, first, count)
                self.assertRaises(ValueError, engine.search, first, count)

    def test_search_reads_one_flag_per_nonce(self):
        engine = cuda.CUDA.__new__(cuda.CUDA)
        engine.job, engine.device, cp = self.job, MagicMock(), MagicMock()
        cp.uint32 = cp.uint64 = int
        engine._cp, engine._work, engine._table, engine._target = cp, "work", "table", "target"
        engine._search = MagicMock()
        for flags, expected in [(bytes(130), None), (bytes(129) + b"\1", 10 + 129)]:
            cp.asnumpy.return_value.tobytes.return_value = flags
            self.assertEqual(engine.search(10, 130), expected)
        cp.empty.assert_called_with(130, dtype=cp.uint8)
        engine._search.assert_called_with(
            (2,), (128,), ("work", "table", 12, 10, "target", cp.empty.return_value, 130))

    @unittest.skipUnless(shutil.which("c++") and os.name == "posix", "POSIX C++17 compiler required")
    def test_shared_body_on_host(self):
        # Simulate the indexing builtins only. This test cannot check a CUDA driver or GPU.
        prelude = """
#include <cstddef>
#include <cstdio>
#define __constant__
#define __device__
#define __global__
struct Dim { unsigned int x; } blockIdx, blockDim, threadIdx;
"""
        harness = """
int main() {
    unsigned char seed[32], work[32], target[32];
    if (std::fread(seed, 1, 32, stdin) != 32 || std::fread(work, 1, 32, stdin) != 32 ||
        std::fread(target, 1, 32, stdin) != 32) return 2;
    constexpr unsigned rows = 4096, pad = 128;
    static unsigned char table[(rows + pad) * 32], output[(131 + pad) * 32], hits[131 + pad];
    blockDim.x = 128;
    // The second launch starts at a nonzero offset. Both have extra threads.
    for (unsigned base = 0; base < rows; base += 2049) {
        unsigned n = base ? rows - base : 2049;
        for (blockIdx.x = 0; blockIdx.x * blockDim.x < n; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)
                prepare(seed, table, base, n);
    }
    std::fwrite(table, 1, sizeof(table), stdout);
    const unsigned long long starts[] = {0, 4294967294ULL, ~0ULL - 130};
    for (auto first : starts) {
        for (blockIdx.x = 0; blockIdx.x < 2; ++blockIdx.x)
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)
                evaluate(work, table, 12, first, output, 131),
                search(work, table, 12, first, target, hits, 131);
        std::fwrite(output, 1, sizeof(output), stdout);
        std::fwrite(hits, 1, sizeof(hits), stdout);
    }
}
"""
        with tempfile.TemporaryDirectory() as temp:
            binary = Path(temp) / "check"
            subprocess.run(["c++", "-std=c++17", "-O1", "-x", "c++", "-", "-o", str(binary)],
                           input=prelude + cuda.source() + harness, text=True, check=True, timeout=30)
            # A target near the middle of the digest space gives a mix of flags.
            target = q.CPU(self.job).batch(0, 1)[0]
            output = subprocess.run([str(binary)], input=self.job.seed + self.job.work + target,
                                    stdout=subprocess.PIPE, check=True, timeout=15).stdout
        reference = q.CPU(self.job, full=True)
        self.assertTrue(output[:self.job.size] == reference.table, "CUDA source table differs")
        self.assertEqual(output[self.job.size:self.job.size + 4096], bytes(4096))
        offset = self.job.size + 4096
        for first in (0, 2**32-2, q.MAX-130):
            digests = reference.batch(first, 131)
            for row in digests:
                self.assertEqual(output[offset:offset+32], row)
                offset += 32
            self.assertEqual(output[offset:offset+4096], bytes(4096))
            offset += 4096
            flags = bytes(row <= target for row in digests)
            self.assertEqual(set(flags), {0, 1})
            self.assertEqual(output[offset:offset+131+128], flags + bytes(128))
            offset += 131 + 128
        self.assertEqual(offset, len(output))

    @unittest.skipUnless("QUHASH_CUDA_DEVICE" in os.environ, "Set QUHASH_CUDA_DEVICE for NVIDIA hardware")
    def test_cuda_device(self):
        index = int(os.environ["QUHASH_CUDA_DEVICE"])
        engine = cuda.CUDA(self.job, index)
        reference = q.CPU(self.job)
        self.assertIs(engine.job, self.job)
        for first, count in [(0, 1), (0, 183), (2**32-1, 3), (q.MAX-128, 129), (q.MAX, 1)]:
            with self.subTest(first=first, count=count):
                result = engine.batch(first, count)
                self.assertTrue(all(type(d) is bytes for d in result))
                self.assertEqual(result, reference.batch(first, count))
        self.assertIsNone(engine.search(0, 182))
        self.assertEqual(engine.search(0, 1000), 182)
        # The lab table spans multiple prepare launches on the device.
        lab = q.Job.parse(q.example("lab"))
        self.assertEqual(cuda.CUDA(lab, index).batch(2**32 - 2, 5), q.CPU(lab).batch(2**32 - 2, 5))
