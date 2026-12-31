"""Portable checks of the adapted shader and opt-in tests on real Metal devices."""
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import quhash as q
from gpu import metal


class MetalTests(unittest.TestCase):
    job = q.Job.parse(q.example())
    source = metal._KERNEL.read_text(encoding="utf-8")

    def test_checked_translation(self):
        shader = metal._adapt(self.source)
        self.assertEqual(shader.count("[[thread_position_in_grid]]"), 2)
        self.assertNotRegex(shader, r"\b(ulong|long|size_t|get_global_id)\b")
        for changed in (self.source.replace("ulong first", "uint first"),
                        self.source * 2, self.source + "\n__kernel void unexpected();"):
            self.assertRaises(RuntimeError, metal._adapt, changed)

    def test_no_fallback_and_invalid_inputs(self):
        with patch.object(metal.sys, "platform", "linux"):
            self.assertRaisesRegex(RuntimeError, "macOS", metal.Metal, self.job)
            self.assertRaisesRegex(RuntimeError, "macOS", metal.devices)
        for job in (replace(self.job, log_rows=32), replace(self.job, seed=b""),
                    replace(self.job, work=b"x" * 31)):
            self.assertRaises(ValueError, metal.Metal, job)
        engine = object.__new__(metal.Metal)
        for start, n in [(0, 0), (0, 65537), (True, 1), (-1, 1), (q.MAX, 2), (0, 1.0)]:
            self.assertRaises(ValueError, engine.batch, start, n)

    def test_device_and_memory_limits(self):
        api, device = Mock(), Mock()
        api.MTLCreateSystemDefaultDevice.return_value = device
        api.MTLCopyAllDevices.return_value = [device]
        self.assertIs(metal._device(api, None), device)
        self.assertIs(metal._device(api, 0), device)
        for index in (-1, 1, True):
            self.assertRaises(ValueError, metal._device, api, index)
        api.MTLCreateSystemDefaultDevice.return_value = None
        self.assertRaises(RuntimeError, metal._device, api, None)
        device.maxBufferLength.return_value = 256 << 20
        device.recommendedMaxWorkingSetSize.return_value = 512 << 20
        device.currentAllocatedSize.return_value = 0
        metal._check_memory(device, self.job.size)
        self.assertRaisesRegex(ValueError, "buffer", metal._check_memory, device, 1 << 30)
        device.currentAllocatedSize.return_value = 511 << 20
        self.assertRaisesRegex(ValueError, "budget", metal._check_memory, device, self.job.size)

    def test_host_batch_packing_and_readback(self):
        engine = object.__new__(metal.Metal)
        engine.job, engine._lock, engine._objc = self.job, threading.Lock(), Mock()
        engine._objc.autorelease_pool = nullcontext
        engine._evaluate, engine._work, engine._table, engine._output = [Mock() for _ in range(4)]
        launches = []

        def dispatch(pipeline, buffers, params, count):
            self.assertEqual(buffers, (engine._work, engine._table, engine._output))
            rows, low, high, n = struct.unpack("<4I", params)
            self.assertEqual((rows, n), (self.job.log_rows, count))
            start = (high << 32) + low
            launches.append((start, n))
            raw = b"".join(q.CPU(self.job).batch(start, n))
            engine._output.contents().as_buffer.side_effect = lambda size: memoryview(raw)[:size]

        engine._dispatch = dispatch
        start = (123 << 32) - 2
        with patch.object(metal, "_CHUNK", 3):
            self.assertEqual(engine.batch(start, 7), q.CPU(self.job).batch(start, 7))
        self.assertEqual(launches, [(start, 3), (start + 3, 3), (start + 6, 1)])

    def test_padded_dispatch_and_command_errors(self):
        engine = object.__new__(metal.Metal)
        engine._queue, engine._objc, engine._mtl = Mock(), Mock(), Mock()
        engine._objc.autorelease_pool = nullcontext
        engine._mtl.MTLSize = lambda x, y, z: (x, y, z)
        pipeline = Mock()
        pipeline.threadExecutionWidth.return_value = 32
        pipeline.maxTotalThreadsPerThreadgroup.return_value = 64
        command = engine._queue.commandBuffer.return_value
        encoder = command.computeCommandEncoder.return_value
        command.status.return_value = engine._mtl.MTLCommandBufferStatusCompleted
        params = struct.pack("<II", 4096, 33)
        engine._dispatch(pipeline, ("seed", "table"), params, 33)
        encoder.setBytes_length_atIndex_.assert_called_once_with(params, 8, 2)
        encoder.dispatchThreadgroups_threadsPerThreadgroup_.assert_called_once_with(
            (2, 1, 1), (32, 1, 1))
        encoder.endEncoding.assert_called_once()
        command.commit.assert_called_once()
        command.waitUntilCompleted.assert_called_once()
        command.status.return_value = "failed"
        command.error.return_value = "mock driver error"
        with self.assertRaisesRegex(RuntimeError, "mock driver error"):
            engine._dispatch(pipeline, ("seed", "table"), params, 33)

    @unittest.skipUnless(shutil.which("c++"), "A C++ compiler is needed for the shader math check")
    def test_shader_math_on_host(self):
        # Remove only Metal declarations. Both kernel bodies, including nonce carry,
        # offset handling and the padded thread guards, execute as C++ on the host.
        math = metal._adapt(self.source).split("using namespace metal;\n", 1)[1]
        math = re.sub(r"\[\[(?:buffer\(\d+\)|thread_position_in_grid)\]\]", "", math)
        wrapper = """
#include <cstdint>
#include <cstdio>
using uint = std::uint32_t;
using uchar = std::uint8_t;
#define thread
#define device
#define constant const
#define kernel
"""
        starts = [0, 181, 2**32 - 2, (0x12345678 << 32) - 1, q.MAX - 3]
        program = wrapper + math + """
int main() {
    uchar seed[32] = {SEED_BYTES}, work[32] = {WORK_BYTES};
    uchar table[4097 * 32] = {};
    for (uint base = 0; base < 4096; base += 1024) {
        uint params[] = {base, 1024};
        for (uint i = 0; i <= 1024; ++i) prepare(seed, table, params, i);
    }
    for (uint i = 4096 * 32; i < sizeof(table); ++i) if (table[i]) return 1;
    const uint batches[][4] = {RANGES};
    for (auto &params : batches) {
        uchar out[5 * 32] = {};
        for (uint i = 0; i <= 4; ++i) evaluate(work, table, out, params, i);
        for (uint i = 4 * 32; i < sizeof(out); ++i) if (out[i]) return 2;
        for (uint i = 0; i < 4 * 32; ++i) std::printf("%02x", unsigned(out[i]));
    }
}
"""
        program = program.replace("SEED_BYTES", ",".join(map(str, self.job.seed)))
        program = program.replace("WORK_BYTES", ",".join(map(str, self.job.work)))
        cases = ["{12,%dU,%dU,4}" % (n & 0xFFFFFFFF, n >> 32) for n in starts]
        program = program.replace("RANGES", ",".join(cases))
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "shader-test"
            build = subprocess.run(["c++", "-std=c++17", "-O1", "-x", "c++", "-", "-o", str(binary)],
                                   input=program, text=True, capture_output=True, timeout=30)
            self.assertEqual(build.returncode, 0, build.stderr)
            actual = subprocess.check_output([str(binary)], text=True, timeout=15)
        self.assertEqual(actual, "".join(self.job.digest(n + i).hex() for n in starts for i in range(4)))

    @unittest.skipUnless("QUHASH_METAL_DEVICE" in os.environ,
                         "Set QUHASH_METAL_DEVICE to default or a device index on macOS")
    def test_real_metal(self):
        selected = os.environ["QUHASH_METAL_DEVICE"]
        index = None if selected == "default" else int(selected)
        engine = metal.Metal(self.job, index)
        cpu = q.CPU(self.job, full=True)
        for first, count in [(0, 1), (2**32 - 3, 7), (q.MAX - 64, 65), (0, 16385)]:
            self.assertEqual(engine.batch(first, count), cpu.batch(first, count))
        self.assertEqual(q.solve(q.example(), engine, 0, 256)["nonce"], "182")
        # The lab table spans multiple prepare launches on the device.
        lab = q.Job.parse(q.example("lab"))
        self.assertEqual(metal.Metal(lab, index).batch(2**32 - 2, 5), q.CPU(lab).batch(2**32 - 2, 5))


if __name__ == "__main__":
    unittest.main()
