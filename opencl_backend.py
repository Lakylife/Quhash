"""Optional OpenCL 1.2 backend. No network, persistence or background tasks."""
from pathlib import Path
import threading

import quhash as q

try:
    import numpy as np
    import pyopencl as cl
except ImportError:
    cl = np = None

_OUTPUT = 32 * 65536


def _all():
    if cl is None:
        raise RuntimeError("OpenCL requires NumPy and PyOpenCL")
    try:
        return [d for p in cl.get_platforms() for d in p.get_devices() if d.available]
    except cl.Error as e:
        raise RuntimeError(f"OpenCL is unavailable | {e}") from e


def _kind(d):
    for kind in ("GPU", "CPU", "ACCELERATOR"):
        if d.type & getattr(cl.device_type, kind):
            return kind
    return "OTHER"


def devices():
    return [{"index": n, "name": d.name.strip(),
             "type": _kind(d),
             "driver": d.driver_version, "max_buffer_bytes": d.max_mem_alloc_size}
            for n, d in enumerate(_all())]


def _pick(index):
    q.require(index is None or (type(index) is int and index >= 0), "Invalid OpenCL device index")
    pool = _all()
    if index is None:
        for device in pool:
            if device.type & cl.device_type.GPU:
                return device
        raise RuntimeError("No GPU found. Use the devices command and select a CPU with --device.")
    if index >= len(pool):
        raise ValueError("Unknown device index")
    return pool[index]


class OpenCL:
    def __init__(self, job, index=None):
        q.validate_device_job(job)
        d = _pick(index)
        if max(job.size, _OUTPUT) > d.max_mem_alloc_size or job.size + (4 << 20) > d.global_mem_size:
            raise ValueError("Profile exceeds the device memory or single allocation limit")
        self.job = job
        self.name = f"{_kind(d)} / {d.name.strip()} / {d.driver_version}"
        self._lock = threading.Lock()
        flags = cl.mem_flags
        try:
            self.ctx = cl.Context([d])
            self.queue = cl.CommandQueue(self.ctx)
            source = Path(__file__).with_name("quhash.cl").read_text(encoding="utf-8")
            program = cl.Program(self.ctx, source).build(options=["-cl-std=CL1.2"])
            prepare = cl.Kernel(program, "prepare")
            self.evaluate = cl.Kernel(program, "evaluate")
            ro = flags.READ_ONLY | flags.COPY_HOST_PTR
            seed = cl.Buffer(self.ctx, ro, hostbuf=job.seed)
            self.work = cl.Buffer(self.ctx, ro, hostbuf=job.work)
            self.table = cl.Buffer(self.ctx, flags.READ_WRITE, job.size)
            self.output = cl.Buffer(self.ctx, flags.WRITE_ONLY, _OUTPUT)
            rows = 1 << job.log_rows
            # Keep each launch short even for a slow display device.
            chunk = min(rows, 32768)
            for base in range(0, rows, chunk):
                prepare(self.queue, (chunk,), None, seed, self.table, global_offset=(base,))
            self.queue.finish()
        except cl.Error as e:
            raise RuntimeError(f"OpenCL setup failed | {e}") from e

    def batch(self, first, count):
        q.window(first, count)
        out = bytearray(count * 32)
        try:
            # The kernel's arguments and output buffer are shared by all callers.
            with self._lock:
                self.evaluate(self.queue, (count,), None, self.work, self.table,
                              np.uint32(self.job.log_rows), np.uint64(first), self.output)
                cl.enqueue_copy(self.queue, out, self.output, is_blocking=True)
        except cl.Error as e:
            raise RuntimeError(f"OpenCL execution failed | {e}") from e
        return [bytes(out[i:i+32]) for i in range(0, len(out), 32)]
