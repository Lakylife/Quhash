"""Optional OpenCL 1.2 backend. No network or background tasks.

PyOpenCL and the driver may cache compiled kernels in the user's cache directory.
"""
from pathlib import Path
import threading

import quhash as q

_import_error = None
try:
    import numpy as np
    import pyopencl as cl
except ImportError as error:
    # Keep the reason. An installed binding can also fail to load its driver library.
    cl = np = None
    _import_error = str(error)

_OUTPUT = 32 * 65536
_GROUP = 64


def _all():
    if cl is None:
        raise RuntimeError(f"OpenCL requires NumPy and PyOpenCL | {_import_error}")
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
            self.find = cl.Kernel(program, "search")
            # A CPU driver may choose groups so large that private buffers leave the
            # cache. GPU drivers keep their own choice.
            limit = cl.kernel_work_group_info.WORK_GROUP_SIZE
            self._small_groups = _kind(d) == "CPU" and all(
                kernel.get_work_group_info(limit, d) >= _GROUP
                for kernel in (prepare, self.evaluate, self.find))
            ro = flags.READ_ONLY | flags.COPY_HOST_PTR
            seed = cl.Buffer(self.ctx, ro, hostbuf=job.seed)
            self.work = cl.Buffer(self.ctx, ro, hostbuf=job.work)
            self.target = cl.Buffer(self.ctx, ro, hostbuf=job.target)
            self.table = cl.Buffer(self.ctx, flags.READ_WRITE, job.size)
            self.output = cl.Buffer(self.ctx, flags.WRITE_ONLY, _OUTPUT)
            rows = 1 << job.log_rows
            # Keep each launch short even for a slow display device.
            chunk = min(rows, 32768)
            for base in range(0, rows, chunk):
                prepare(self.queue, (chunk,), self._group(chunk), seed, self.table,
                        global_offset=(base,))
            self.queue.finish()
        except cl.Error as e:
            raise RuntimeError(f"OpenCL setup failed | {e}") from e

    def _group(self, count):
        return (_GROUP,) if self._small_groups and count % _GROUP == 0 else None

    def _run(self, kernel, first, count, width, *extra):
        out = bytearray(count * width)
        try:
            # Kernel arguments and the output buffer are shared by all callers.
            with self._lock:
                kernel(self.queue, (count,), self._group(count), self.work, self.table,
                       np.uint32(self.job.log_rows), np.uint64(first), *extra, self.output)
                cl.enqueue_copy(self.queue, out, self.output, is_blocking=True)
        except cl.Error as e:
            raise RuntimeError(f"OpenCL execution failed | {e}") from e
        return out

    def batch(self, first, count):
        q.window(first, count)
        out = self._run(self.evaluate, first, count, 32)
        return [bytes(out[i:i+32]) for i in range(0, len(out), 32)]

    def search(self, first, count):
        """Check the whole range. Return the first nonce at or below the target, or None."""
        q.window(first, count)
        return q.first_hit(first, self._run(self.find, first, count, 1, self.target))
