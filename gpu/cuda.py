"""Optional NVIDIA backend for Quhash/1. CuPy is imported only on request."""
from pathlib import Path
import re

from quhash import first_hit, validate_device_job, window


_THREADS = 128
_CHUNK = 32768


def source():
    """Adapt only language syntax, work indices and bounds in the shared kernels."""
    code = (Path(__file__).resolve().parents[1] / "quhash.cl").read_text(encoding="utf-8")
    index = "blockIdx.x * blockDim.x + threadIdx.x"
    changes = (
        ("__global uchar *table) {\n    size_t index = get_global_id(0);",
         "__global uchar *table, uint base, uint count) {\n"
         f"    const uint local_row = {index};\n"
         "    if (local_row >= count) return;\n"
         "    const size_t index = base + local_row;"),
        ("__global uchar *out) {\n    size_t item = get_global_id(0);",
         "__global uchar *out, uint count) {\n"
         f"    const size_t item = {index};\n"
         "    if (item >= count) return;"),
        ("__global uchar *hits) {\n    size_t item = get_global_id(0);",
         "__global uchar *hits, uint count) {\n"
         f"    const size_t item = {index};\n"
         "    if (item >= count) return;"),
    )
    for before, after in changes:
        if code.count(before) != 1:
            raise RuntimeError("Unexpected Quhash kernel signature or work index")
        code = code.replace(before, after)
    # CUDA's unsigned long is platform-dependent. OpenCL's ulong is always 64 bits.
    tokens = {
        "__constant": "__constant__", "__global": "", "__kernel": 'extern "C" __global__',
        "static inline": "static __device__ inline", "uint": "unsigned int",
        "ulong": "unsigned long long", "uchar": "unsigned char",
    }
    pattern = r"\b(" + "|".join(tokens) + r")\b"
    code = re.sub(pattern, lambda m: tokens[m[0]], code)
    if code.count('extern "C" __global__') != 3 or "get_global_id" in code:
        raise RuntimeError("Unexpected Quhash kernel layout")
    return code


def _cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise RuntimeError(f"CUDA requires CuPy built for your CUDA runtime and NVRTC | {exc}") from exc
    if cp.cuda.runtime.is_hip:
        raise RuntimeError("This backend requires NVIDIA CUDA, not a HIP build of CuPy")
    return cp


def _name(cp, index):
    name = cp.cuda.runtime.getDeviceProperties(index)["name"]
    return name.decode(errors="replace") if isinstance(name, bytes) else str(name)


def devices():
    cp = _cupy()
    return [{"index": i, "name": _name(cp, i), "type": "GPU",
             "total_bytes": int(cp.cuda.runtime.getDeviceProperties(i)["totalGlobalMem"])}
            for i in range(cp.cuda.runtime.getDeviceCount())]


def _grid(count):
    return ((count + _THREADS - 1) // _THREADS,)


class CUDA:
    """One full table on one explicit CUDA device. No CPU fallback."""

    def __init__(self, job, index=None):
        index = 0 if index is None else index
        if type(index) is not int or index < 0:
            raise ValueError("Invalid CUDA device index")
        validate_device_job(job)
        cp = self._cp = _cupy()
        if index >= cp.cuda.runtime.getDeviceCount():
            raise ValueError(f"CUDA device {index} is unavailable")
        self.job = job
        self.device = cp.cuda.Device(index)
        with self.device:
            self.name = f"CUDA / {_name(cp, index)} / device {index}"
            module = cp.RawModule(code=source(), backend="nvrtc", options=("--std=c++17",))
            prepare = module.get_function("prepare")
            self._evaluate = module.get_function("evaluate")
            self._search = module.get_function("search")
            # Leave space for seed, work, target and the largest supported output batch.
            if self.device.mem_info[0] < job.size + 96 + 65536 * 32:
                raise ValueError("Insufficient free CUDA memory for this profile")
            import numpy as np
            seed = cp.asarray(np.frombuffer(job.seed, dtype=np.uint8))
            self._work = cp.asarray(np.frombuffer(job.work, dtype=np.uint8))
            self._target = cp.asarray(np.frombuffer(job.target, dtype=np.uint8))
            self._table = cp.empty(job.size, dtype=cp.uint8)
            rows = 1 << job.log_rows
            for base in range(0, rows, _CHUNK):
                count = min(rows - base, _CHUNK)
                prepare(_grid(count), (_THREADS,),
                        (seed, self._table, cp.uint32(base), cp.uint32(count)))
            cp.cuda.get_current_stream().synchronize()

    def _run(self, kernel, first, count, width, *extra):
        cp = self._cp
        with self.device:
            output = cp.empty(width * count, dtype=cp.uint8)
            kernel(_grid(count), (_THREADS,), (
                self._work, self._table, cp.uint32(self.job.log_rows),
                cp.uint64(first), *extra, output, cp.uint32(count)))
            return cp.asnumpy(output, blocking=True).tobytes()

    def batch(self, first, count):
        window(first, count)
        raw = self._run(self._evaluate, first, count, 32)
        return [raw[i:i+32] for i in range(0, len(raw), 32)]

    def search(self, first, count):
        """Check the whole range. Return the first nonce at or below the target, or None."""
        window(first, count)
        return first_hit(first, self._run(self._search, first, count, 1, self._target))
