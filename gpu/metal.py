"""Experimental, synchronous Quhash/1 backend for macOS and pyobjc-framework-Metal."""
from pathlib import Path
import struct
import sys
import threading

import quhash as q

_KERNEL = Path(__file__).resolve().parents[1] / "quhash.cl"
_CHUNK = 16384
_OUTPUT = _CHUNK * 32
# Metal passes a 64-bit nonce as two words. Carry into the high word by hand.
_NONCE = """
    if (item >= params[3]) return;
    const uint low = params[1] + item;
    const uint high = params[2] + uint(low < params[1]);"""


def _adapt(source):
    """Change only the OpenCL interface, address spaces and unsupported scalar types."""
    # Metal has no global offset. Padded lanes exit before touching any buffer.
    changes = (
        ("__constant uint SHA256_K", "constant uint SHA256_K"),
        ("be32(const uchar *src)", "be32(thread const uchar *src)"),
        ("put32(uchar *dst,", "put32(thread uchar *dst,"),
        ("sha256_short(uchar *buf,", "sha256_short(thread uchar *buf,"),
        ("attempt(uchar *buf, __global const uchar *work, __global const uchar *table,",
         "attempt(thread uchar *buf, device const uchar *work, device const uchar *table,"),
        ("""__kernel void prepare(__global const uchar *seed, __global uchar *table) {
    size_t index = get_global_id(0);""",
         """kernel void prepare(device const uchar *seed [[buffer(0)]],
                    device uchar *table [[buffer(1)]],
                    constant uint *params [[buffer(2)]],
                    uint item [[thread_position_in_grid]]) {
    if (item >= params[1]) return;
    const uint index = params[0] + item;"""),
        ('__constant uchar FINAL_PREFIX[] = "Quhash/1/final";',
         "constant uchar FINAL_PREFIX[] = {" + ",".join(map(str, b"Quhash/1/final\0")) + "};"),
        ("""__kernel void evaluate(__global const uchar *work, __global const uchar *table,
                       uint rows_log2, ulong first, __global uchar *out) {
    size_t item = get_global_id(0);
    const ulong nonce = first + (ulong)item;""",
         """kernel void evaluate(device const uchar *work [[buffer(0)]],
                     device const uchar *table [[buffer(1)]],
                     device uchar *out [[buffer(2)]],
                     constant uint *params [[buffer(3)]],
                     uint item [[thread_position_in_grid]]) {""" + _NONCE),
        ("""__kernel void search(__global const uchar *work, __global const uchar *table,
                     uint rows_log2, ulong first, __global const uchar *target,
                     __global uchar *hits) {
    size_t item = get_global_id(0);
    const ulong nonce = first + (ulong)item;""",
         """kernel void search(device const uchar *work [[buffer(0)]],
                   device const uchar *table [[buffer(1)]],
                   device uchar *hits [[buffer(2)]],
                   device const uchar *target [[buffer(3)]],
                   constant uint *params [[buffer(4)]],
                   uint item [[thread_position_in_grid]]) {""" + _NONCE),
        ("const size_t row =", "const uint row ="),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"Unexpected quhash.cl interface near {old.splitlines()[0]}")
        source = source.replace(old, new)
    call = "attempt(buf, work, table, rows_log2, (uint)(nonce >> 32), (uint)nonce);"
    if source.count(call) != 2:
        raise RuntimeError("Unexpected quhash.cl nonce arguments")
    source = source.replace(call, "attempt(buf, work, table, params[0], high, low);")
    if any(token in source for token in ("__kernel", "__constant", "__global", "get_global_id",
                                         "ulong", "size_t")):
        raise RuntimeError("Unsupported OpenCL syntax left in the Metal shader")
    return "#include <metal_stdlib>\nusing namespace metal;\n" + source


def _bindings():
    if sys.platform != "darwin":
        raise RuntimeError("Metal requires macOS and a Metal-capable GPU")
    try:
        import Metal as mtl
        import objc
    except ImportError as exc:
        raise RuntimeError(f"Install pyobjc-framework-Metal on macOS to use Metal | {exc}") from exc
    return mtl, objc


def devices():
    mtl, objc = _bindings()
    with objc.autorelease_pool():
        return [dict(index=i, name=str(d.name()), type="GPU", max_buffer_bytes=d.maxBufferLength())
                for i, d in enumerate(mtl.MTLCopyAllDevices())]


def _needed(value, label, error=None):
    if value is None:
        raise RuntimeError(f"Metal could not create {label}" + (f" | {error}" if error else ""))
    return value


def _device(mtl, index):
    if index is None:
        return _needed(mtl.MTLCreateSystemDefaultDevice(), "the default device")
    q.require(type(index) is int and index >= 0, "Invalid Metal device index")
    pool = mtl.MTLCopyAllDevices()
    q.require(index < len(pool), "Unknown Metal device index")
    return pool[index]


def _check_memory(device, size):
    q.require(max(size, _OUTPUT) <= device.maxBufferLength(),
              "Profile exceeds the Metal buffer limit")
    # Leave room for the small inputs, alignment and command resources.
    available = device.recommendedMaxWorkingSetSize() - device.currentAllocatedSize()
    q.require(size + _OUTPUT + (1 << 20) <= available, "Profile exceeds the Metal memory budget")


def _pipeline(device, library, name):
    function = _needed(library.newFunctionWithName_(name), name)
    state, error = device.newComputePipelineStateWithFunction_error_(function, None)
    return _needed(state, name + " pipeline", error)


class Metal:
    """One reusable table and one serialized, shared readback buffer per job."""

    def __init__(self, job, index=None):
        q.validate_device_job(job)
        self.job = job
        self._lock = threading.Lock()
        self._mtl, self._objc = _bindings()
        try:
            with self._objc.autorelease_pool():
                self._setup(index)
        except (self._objc.error, AttributeError, TypeError) as exc:
            raise RuntimeError(f"Metal setup failed | {exc}") from exc

    def _setup(self, index):
        mtl, job = self._mtl, self.job
        d = self._device = _device(mtl, index)
        self.name = f"Metal / {d.name()}"
        self._queue = _needed(d.newCommandQueue(), "command queue")
        source = _adapt(_KERNEL.read_text(encoding="utf-8"))
        library, error = d.newLibraryWithSource_options_error_(source, None, None)
        _needed(library, "Quhash shader library", error)
        prepare = _pipeline(d, library, "prepare")
        self._evaluate = _pipeline(d, library, "evaluate")
        self._search = _pipeline(d, library, "search")

        _check_memory(d, job.size)
        shared = mtl.MTLResourceStorageModeShared
        seed = _needed(d.newBufferWithBytes_length_options_(job.seed, 32, shared), "seed buffer")
        self._work = _needed(d.newBufferWithBytes_length_options_(job.work, 32, shared), "work buffer")
        self._target = _needed(d.newBufferWithBytes_length_options_(job.target, 32, shared), "target buffer")
        self._table = _needed(d.newBufferWithLength_options_(
            job.size, mtl.MTLResourceStorageModePrivate), "table buffer")
        self._output = _needed(d.newBufferWithLength_options_(_OUTPUT, shared), "output buffer")
        rows = 1 << job.log_rows
        for base in range(0, rows, _CHUNK):
            count = min(rows - base, _CHUNK)
            self._dispatch(prepare, (seed, self._table), struct.pack("<II", base, count), count)

    def _dispatch(self, pipeline, buffers, params, count):
        # Wait before reusing storage. Drain each launch's temporary Objective-C objects.
        with self._objc.autorelease_pool():
            command = _needed(self._queue.commandBuffer(), "command buffer")
            encoder = _needed(command.computeCommandEncoder(), "compute encoder")
            try:
                encoder.setComputePipelineState_(pipeline)
                for slot, buf in enumerate(buffers):
                    encoder.setBuffer_offset_atIndex_(buf, 0, slot)
                encoder.setBytes_length_atIndex_(params, len(params), len(buffers))
                width = min(pipeline.threadExecutionWidth(), pipeline.maxTotalThreadsPerThreadgroup())
                q.require(width > 0, "Invalid Metal threadgroup width")
                size = self._mtl.MTLSize
                encoder.dispatchThreadgroups_threadsPerThreadgroup_(
                    size((count + width - 1) // width, 1, 1), size(width, 1, 1))
            finally:
                encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if command.status() != self._mtl.MTLCommandBufferStatusCompleted:
                raise RuntimeError(f"Metal command failed | {command.error()}")

    def _run(self, pipeline, first, count, width, *extra):
        parts = []
        try:
            with self._lock, self._objc.autorelease_pool():
                for offset in range(0, count, _CHUNK):
                    start, n = first + offset, min(_CHUNK, count - offset)
                    params = struct.pack("<4I", self.job.log_rows, start & 0xFFFFFFFF, start >> 32, n)
                    self._dispatch(pipeline, (self._work, self._table, self._output, *extra), params, n)
                    with self._output.contents().as_buffer(n * width) as view:
                        parts.append(bytes(view))
        except (self._objc.error, AttributeError, TypeError) as exc:
            raise RuntimeError(f"Metal execution failed | {exc}") from exc
        return b"".join(parts)

    def batch(self, first, count):
        q.window(first, count)
        raw = self._run(self._evaluate, first, count, 32)
        return [raw[i:i + 32] for i in range(0, len(raw), 32)]

    def search(self, first, count):
        """Check the whole range. Return the first nonce at or below the target, or None."""
        q.window(first, count)
        return q.first_hit(first, self._run(self._search, first, count, 1, self._target))
