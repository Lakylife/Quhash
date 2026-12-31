"""Quhash v1 — offline reference implementation. Experimental, no live chain."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import struct
import sys
import time

# (profile ID, log2 rows). Only trusted local configuration may select a profile.
PROFILES = {"demo": (0, 12), "lab": (1, 18), "field": (2, 25)}
EPOCH = 4096
MAX = (1 << 64) - 1
BATCH = 65536
LIMIT = 4096


def h(data):
    return sha256(data).digest()


def require(ok, message="Invalid input"):
    if not ok:
        raise ValueError(message)


def hex32(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value))
    return bytes.fromhex(value)


def decimal64(value):
    require(type(value) is str and re.fullmatch("0|[1-9][0-9]{0,19}", value))
    n = int(value)
    require(n <= MAX)
    return n


def load(path):
    def flat(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj

    path = Path(path)
    require(path.is_file(), "Expected a regular file")
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    require(len(data) <= LIMIT, "JSON exceeds 4,096 bytes")
    return json.loads(data.decode("utf-8-sig"), object_pairs_hook=flat)


@dataclass(frozen=True)
class Job:
    seed: bytes
    work: bytes
    target: bytes
    log_rows: int

    @property
    def size(self):
        return 32 << self.log_rows

    @classmethod
    def parse(cls, ctx):
        require(type(ctx) is dict and set(ctx) ==
                {"profile", "network", "height", "anchor", "header", "target"})
        profile, network = ctx["profile"], ctx["network"]
        require(type(profile) is str and profile in PROFILES)
        require(type(network) is int and 0 < network < 2**32)
        pid, log_rows = PROFILES[profile]
        height = decimal64(ctx["height"])
        anchor, header, target = (hex32(ctx[k]) for k in ("anchor", "header", "target"))
        require(any(target), "The target must be positive")
        seed = h(b"Quhash/1/epoch" + struct.pack(">BIQ", pid, network, height // EPOCH) + anchor)
        work = h(b"Quhash/1/work" + seed + struct.pack(">Q", height) + header + target)
        return cls(seed, work, target, log_rows)

    def row(self, index):
        value = h(self.seed + struct.pack(">I", index))
        for _ in range(31):
            value = h(value)
        return value

    def digest(self, nonce, lookup=None, trace=None):
        require(type(nonce) is int and 0 <= nonce <= MAX, "Nonce out of range")
        read = self.row if lookup is None else lookup
        state = h(self.work + struct.pack(">Q", nonce))
        width = 1 << (self.log_rows - 3)
        for _ in range(4):
            start, stride = state[0] & 7, (state[1] & 7) | 1
            for lane in range(8):
                bank = (start + lane * stride) & 7
                index = bank * width + (int.from_bytes(state[4:8], "big") & (width - 1))
                if trace is not None:
                    trace.append(index)
                state = h(state + read(index))
        return h(b"Quhash/1/final" + self.work + state)


def validate_device_job(job):
    """Validate buffer sizes and profile constraints before contacting a device."""
    # Check the data itself. The CLI loads Job as __main__.Job.
    log_rows = getattr(job, "log_rows", None)
    require(type(log_rows) is int and log_rows in {n for _, n in PROFILES.values()},
            "Invalid device job profile")
    size = getattr(job, "size", None)
    require(type(size) is int and size == 32 << log_rows, "Invalid device table size")
    for field in ("seed", "work", "target"):
        value = getattr(job, field, None)
        require(type(value) is bytes and len(value) == 32, f"Invalid device job {field}")
    require(any(job.target), "The target must be positive")


def verify(context, proof):
    """The verifier supplies context independently. Never accept it from the proof."""
    try:
        job = Job.parse(context)
        require(type(proof) is dict and set(proof) == {"nonce", "digest"})
        nonce = decimal64(proof["nonce"])
        claimed = hex32(proof["digest"])
        return claimed <= job.target and job.digest(nonce) == claimed
    except (TypeError, ValueError):
        return False


def window(first, count, limit=BATCH):
    require(type(first) is int and type(count) is int and
            0 <= first <= MAX and 1 <= count <= limit and first + count <= MAX + 1,
            "Invalid nonce range")


def first_hit(first, flags):
    """Locate the first flag set by the device search kernel."""
    offset = flags.find(1)
    return None if offset < 0 else first + offset


def _check_search_result(nonce, first, count):
    # A proof can be valid for the job but belong to a different launch.
    require(nonce is None or (type(nonce) is int and first <= nonce < first + count),
            "Device returned an invalid nonce for the current batch")


class CPU:
    def __init__(self, job, full=False):
        self.job = job
        self.name = "Python hashlib / " + ("full table" if full else "light mode")
        self.table = None
        if full:
            self.table = bytearray(job.size)
            for i in range(1 << job.log_rows):
                self.table[i*32:(i+1)*32] = job.row(i)

    def read(self, index):
        return self.table[index*32:(index+1)*32]

    def batch(self, first, count):
        window(first, count)
        read = self.read if self.table is not None else None
        return [self.job.digest(n, read) for n in range(first, first + count)]


def solve(context, engine, first, count, batch=None):
    """Search only with an engine prepared for the supplied context."""
    window(first, count, MAX + 1)
    # Devices compare digests with the target themselves and need large launches.
    # Small CPU batches stop soon after a hit.
    search = getattr(engine, "search", None)
    if batch is None:
        batch = BATCH if search else 128
    require(type(batch) is int and 1 <= batch <= BATCH)
    job = Job.parse(context)
    require(job == engine.job, "Engine job does not match the supplied context")
    stop = first + count
    for start in range(first, stop, batch):
        size = min(batch, stop - start)
        if search:
            nonce = search(start, size)
            _check_search_result(nonce, start, size)
            digest = None if nonce is None else job.digest(nonce)
        else:
            values = engine.batch(start, size)
            require(len(values) == size, "Device returned an incomplete batch")
            nonce, digest = next(((n, value) for n, value in enumerate(values, start)
                                  if value <= job.target), (None, None))
        if nonce is not None:
            proof = {"nonce": str(nonce), "digest": digest.hex()}
            require(verify(context, proof), "Result disagrees with the light verifier")
            return proof
    return None


def example(profile="demo"):
    return {"profile": profile, "network": 1, "height": "4096",
            "anchor": h(b"Quhash local epoch example").hex(),
            "header": h(b"Quhash local block example").hex(),
            "target": "00" + "ff" * 31}


def engine_for(job, args):
    if args.backend == "opencl":
        from opencl_backend import OpenCL
        return OpenCL(job, args.device)
    if args.backend == "cuda":
        from gpu.cuda import CUDA
        return CUDA(job, args.device)
    if args.backend == "metal":
        from gpu.metal import Metal
        return Metal(job, args.device)
    require(args.backend in ("light", "full"), "Unknown backend")
    require(getattr(args, "device", None) is None, "--device requires the opencl, cuda or metal backend")
    return CPU(job, args.backend == "full")


def show(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Quhash v1 | local proof-of-work lab")
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("example", help="Print an example context")
    init.add_argument("--profile", choices=PROFILES, default="demo")
    devices_cmd = sub.add_parser("devices", help="List devices for a specific backend")
    devices_cmd.add_argument("--backend", choices=("opencl", "cuda", "metal"), default="opencl")
    check = sub.add_parser("verify", help="Verify a proof without a full table")
    check.add_argument("context")
    check.add_argument("proof")
    for action, description in (
        ("demo", "Find and check a proof for an example block"),
        ("solve", "Search a bounded nonce range for a given context"),
        ("bench", "Measure setup time and attempts per second"),
    ):
        p = sub.add_parser(action, help=description)
        if action == "solve":
            p.add_argument("context")
            p.add_argument("--first", type=int, default=0)
        else:
            p.add_argument("--profile", choices=PROFILES, default="demo")
        p.add_argument("--backend", choices=("light", "full", "opencl", "cuda", "metal"),
                       default="light" if action == "solve" else "full")
        p.add_argument("--device", type=int, default=None)
        p.add_argument("--count", type=int, default=1024 if action == "bench" else 4096)
        if action == "bench":
            p.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.action == "example":
        show(example(args.profile))
        return 0
    if args.action == "devices":
        if args.backend == "cuda":
            from gpu.cuda import devices
        elif args.backend == "metal":
            from gpu.metal import devices
        else:
            from opencl_backend import devices
        show(devices())
        return 0
    if args.action == "verify":
        ok = verify(load(args.context), load(args.proof))
        print("Valid proof." if ok else "Invalid proof.")
        return 0 if ok else 1
    ctx = load(args.context) if args.action == "solve" else example(args.profile)
    job = Job.parse(ctx)
    first = getattr(args, "first", 0)
    window(first, args.count, BATCH if args.action == "bench" else MAX + 1)
    if args.action == "bench":
        require(1 <= args.runs <= 30, "Choose between 1 and 30 runs")
    t0 = time.perf_counter()
    engine = engine_for(job, args)
    setup = time.perf_counter() - t0
    if args.action == "bench":
        # Warm-up, then time only unique batches. Spot-check outside the timed section.
        # Time a device's own search. Splitting its digests into Python objects would
        # take longer than computing them on a fast device.
        search = getattr(engine, "search", None)
        warm_start = MAX + 1 - args.count
        warm = engine.batch(warm_start, args.count)
        require(len(warm) == args.count and warm[-1] == job.digest(MAX), "Warm-up failed")
        if search:
            _check_search_result(search(warm_start, args.count), warm_start, args.count)
        timings = []
        starts_us = []
        for i in range(args.runs):
            offset = i * args.count
            # Wall time aligns external meter readings. Measure duration monotonically.
            starts_us.append(time.time_ns() // 1000)
            t0 = time.perf_counter()
            found = (search or engine.batch)(offset, args.count)
            timings.append(time.perf_counter() - t0)
            if search:
                _check_search_result(found, offset, args.count)
            values = engine.batch(offset, args.count) if search else found
            require(len(values) == args.count, "Device returned an incomplete batch")
            if search:
                hits = (offset + k for k, value in enumerate(values) if value <= job.target)
                require(found == next(hits, None), "Search differs from the digests of the same range")
            for k in {0, args.count // 2, args.count - 1}:
                require(values[k] == job.digest(offset + k), "Result differs from the reference implementation")
        show({"protocol": "Quhash/1", "profile": ctx["profile"], "device": engine.name,
              "table_bytes": 0 if args.backend == "light" else job.size,
              "setup_s": round(setup, 6), "batch_size": args.count,
              "timed": "search" if search else "digests",
              "sample_start_unix_us": starts_us,
              "samples_s": [round(t, 7) for t in timings],
              "median_attempts_s": round(args.count / median(timings), 2)})
        return 0
    proof = solve(ctx, engine, first, args.count)
    if proof is None:
        print("No valid proof found in this range.", file=sys.stderr)
        return 1
    if args.action == "solve":
        show(proof)
    else:
        show({"context": ctx, "proof": proof, "verified": verify(ctx, proof)})
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, ImportError, RuntimeError, RecursionError, MemoryError) as error:
        print(f"Quhash | {error or 'Out of memory'}", file=sys.stderr)
        sys.exit(1)
