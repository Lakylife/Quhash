"""Compile the three Quhash kernels to PTX with a local NVRTC library. No GPU launches."""
import argparse
import ctypes as c
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gpu.cuda import source


def api(path):
    if not path.is_absolute() or not path.is_file():
        raise ValueError("Provide the absolute path of a trusted NVRTC shared library")
    lib = c.CDLL(str(path))
    program = c.c_void_p
    ptr = c.POINTER
    signatures = {
        "nvrtcVersion": [ptr(c.c_int), ptr(c.c_int)],
        "nvrtcCreateProgram": [ptr(program), c.c_char_p, c.c_char_p, c.c_int,
                               ptr(c.c_char_p), ptr(c.c_char_p)],
        "nvrtcCompileProgram": [program, c.c_int, ptr(c.c_char_p)],
        "nvrtcGetProgramLogSize": [program, ptr(c.c_size_t)],
        "nvrtcGetProgramLog": [program, ptr(c.c_char)],
        "nvrtcGetPTXSize": [program, ptr(c.c_size_t)],
        "nvrtcGetPTX": [program, ptr(c.c_char)],
        "nvrtcDestroyProgram": [ptr(program)],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = c.c_int
    return lib


def checked(fn, *args):
    status = fn(*args)
    if status:
        raise RuntimeError(f"{fn.__name__} returned NVRTC error {status}")


def read_output(program, get_size, fetch):
    size = c.c_size_t()
    checked(get_size, program, c.byref(size))
    if not 0 < size.value <= 16 * 1024 * 1024:
        raise RuntimeError("Unexpected compiler output size")
    buffer = c.create_string_buffer(size.value)
    checked(fetch, program, buffer)
    return buffer.value


def compile_target(lib, kernel, target):
    if not re.fullmatch(r"compute_[0-9]{2,3}", target):
        raise ValueError("Use a virtual architecture such as compute_86")
    program = c.c_void_p()
    checked(lib.nvrtcCreateProgram, c.byref(program), kernel, b"quhash.cu", 0, None, None)
    try:
        options = (c.c_char_p * 2)(b"--std=c++17", f"--gpu-architecture={target}".encode())
        status = lib.nvrtcCompileProgram(program, len(options), options)
        if status:
            log = read_output(program, lib.nvrtcGetProgramLogSize, lib.nvrtcGetProgramLog)
            raise RuntimeError(f"{target} failed with status {status}\n{log.decode(errors='replace')}")
        ptx = read_output(program, lib.nvrtcGetPTXSize, lib.nvrtcGetPTX)
        entries = re.findall(rb"\.entry\s+(\w+)\s*\(", ptx)
        if set(entries) != {b"prepare", b"evaluate", b"search"}:
            raise RuntimeError(f"Unexpected kernel entry points for {target}")
        return dict(target=target, ptx_bytes=len(ptx), entries=sorted(e.decode() for e in entries))
    finally:
        checked(lib.nvrtcDestroyProgram, c.byref(program))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Absolute path of the NVRTC library")
    parser.add_argument("targets", nargs="+", help="One or more compute_NN targets")
    args = parser.parse_args()
    lib = api(args.library)
    major, minor = c.c_int(), c.c_int()
    checked(lib.nvrtcVersion, c.byref(major), c.byref(minor))
    kernel = source().encode("utf-8")
    print(json.dumps(dict(nvrtc=f"{major.value}.{minor.value}", gpu_executed=False,
                          results=[compile_target(lib, kernel, target) for target in args.targets]),
                     indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, AttributeError) as exc:
        sys.exit(f"Quhash CUDA | {exc}")
