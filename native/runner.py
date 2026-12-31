"""Run a local Quhash native build with validated Quhash/1 inputs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import quhash as q


def find_binary(override=None):
    """Use only the requested executable or a build in this project."""
    requested = override or os.environ.get("QUHASH_NATIVE")
    build = Path(__file__).resolve().parents[1] / "build"
    names = ("quhash-native.exe", "quhash-native") if os.name == "nt" else ("quhash-native",)
    paths = [Path(requested)] if requested else [
        folder / name for folder in (build, build / "Release") for name in names]
    for path in paths:
        if path.is_file():
            return path.resolve()
    raise ValueError("Native executable not found. Build quhash-native or specify --binary PATH.")


def invoke(binary, action, context, *extra):
    q.Job.parse(context)
    command = [binary, action, context["profile"], str(context["network"]), context["height"],
               context["anchor"], context["header"], context["target"], *map(str, extra)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RuntimeError(f"Native {action} failed: {error}") from error
    if action == "verify" and result.returncode in (0, 1):
        return result.returncode == 0
    if result.returncode:
        message = result.stderr.strip() or f"Native {action} failed (exit {result.returncode})"
        if result.returncode == 2:
            raise ValueError(message)
        raise RuntimeError(message)
    return result.stdout


def verify(binary, context, proof):
    q.require(type(proof) is dict and set(proof) == {"nonce", "digest"}, "Invalid proof fields")
    nonce = q.decimal64(proof["nonce"])
    q.hex32(proof["digest"])
    valid = invoke(binary, "verify", context, nonce, proof["digest"])
    if valid != q.verify(context, proof):
        raise RuntimeError("Native and Python verifiers disagree")
    return valid


def demo(binary):
    context = q.example()
    lines = invoke(binary, "batch", context, 0, 256, "full").splitlines()
    q.require(len(lines) == 256, "Expected 256 native digests")
    digests = [q.hex32(line) for line in lines]
    target = q.hex32(context["target"])
    nonce = next((i for i, digest in enumerate(digests) if digest <= target), None)
    q.require(nonce == 182, "Expected the first valid demo nonce to be 182")
    proof = {"nonce": str(nonce), "digest": lines[nonce]}
    q.require(verify(binary, context, proof), "Demo proof failed verification")
    return {"context": context, "proof": proof, "verified": True}


def _run(argv):
    parser = argparse.ArgumentParser(description="Quhash | local native runner")
    parser.add_argument("--binary", help="Path to the executable (overrides QUHASH_NATIVE)")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("demo", help="Check the first demo proof in native code and Python")
    digest = actions.add_parser("digest", help="Compute a single digest")
    digest.add_argument("context", metavar="CONTEXT_JSON")
    digest.add_argument("nonce", metavar="NONCE")
    check = actions.add_parser("verify", help="Check a proof against a trusted context")
    check.add_argument("context", metavar="CONTEXT_JSON")
    check.add_argument("proof", metavar="PROOF_JSON")
    bench = actions.add_parser("bench", help="Print native benchmark results as JSON")
    bench.add_argument("--profile", choices=q.PROFILES, default="demo")
    bench.add_argument("--mode", choices=("full", "light"), default="full")
    bench.add_argument("--count", type=int, default=256)
    bench.add_argument("--runs", type=int, default=5)
    args = parser.parse_args(argv)
    binary = find_binary(args.binary)
    if args.action == "demo":
        q.show(demo(binary))
    elif args.action == "digest":
        context, nonce = q.load(args.context), q.decimal64(args.nonce)
        value = invoke(binary, "digest", context, nonce).removesuffix("\n")
        print(q.hex32(value).hex())
    elif args.action == "verify":
        valid = verify(binary, q.load(args.context), q.load(args.proof))
        print("Valid proof." if valid else "Invalid proof.")
        return 0 if valid else 1
    else:
        q.window(0, args.count)
        q.require(1 <= args.runs <= 30, "Choose between 1 and 30 runs")
        result = json.loads(invoke(binary, "bench", q.example(args.profile),
                                   args.mode, args.count, args.runs))
        q.require(type(result) is dict and result.get("protocol") == "Quhash/1"
                  and result.get("profile") == args.profile and result.get("batch_size") == args.count
                  and type(result.get("samples_s")) is list and len(result["samples_s"]) == args.runs,
                  "Unexpected native benchmark output")
        q.show(result)
    return 0


def main(argv=None):
    try:
        return _run(argv)
    except (OSError, ValueError, RecursionError) as error:
        print(f"Quhash | {error}", file=sys.stderr)
        return 2
    except (RuntimeError, MemoryError) as error:
        print(f"Quhash | {error or 'Out of memory'}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
