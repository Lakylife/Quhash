"""Build and check a local Quhash checkout with Python 3.10+.

Requires CMake/CTest 3.20+, a C++17 compiler and OpenSSL 3 development files.
Uses the current interpreter and the project's build/ directory. The native
three-way check also needs Node.js. Optional backends use installed runtimes
and the selected device indices. An index alone cannot identify physical GPUs.
Nothing is installed or fetched.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
DEVICES = {
    "opencl": "tests.test_quhash.Reference.test_opencl",
    "cuda": "tests.test_cuda.Adapter.test_cuda_device",
    "metal": "tests.test_metal.MetalTests.test_real_metal",
}
CORE = {"tests.test_backends", "tests.test_check", "tests.test_cuda", "tests.test_energy",
        "tests.test_metal", "tests.test_native", "tests.test_opencl", "tests.test_quhash",
        "tests.test_scan"}
NATIVE = {"native.digest", "native.proof", "native.reject", "native.full",
          "native.interoperability", "native.epoch_reuse", "native.scan"}


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    if result.returncode:
        detail = (result.stdout + result.stderr).strip()[-6000:]
        raise RuntimeError(f"{command[0]} exited with code {result.returncode}\n{detail}")
    return result.stdout


def build(report):
    run("cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON", f"-DPython3_EXECUTABLE={sys.executable}")
    run("cmake", "--build", "build", "--config", "Release", "--parallel")
    # Use CTest's actual target path for both single- and multi-config builds.
    command = ("ctest", "--test-dir", "build", "-C", "Release")
    inventory = json.loads(run(*command, "--show-only=json-v1"))["tests"]
    tests = {test["name"]: test for test in inventory}
    missing = NATIVE - tests.keys()
    if missing:
        raise RuntimeError("Missing CTest checks: " + ", ".join(sorted(missing)))
    binary = Path(tests["native.digest"]["command"][0]).resolve(strict=True)
    os.environ["QUHASH_NATIVE"] = str(binary)
    report["binary"] = str(binary.relative_to(ROOT))
    output = run(*command, "--output-on-failure")
    # CTest can return success when a test was skipped or disabled.
    passed = set(re.findall(r"Test\s+#\d+:\s+(\S+).*?\sPassed\s", output))
    absent = sorted(tests.keys() - passed)
    report["ctest"] = dict(total=len(tests), passed=len(passed), skipped=absent)
    if absent:
        raise RuntimeError("CTest did not confirm every check\n" + output[-3000:])
    demo = json.loads(run(sys.executable, "-B", "-m", "native.runner", "demo"))
    if demo["verified"] is not True or demo["proof"]["nonce"] != "182":
        raise RuntimeError("Native verifier demo failed")
    report["demo"] = dict(verified=True, nonce=demo["proof"]["nonce"])


class Results(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.append(test.id())


def check_coverage(passed, skipped, selected, require_all):
    if require_all and skipped:
        raise RuntimeError("--require-all forbids skipped tests")
    optional = {test for backend, test in DEVICES.items() if backend not in selected and not require_all}
    if os.name == "nt" and not require_all:
        optional.update({"tests.test_cuda.Adapter.test_shared_body_on_host",
                         "tests.test_metal.MetalTests.test_shader_math_on_host"})
    unexpected = set(skipped) - optional
    if unexpected:
        raise RuntimeError("Required tests skipped: " + ", ".join(sorted(unexpected)))
    missing = CORE - {name.rsplit(".", 2)[0] for name in passed}
    missing.update(set(DEVICES.values()) - optional - set(passed))
    if missing:
        raise RuntimeError("Missing required checks: " + ", ".join(sorted(missing)))


def check_tests(report, require_all):
    log = io.StringIO()
    with redirect_stdout(log), redirect_stderr(log):
        suite = unittest.defaultTestLoader.discover("tests", top_level_dir=".")
        result = unittest.TextTestRunner(stream=log, resultclass=Results).run(suite)
    skips = [dict(test=test.id(), reason=reason) for test, reason in result.skipped]
    native = sum(name.startswith("tests.test_native.") for name in result.passed)
    report["unittest"] = dict(total=result.testsRun, passed=len(result.passed),
                              native_passed=native, skipped=skips, failures=len(result.failures),
                              errors=len(result.errors))
    if not result.wasSuccessful():
        raise RuntimeError(log.getvalue()[-6000:])
    check_coverage(result.passed, [row["test"] for row in skips], report["device_indices"], require_all)


def show(report):
    print(f"Quhash | {report['os']} | Python {report['python']}")
    if report["device_indices"]:
        print("Requested device indices", report["device_indices"])
    if "binary" in report:
        print("Native executable", report["binary"])
    if "demo" in report:
        print("Verified native demo nonce", report["demo"]["nonce"])
    for name in ("ctest", "unittest"):
        if name in report:
            stats = report[name]
            print(f"{name} | {stats['passed']}/{stats['total']} passed | "
                  f"{len(stats['skipped'])} skipped")
    for row in report.get("unittest", {}).get("skipped", []):
        print(f"  SKIP {row['test']} | {row['reason']}")
    print("PASS" if report["ok"] else "FAIL | " + report["error"])


def main():
    parser = argparse.ArgumentParser(description="Build Quhash and run all local checks.")
    for backend in DEVICES:
        choices = "INDEX or default" if backend == "metal" else "INDEX"
        parser.add_argument(f"--{backend}-device", metavar=choices,
                            help=f"Select the {backend} device for tests")
    parser.add_argument("--json", action="store_true", help="Print one JSON report")
    parser.add_argument("--require-all", action="store_true", help="Fail on any skipped test")
    args = parser.parse_args()
    report = dict(ok=False, os=f"{platform.system()} {platform.release()} {platform.machine()}",
                  python=platform.python_version(), device_indices={})
    try:
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
        for backend in DEVICES:
            key = f"QUHASH_{backend.upper()}_DEVICE"
            index = getattr(args, backend + "_device")
            if index is None:
                index = os.getenv(key)
            if backend == "opencl" and index is None:
                index = os.getenv("QUHASH_TEST_DEVICE")
            if index is not None:
                if backend != "metal" or index != "default":
                    if not re.fullmatch(r"[0-9]+", index):
                        raise ValueError(f"{backend} requires a nonnegative device index")
                    index = int(index)
                os.environ[key] = str(index)
                if backend == "opencl":
                    os.environ["QUHASH_TEST_DEVICE"] = os.environ[key]
                report["device_indices"][backend] = index
        build(report)
        check_tests(report, args.require_all)
        report["ok"] = True
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
        report["error"] = str(error)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        show(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
