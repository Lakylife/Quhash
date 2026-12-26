"""Verify the build checker's skip policy without requiring hardware."""
import unittest
from unittest.mock import patch

from tools import check


class CoverageTests(unittest.TestCase):
    passed = {f"{module}.Case.test_core" for module in check.CORE}
    devices = set(check.DEVICES.values())

    def test_selected_devices_must_pass(self):
        check.check_coverage(self.passed, self.devices, {}, False)
        for backend, test in check.DEVICES.items():
            with self.subTest(backend=backend):
                selected = {backend: 0}
                others = self.devices - {test}
                check.check_coverage(self.passed | {test}, others, selected, False)
                for skipped in (others, self.devices):
                    with self.assertRaises(RuntimeError):
                        check.check_coverage(self.passed, skipped, selected, False)

    def test_core_checks_are_mandatory(self):
        with self.assertRaises(RuntimeError):
            check.check_coverage(self.passed, {"tests.test_quhash.Reference.test_node_verifier"}, {}, False)
        with self.assertRaises(RuntimeError):
            check.check_coverage(self.passed - {"tests.test_scan.Case.test_core"}, [], {}, False)

    def test_posix_exception_is_windows_only(self):
        skipped = {"tests.test_cuda.Adapter.test_shared_body_on_host",
                   "tests.test_metal.MetalTests.test_shader_math_on_host"}
        with patch.object(check.os, "name", "nt"):
            check.check_coverage(self.passed, skipped, {}, False)
            with self.assertRaises(RuntimeError):
                check.check_coverage(self.passed | self.devices, skipped, {}, True)
        with patch.object(check.os, "name", "posix"), self.assertRaises(RuntimeError):
            check.check_coverage(self.passed, skipped, {}, False)

    def test_require_all_includes_all_hardware(self):
        check.check_coverage(self.passed | self.devices, [], {}, True)
        for skipped in ([], self.devices):
            with self.assertRaises(RuntimeError):
                check.check_coverage(self.passed, skipped, {}, True)
