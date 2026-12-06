"""Runtime ABI preflight without importing Torch or touching CUDA in tests."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from n4la_ae.runtime_env import apply_override, ensure_runtime, merge_preload


class RuntimeEnvTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.record = self.root / "runtime-env.json"
        self.library = self.root / "lib/libstdc++.so.6"
        self.library.parent.mkdir()
        self.library.write_bytes(b"example matched library")

    def result(self, code=0, stderr="", stdout=""):
        return subprocess.CompletedProcess([], code, stdout, stderr)

    def abi_error(self):
        return self.result(
            1, "libstdc++.so.6: version `CXXABI_1.3.15' not found secret-token"
        )

    def repair(self):
        run = Mock(
            side_effect=[
                self.abi_error(),
                self.result(stdout=str(self.root)),
                self.result(),
            ]
        )
        ensure_runtime(
            self.record,
            python="/test/python",
            environ={"LD_PRELOAD": "/user/lib.so", "HF_TOKEN": "secret-token"},
            run=run,
        )
        return run

    def test_compatible_probe_cpu_only_private_record(self):
        run = Mock(return_value=self.result())
        ensure_runtime(
            self.record,
            python="/test/python",
            environ={"CUDA_VISIBLE_DEVICES": "4"},
            run=run,
        )
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(json.loads(self.record.read_text())["status"], "compatible")
        self.assertEqual(self.record.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("torch", globals())

    def test_abi_fallback_records_verified_library(self):
        run = self.repair()
        data = json.loads(self.record.read_text())
        self.assertEqual(data["library"], str(self.library))
        self.assertEqual(data["python"], "/test/python")
        self.assertNotIn("secret-token", self.record.read_text())
        self.assertEqual(
            run.call_args.kwargs["env"]["LD_PRELOAD"],
            str(self.library) + " /user/lib.so",
        )
        self.assertEqual(run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")

    def test_unrelated_import_error_never_repaired(self):
        run = Mock(return_value=self.result(1, "ModuleNotFoundError: torch"))
        with self.assertRaisesRegex(RuntimeError, "preflight failed"):
            ensure_runtime(self.record, environ={}, run=run)
        self.assertEqual(run.call_count, 1)
        self.assertFalse(self.record.exists())

    def test_fallback_failure_has_no_override(self):
        run = Mock(
            side_effect=[
                self.abi_error(),
                self.result(stdout=str(self.root)),
                self.result(1, "another error"),
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "did not repair"):
            ensure_runtime(self.record, environ={}, run=run)
        self.assertFalse(self.record.exists())

    def test_missing_base_library_fails(self):
        run = Mock(
            side_effect=[
                self.abi_error(),
                self.result(stdout=str(self.root / "missing")),
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "no matching"):
            ensure_runtime(self.record, environ={}, run=run)
        self.assertFalse(self.record.exists())

    def test_changed_library_sha_fails_closed(self):
        self.repair()
        self.library.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            apply_override({}, self.record)

    def test_resume_preserves_and_applies_verified_override(self):
        self.repair()
        original = self.record.read_bytes()
        run = Mock(return_value=self.result())
        ensure_runtime(self.record, environ={}, run=run)
        self.assertEqual(self.record.read_bytes(), original)
        self.assertEqual(run.call_args.kwargs["env"]["LD_PRELOAD"], str(self.library))
        self.assertEqual(
            apply_override({}, self.record)["LD_PRELOAD"], str(self.library)
        )

    def test_preload_deduplicates_and_preserves_other_entries(self):
        self.assertEqual(merge_preload("a:b a", "a"), "a b")


if __name__ == "__main__":
    unittest.main()
