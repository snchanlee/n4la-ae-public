"""Portable bootstrap contract checks without running a simulation or installer."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "simulator_bootstrap", ROOT / "tools/one_stop.py"
)
BOOT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BOOT)


class OneStop(unittest.TestCase):
    def test_shell_dry_run_does_not_create_output_or_setup(self):
        with tempfile.TemporaryDirectory(prefix="n4la setup space ") as temporary:
            output = Path(temporary) / "fresh output"
            result = subprocess.run(
                [
                    str(ROOT / "scripts/one_stop.sh"),
                    "full",
                    "--output",
                    str(output),
                    "--dry-run",
                    "--non-interactive",
                ],
                text=True,
                capture_output=True,
                check=True,
            )
            data = json.loads(result.stdout)
            self.assertTrue(data["figures"])
            self.assertEqual(
                [c[3] for c in data["commands"]], ["full", "report", "verify"]
            )
            self.assertFalse(output.exists())
            self.assertFalse(Path(data["setup"]).exists())

    def test_read_only_check_no_subprocess_or_directory_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "missing" / "output"
            args = BOOT.settings(["smoke", "--output", str(output), "--check"])
            with patch.object(
                BOOT.subprocess,
                "run",
                side_effect=AssertionError("check launched subprocess"),
            ):
                report = BOOT.environment_check(args)
            self.assertEqual(report["status"], "PASS")
            self.assertFalse(output.parent.exists())

    def test_interactive_answers_are_used(self):
        with tempfile.TemporaryDirectory() as temporary:
            answers = iter(["full", str(Path(temporary) / "output"), "1", "no"])
            args = BOOT.settings([], interactive=True, read=lambda _: next(answers))
            self.assertEqual(args.mode, "full")
            self.assertEqual(args.workers, 1)
            self.assertFalse(args.figures)

    def test_phase_failure_stops_without_report_or_verify(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = BOOT.settings(
                [
                    "full",
                    "--output",
                    str(Path(temporary) / "output"),
                    "--no-figures",
                    "--non-interactive",
                ]
            )
            calls = []

            def fail(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=7)

            with self.assertRaisesRegex(RuntimeError, "exit 7"):
                BOOT.execute(BOOT.plan(args), run=fail)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][3], "full")
            self.assertFalse(
                (Path(BOOT.plan(args)["setup"]) / "completion.json").exists()
            )

    def test_smoke_resume_executes_then_verifies(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            args = BOOT.settings(
                ["smoke", "--output", str(output), "--resume", "--non-interactive"]
            )
            calls = []

            def succeed(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=0)

            BOOT.execute(BOOT.plan(args), run=succeed)
            self.assertEqual([c[3] for c in calls], ["smoke", "verify"])
            self.assertIn("--resume", calls[0])
            self.assertNotIn("--resume", calls[1])
            self.assertEqual(calls[0][0], sys.executable)

    def test_failed_resume_preserves_previous_attempt_without_stale_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            args = BOOT.settings(
                ["smoke", "--output", str(output), "--non-interactive"]
            )
            data = BOOT.plan(args)
            setup = Path(data["setup"])

            def succeed(command, **kwargs):
                kwargs["stdout"].write("original successful phase\n")
                return SimpleNamespace(returncode=0)

            BOOT.execute(data, run=succeed)
            previous_completion = (setup / "completion.json").read_bytes()
            previous_attempt = next((setup / "attempts").iterdir())
            previous_files = {
                path: path.read_bytes() for path in previous_attempt.iterdir()
            }

            def fail(command, **kwargs):
                self.assertFalse((setup / "completion.json").exists())
                self.assertEqual(
                    json.loads((setup / "state.json").read_text())["status"], "running"
                )
                kwargs["stdout"].write("new failed phase\n")
                return SimpleNamespace(returncode=9)

            with self.assertRaisesRegex(RuntimeError, "exit 9"):
                BOOT.execute(dict(data, resume=True), run=fail)
            self.assertFalse((setup / "completion.json").exists())
            state = json.loads((setup / "state.json").read_text())
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["phase"], "phase-1-smoke")
            self.assertEqual(state["returncode"], 9)
            failed_attempt = setup / "attempts" / state["attempt"]
            self.assertEqual(
                (failed_attempt / "previous_completion.json").read_bytes(),
                previous_completion,
            )
            self.assertEqual(
                {path: path.read_bytes() for path in previous_attempt.iterdir()},
                previous_files,
            )
            self.assertIn("new failed phase", Path(state["log"]).read_text())


if __name__ == "__main__":
    unittest.main()
