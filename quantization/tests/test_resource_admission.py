"""Resource contention waits before a stage creates its scientific child."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from n4la_ae import paper_execution as execution


class AdmissionWaitTests(unittest.TestCase):
    def test_session_memory_counts_only_live_stage_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pid, sid, status, pss in (
                (42, 42, "S", 50),
                (43, 42, "R", 10),
                (44, 44, "S", 800),
                (45, 42, "Z", 5),
            ):
                proc = root / str(pid)
                proc.mkdir()
                (proc / "stat").write_text(
                    f"{pid} (multi word ) name) {status} 1 {pid} {sid}"
                )
                (proc / "smaps_rollup").write_text(f"Pss: {pss} kB\n")
            self.assertEqual(execution.session_memory_bytes(42, root), 60 * 1024)
            (root / "43" / "smaps_rollup").write_text("")
            self.assertIsNone(execution.session_memory_bytes(42, root))

    def test_default_stage_needs_no_memory_sampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "stage"
            with (
                patch.object(execution, "memory_snapshot", side_effect=AssertionError),
                patch.object(
                    execution, "session_memory_bytes", side_effect=AssertionError
                ),
            ):
                stage = {
                    "name": "cpu",
                    "gpu_count": 0,
                    "argv": [sys.executable, "-c", "print(1)"],
                }
                result = execution.execute_stage(
                    {"work_dir": tmp, "hf_home": tmp}, stage, output
                )
            self.assertEqual(result["status"], "complete")
            self.assertFalse((output / "memory.jsonl").exists())

    def test_transient_contention_waits_then_returns_fresh_admission(self):
        proof = {"checked_at": 123, "budget_bytes": 1}
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    execution,
                    "admit",
                    side_effect=[execution.ResourceBusy("CPU busy"), proof],
                ) as admit,
                patch.object(execution.time, "sleep") as sleep,
            ):
                self.assertEqual(
                    execution.wait_for_admission({}, {"name": "eval"}, directory), proof
                )
            self.assertEqual(admit.call_count, 2)
            sleep.assert_called_once()
            state = json.loads((Path(directory) / "state.json").read_text())
            self.assertEqual(state["status"], "waiting_for_resources")
            self.assertEqual(state["reason"], "CPU busy")

    def test_expired_wait_preserves_reason_and_never_launches(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    execution,
                    "admit",
                    side_effect=execution.ResourceBusy("memory busy"),
                ),
                patch.object(execution.time, "sleep") as sleep,
                patch.object(execution.subprocess, "Popen") as launch,
            ):
                with self.assertRaisesRegex(ValueError, "wait timed out"):
                    execution.wait_for_admission(
                        {"resource_wait_seconds": 0}, {"name": "eval"}, directory
                    )
            sleep.assert_not_called()
            launch.assert_not_called()
            self.assertEqual(
                json.loads((Path(directory) / "state.json").read_text())["status"],
                "resource_wait_timeout",
            )

    def test_configuration_failure_propagates_immediately(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    execution,
                    "admit",
                    side_effect=ValueError("Insufficient working disk"),
                ),
                patch.object(execution.time, "sleep") as sleep,
            ):
                with self.assertRaisesRegex(ValueError, "working disk"):
                    execution.wait_for_admission({}, {"name": "eval"}, directory)
            sleep.assert_not_called()

    def test_oversized_budget_does_not_wait_for_impossible_capacity(self):
        with patch.object(
            execution,
            "memory_snapshot",
            return_value={"limit": 64 << 30, "retained": 0},
        ):
            with self.assertRaisesRegex(ValueError, "budget exceeds cgroup"):
                execution.admit({"host_memory_gib": 80}, {"name": "eval"})

    def test_explicit_memory_reservation_waits_only_for_actual_contention(self):
        with patch.object(
            execution,
            "memory_snapshot",
            return_value={"limit": 100 << 30, "retained": 21 << 30},
        ):
            with self.assertRaises(execution.ResourceBusy):
                execution.admit({"host_memory_gib": 80}, {"name": "eval"})

    def test_high_occupancy_volume_accepts_a_stage_that_fits(self):
        usage = SimpleNamespace(total=100 << 30, free=3 << 30, used=97 << 30)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(shutil, "disk_usage", return_value=usage),
            patch.object(
                execution,
                "memory_snapshot",
                return_value={"limit": 1 << 30, "retained": 950 << 20},
            ),
        ):
            config = {"work_dir": tmp}
            receipt = execution.admit(config, {"name": "evaluate", "disk_gib": 3})
            estimate = execution.admit(
                config, {"name": "generate", "estimated_disk_gib": 4}
            )
            self.assertEqual(estimate["disk"]["estimated_bytes"], 4 << 30)
            self.assertIsNone(receipt["budget_bytes"])
            self.assertEqual(receipt["disk"]["free_bytes"], 3 << 30)
            with self.assertRaisesRegex(ValueError, "Insufficient disk space"):
                execution.admit(config, {"name": "generate", "disk_gib": 4})


if __name__ == "__main__":
    unittest.main()
