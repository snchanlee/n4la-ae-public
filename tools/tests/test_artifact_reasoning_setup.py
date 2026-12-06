"""Cold reasoning setup must prepare every runtime without requiring a GPU."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import artifact_environment
import run_paper_reasoning


class ReasoningSetupTests(unittest.TestCase):
    def test_smoke_retries_engine_startup_once_and_preserves_both_attempts(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            args = SimpleNamespace(smoke=True, gpus="0,1", lease_dir=parent)

            def execute(command, env):
                output = command[command.index("--output") + 1]
                output.mkdir()
                self.assertEqual(
                    command[-4:],
                    ["--smoke-questions", "2", "--smoke-max-tokens", "1024"],
                )
                if output.name == "attempt-001":
                    (output / "execution.log").write_text(
                        "Engine core initialization failed"
                    )
                    raise subprocess.CalledProcessError(1, command)
                self.assertEqual(env["VLLM_ALLREDUCE_USE_SYMM_MEM"], "0")

            with patch.object(run_paper_reasoning, "run", side_effect=execute):
                output = run_paper_reasoning.matched_variant(
                    Path(sys.executable),
                    {},
                    {},
                    args,
                    parent,
                    parent / "model",
                    "spr-1:4",
                )
            self.assertEqual(output.name, "attempt-002")
            self.assertTrue((parent / "attempt-001/execution.log").exists())

    def test_cold_runtime_installs_exact_replay_requirements(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            python = work / "envs/paper-gsm8k/bin/python"
            args = SimpleNamespace(gsm_python=None, python=Path("/bootstrap/python"))
            with (
                patch.object(run_paper_reasoning, "run") as run,
                patch.object(run_paper_reasoning.subprocess, "run") as install,
                patch.object(
                    run_paper_reasoning,
                    "check_gsm_runtime",
                    return_value=(python, {}, {}),
                ),
            ):
                run_paper_reasoning.prepare_gsm_runtime(args, work)
            self.assertEqual(run.call_args.args[0][:3], [args.python, "-m", "venv"])
            packages = install.call_args_list[0].args[0]
            versions = run_paper_reasoning.runpy.run_path(
                str(run_paper_reasoning.GSM / "run.py")
            )["VERSIONS"]
            self.assertEqual(
                set(packages[4:]), {f"{k}=={v}" for k, v in versions.items()}
            )
            self.assertEqual(
                install.call_args_list[0].kwargs["env"]["CUDA_VISIBLE_DEVICES"], ""
            )
            record = json.loads((work / "preparation/runtime-gsm8k.json").read_text())
            self.assertFalse(record["reused"])

    def test_explicit_runtime_reuse_skips_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            python = Path("/qualified/bin/python")
            args = SimpleNamespace(gsm_python=python, python=Path("/bootstrap/python"))
            with (
                patch.object(
                    run_paper_reasoning,
                    "check_gsm_runtime",
                    return_value=(python, {}, {}),
                ) as check,
                patch.object(run_paper_reasoning.subprocess, "run") as install,
            ):
                run_paper_reasoning.prepare_gsm_runtime(args, work)
            check.assert_called_once_with(python)
            install.assert_not_called()

    def test_qualified_bootstrap_runtime_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            python = Path(sys.executable)
            args = SimpleNamespace(gsm_python=None, python=python)
            with (
                patch.object(
                    run_paper_reasoning,
                    "check_gsm_runtime",
                    return_value=(python, {}, {}),
                ) as check,
                patch.object(
                    run_paper_reasoning.subprocess,
                    "run",
                    return_value=SimpleNamespace(returncode=0),
                ) as probe,
                patch.object(run_paper_reasoning, "run") as create,
            ):
                run_paper_reasoning.prepare_gsm_runtime(args, work)
            check.assert_called_once_with(python)
            self.assertEqual(probe.call_count, 1)
            create.assert_not_called()

    def test_prepare_environment_does_not_start_evaluation(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            args = SimpleNamespace(
                python=Path("/bootstrap/python"),
                gsm_python=None,
                hf_home=Path("/cache"),
                gpus=None,
                lease_dir=None,
                math_python=None,
                lighteval_python=None,
                prepare_env=True,
                prepare_only=False,
                resume=False,
                smoke=False,
            )
            with (
                patch.object(
                    run_paper_reasoning,
                    "prepare_gsm_runtime",
                    return_value=(Path("/gsm/python"), {}, {}),
                ),
                patch.object(run_paper_reasoning, "run") as run,
            ):
                run_paper_reasoning.execute(args, work)
            command = run.call_args.args[0]
            self.assertIn("--prepare-env", command)
            self.assertNotIn("--gpus", command)
            self.assertNotIn("--lease-dir", command)
            self.assertEqual(command[command.index("--work-dir") + 1], work)
            self.assertFalse((work / "summary.json").exists())

    def test_setup_menu_reaches_cold_reasoning_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / "setup"
            latest = Path(temporary) / "latest.json"
            latest.write_text('{"quality_python": "/quality/bin/python"}')
            ui = Mock()
            ui.choose.side_effect = [(3,), (3,)]
            ui.ask.side_effect = ["/cache", "y"]
            ui.secret.return_value = ""

            def succeed(*_):
                preparation = work / "preparation"
                preparation.mkdir()
                (preparation / "runtime-gsm8k.json").write_text(
                    '{"python": "/gsm/bin/python", "status": "compatible"}'
                )
                return 0

            child = Mock(side_effect=succeed)
            with (
                patch.object(artifact_environment, "LATEST", latest),
                patch.object(artifact_environment, "discover", return_value=[]),
                patch.object(
                    artifact_environment, "choose_existing", return_value=None
                ),
                patch.object(artifact_environment, "credentials"),
                patch.object(
                    artifact_environment,
                    "selected_python",
                    return_value="/bootstrap/python",
                ) as select,
            ):
                code = artifact_environment.run_setup(ui, work, child)
            self.assertEqual(code, 0)
            self.assertFalse(select.call_args.args[1])
            command = child.call_args.args[0]
            self.assertIn(str(TOOLS / "run_paper_reasoning.py"), command)
            self.assertIn("--prepare-only", command)
            recorded = json.loads(latest.read_text())
            self.assertEqual(recorded["gsm_python"], "/gsm/bin/python")
            self.assertEqual(recorded["quality_python"], "/quality/bin/python")


if __name__ == "__main__":
    unittest.main()
