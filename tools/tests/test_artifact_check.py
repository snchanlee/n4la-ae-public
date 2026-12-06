"""Recommendations must agree with visibility, run selection and local storage."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import artifact_check as check  # noqa: E402
import run_artifact  # noqa: E402


class FastCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        volume = {
            "free": 600 * check.GIB,
            "device": 1,
            "writable": True,
            "path": str(self.root),
        }
        self.host = dict(
            system="Linux",
            gpu_python=True,
            compiler=True,
            cpp=True,
            toolkit=True,
            quality_env=False,
            offline=False,
            work=volume.copy(),
            cache=volume.copy(),
            devices=[],
        )
        self.gpu = dict(
            name="NVIDIA B200",
            free=175 * check.GIB,
            driver="580.95",
            mig=False,
            busy=False,
        )

    def test_masks_and_incomplete_inventory(self):
        env = dict(
            NVIDIA_VISIBLE_DEVICES="GPU-B",
            CUDA_VISIBLE_DEVICES="0",
            N4LA_PAPER_GPUS="3",
        )
        with patch.dict(os.environ, env, clear=True), patch.object(
            check,
            "probe",
            side_effect=[
                (
                    True,
                    "0, GPU-A, NVIDIA B200, 580.95, 99, Disabled\n3, GPU-B, NVIDIA B200, 580.95, 999, Disabled",
                ),
                (False, "timed out"),
            ],
        ):
            devices, _ = check.inventory()
        self.assertEqual([d["uuid"] for d in devices], ["GPU-B"])
        self.assertIsNone(devices[0]["busy"])
        self.host["devices"] = [self.gpu | {"busy": None}]
        self.assertEqual(check.assess(self.host, 1, 0, 0)[0], "probe first")

    def test_menu_shortcuts_and_full_selection(self):
        for count, recommended in [(0, "review"), (1, "quick"), (2, "quick")]:
            with self.subTest(count=count), patch.object(
                check, "host", return_value=self.host
            ):
                self.host["devices"] = [self.gpu.copy() for _ in range(count)]
                report = check.check()
                self.assertEqual(len(report["experiments"]), 17)
                self.assertEqual(report["recommended"], recommended)
                states = {r["experiment"]: r["status"] for r in report["experiments"]}
                self.assertEqual(
                    states["Table III full accuracy"],
                    "candidate" if count >= 2 else "need GPU",
                )
                ui = Mock()
                ui.choose.side_effect = lambda _, opts, default: [int(default)]
                mode, jobs = run_artifact.selections(ui, report)
                self.assertEqual(mode, recommended)
                self.assertEqual(
                    [j.key for j in jobs],
                    ["quick"] if count else ["figure8", "figure10"],
                )

    def test_busy_other_hardware_vram_and_software(self):
        for override, want in [
            ({"busy": True}, "need GPU"),
            ({"mig": True}, "need GPU"),
            ({"name": "NVIDIA A100"}, "probe first"),
            ({"driver": "535"}, "probe first"),
            ({"free": 2 * check.GIB}, "verify VRAM"),
        ]:
            with self.subTest(device=override):
                self.host["devices"] = [self.gpu | override]
                self.assertEqual(check.assess(self.host, 1, 6 * check.GIB, 0)[0], want)
        self.host.update(devices=[self.gpu], toolkit=None)
        self.assertEqual(check.assess(self.host, 1, 0, 0, hybrid=True)[0], "prepare")
        self.assertEqual(check.assess(self.host, 1, 0, 0)[0], "candidate")

    def test_storage_cache_and_optional_spr(self):
        weight = 10 * check.GIB
        self.host.update(devices=[self.gpu])
        self.host["work"]["free"] = 30 * check.GIB
        self.assertEqual(check.assess(self.host, 1, weight, weight)[0], "candidate")
        self.assertEqual(
            check.assess(self.host, 1, weight, weight, spr=True)[0], "check space"
        )
        self.host["cache"]["device"] = 2
        self.assertEqual(
            check.assess(self.host, 1, weight, weight, spr=True)[0], "candidate"
        )
        self.host["offline"] = True
        self.assertEqual(check.assess(self.host, 1, weight, weight)[0], "stage weights")
        self.assertEqual(check.assess(self.host, 1, weight, 0)[0], "verify inputs")
        self.assertEqual(check.assess(self.host, 0, 0, 0)[0], "ready")

    def test_local_shard_sizes_without_hashing(self):
        identity = dict(
            repo="org/m",
            revision="rev",
            hf_weights={
                "a": dict(bytes=4, sha256="oid"),
                "b": dict(bytes=6, sha256="other"),
            },
        )
        self.assertEqual(check.model_storage(self.root, identity), (10, 10))
        repo = self.root / "models--org--m"
        (repo / "blobs").mkdir(parents=True)
        (repo / "blobs/oid").write_bytes(b"abcd")
        self.assertEqual(check.model_storage(self.root, identity), (10, 6))
        snap = repo / "snapshots/rev"
        snap.mkdir(parents=True)
        (snap / "b").write_bytes(b"123456")
        self.assertEqual(check.model_storage(self.root, identity), (10, 0))
        sources = json.loads(
            (check.ROOT / "quantization/recipes/paper_sources.json").read_text()
        )
        reasoning = json.loads(
            (check.ROOT / "configs/reasoning-shards.json").read_text()
        )
        self.assertEqual(
            sources["reasoning"], {k: reasoning[k] for k in ("repo", "revision")}
        )

    def test_entry_points_return_json_without_creating_paths(self):
        for entry in ("run.sh", "setup.sh"):
            env = dict(
                os.environ, CUDA_VISIBLE_DEVICES="", HF_HOME=str(self.root / "hf")
            )
            raw = subprocess.check_output(
                [
                    str(check.ROOT / entry),
                    "--check",
                    "--json",
                    "--work-dir",
                    str(self.root / "work"),
                ],
                env=env,
            )
            self.assertEqual(json.loads(raw)["recommended"], "review")
        self.assertEqual(list(self.root.iterdir()), [])
