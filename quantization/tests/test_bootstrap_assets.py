"""Cold-start input preparation contracts, using no network or accelerator."""

import errno
import json
import shutil
import subprocess
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from n4la_ae import bootstrap_assets as b


class BootstrapAssetTests(unittest.TestCase):
    def test_http_mode_starts_serially_and_complete_cache_skips_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            existing = Path(tmp) / "model.safetensors"
            existing.write_bytes(b"cached")
            for cached, launches in [(None, 1), (str(existing), 0)]:
                with (
                    patch.dict(b.os.environ, {"HF_HUB_DISABLE_XET": "1"}),
                    patch(
                        "huggingface_hub.try_to_load_from_cache", return_value=cached
                    ),
                    patch(
                        "huggingface_hub.snapshot_download",
                        return_value="/cache/snapshot",
                    ) as snapshot,
                    patch.object(b.subprocess, "run") as run,
                ):
                    self.assertEqual(
                        b.download_snapshot(
                            "test/original",
                            "a" * 40,
                            "/cache",
                            ["model.safetensors"],
                            4,
                        ),
                        "/cache/snapshot",
                    )
                    self.assertEqual(run.call_count, launches)
                    self.assertEqual(snapshot.call_count, 1)
                    self.assertTrue(snapshot.call_args.kwargs["local_files_only"])

    def test_permission_response_does_not_trigger_download_retry(self):
        import httpx

        error = httpx.HTTPStatusError(
            "forbidden",
            request=httpx.Request("GET", "https://example.com"),
            response=httpx.Response(403),
        )
        with (
            patch("huggingface_hub.snapshot_download", side_effect=error),
            patch.object(b.subprocess, "run") as run,
            self.assertRaises(httpx.HTTPStatusError),
        ):
            b.download_snapshot(
                "test/original", "a" * 40, "/cache", ["model.safetensors"], 2
            )
        run.assert_not_called()

    def test_failed_xet_transfer_resumes_http_without_changing_parent_environment(self):
        options = dict(
            repo="test/original",
            revision="a" * 40,
            cache="/cache",
            files=["model.safetensors"],
            workers=2,
        )
        with (
            patch(
                "huggingface_hub.snapshot_download",
                side_effect=[OSError(errno.EIO, "Xet I/O error"), "/cache/snapshot"],
            ) as snapshot,
            patch.object(b.subprocess, "run") as run,
            patch.dict(b.os.environ, {"HF_HUB_DISABLE_XET": "0"}),
        ):
            self.assertEqual(b.download_snapshot(**options), "/cache/snapshot")
            request = json.loads(run.call_args.args[0][-1])
            self.assertEqual(
                request,
                [
                    {
                        "repo_id": "test/original",
                        "revision": "a" * 40,
                        "cache_dir": "/cache",
                    },
                    ["model.safetensors"],
                ],
            )
            self.assertEqual(run.call_args.kwargs["env"]["HF_HUB_DISABLE_XET"], "1")
            self.assertEqual(b.os.environ["HF_HUB_DISABLE_XET"], "0")
            self.assertTrue(snapshot.call_args.kwargs["local_files_only"])

    def test_download_retries_are_bounded_and_disk_errors_fail_immediately(self):
        for error, expected_attempts in [
            (OSError(errno.EIO, "I/O"), 3),
            (OSError(errno.ENOSPC, "full"), 0),
        ]:
            with (
                patch("huggingface_hub.snapshot_download", side_effect=error),
                patch.object(
                    b.subprocess,
                    "run",
                    side_effect=subprocess.CalledProcessError(1, ["python"]),
                ) as run,
                patch.object(b.time, "sleep"),
                self.assertRaises((OSError, subprocess.CalledProcessError)),
            ):
                b.download_snapshot(
                    "test/original", "a" * 40, "/cache", ["model.safetensors"], 2
                )
            self.assertEqual(run.call_count, expected_attempts)

    def spec(self, root, models=None):
        work = root / "work"
        work.mkdir(exist_ok=True)
        return dict(
            schema_version=1,
            models=models or ["qwen3-8b", "nano9b"],
            profile="quick",
            hf_home=str(root / "hf"),
            work_dir=str(work),
            output_root=str(work / "outputs"),
            workers=2,
            batch_size=1,
            source_config={},
        )

    def test_chunking_order_and_early_stream_close(self):
        closed = []

        def stream():
            try:
                yield {"text": "  " + "a" * 6000 + "b" * 300 + "  "}
                raise AssertionError("Read beyond required calibration")
            finally:
                closed.append(True)

        self.assertEqual(b.text_rows(stream(), 2, chunks=True), ["a" * 6000, "b" * 300])
        self.assertEqual(closed, [True])
        self.assertEqual(list(b.interleave(["a", "c"], ["b"])), ["a", "b", "c"])

    def test_original_source_only_no_spr_download_override(self):
        for key in ["spr", "reasoning_spr", "nano_spr"]:
            with self.assertRaisesRegex(ValueError, "SPR downloads"):
                b.sources({key: {"repo": "anything", "revision": "main"}})

    def test_immutable_input_publish_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = b.Assets(self.spec(Path(tmp)))
            calls = []

            def build(out):
                calls.append(True)
                (out / "data.json").write_text("original")

            with patch.object(b, "disk_budget"):
                result = assets.frozen("test", {"revision": "a" * 40}, build)
                self.assertEqual(
                    result, assets.frozen("test", {"revision": "a" * 40}, build)
                )
                self.assertEqual(len(calls), 1)
                (result / "data.json").write_text("mutated")
                with self.assertRaisesRegex(ValueError, "bytes changed"):
                    assets.frozen("test", {"revision": "a" * 40}, build)

    def test_concurrent_models_share_one_verified_input_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = b.Assets(self.spec(Path(tmp)))
            calls = []

            def build(out):
                calls.append(True)
                time.sleep(0.03)
                (out / "data.json").write_text("shared")

            with patch.object(b, "disk_budget"), ThreadPoolExecutor(2) as pool:
                pending = [
                    pool.submit(assets.frozen, "test", {"revision": "a" * 40}, build)
                    for _ in range(2)
                ]
                results = [p.result(timeout=3) for p in pending]
            self.assertEqual(results[0], results[1])
            self.assertEqual(len(calls), 1)

    def test_partial_dataset_cannot_be_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = b.Assets(self.spec(Path(tmp)))

            def fail(out):
                (out / "data").write_text("partial")
                raise ValueError("disconnected")

            with (
                patch.object(b, "disk_budget"),
                self.assertRaisesRegex(ValueError, "disconnected"),
            ):
                assets.frozen("test", {}, fail)
            self.assertFalse(list((Path(tmp) / "hf").rglob("complete.json")))

    def test_legacy_incomplete_cache_is_preserved_and_rebuilt_in_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            assets = b.Assets(self.spec(Path(tmp)))
            identity = {"revision": "a" * 40}
            cached = assets.home / "n4la-inputs" / "ppl" / b.digest(identity)
            cached.mkdir(parents=True)
            (cached / "data").write_text("legacy")
            builds = []

            def build(out):
                builds.append(out)
                (out / "data").write_text("verified")

            with patch.object(b, "disk_budget"):
                local = assets.frozen("ppl", identity, build)
                self.assertEqual(assets.frozen("ppl", identity, build), local)

            self.assertEqual(local, assets.work / "n4la-inputs" / "ppl" / cached.name)
            self.assertEqual((local / "data").read_text(), "verified")
            self.assertEqual((cached / "data").read_text(), "legacy")
            self.assertFalse((cached / "complete.json").exists())
            self.assertEqual(len(builds), 1)

    def test_quick_sources_never_download_dense_or_spr_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls = []

            def model(obj, key):
                calls.append(key)
                return root / key

            with (
                patch.object(
                    b.Assets, "calibration", return_value=root / "calibration.jsonl"
                ),
                patch.object(b.Assets, "evaluation_texts", return_value=root / "texts"),
                patch.object(b.Assets, "model", model),
                patch.object(b, "warm_nano_code"),
            ):
                receipt = b.prepare(self.spec(root))
            self.assertEqual(calls, ["qwen_nvfp4", "nano_nvfp4"])
            self.assertEqual(receipt["reasoning_configs"], {})
            self.assertFalse(any("SPR" in key for key in receipt["suite_config"]))

    def test_disk_projection_includes_requested_new_bytes(self):
        with patch.object(
            shutil,
            "disk_usage",
            return_value=SimpleNamespace(total=100, used=90, free=7),
        ):
            b.disk_budget("/", 7)
            with self.assertRaisesRegex(ValueError, "7 bytes available"):
                b.disk_budget("/", 8)

    def test_space_estimate_reuses_complete_and_partial_hub_blobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            blobs = Path(tmp)
            self.assertEqual(b.remaining_download_bytes(blobs, "abc", 16384), 16384)
            (blobs / "abc.incomplete").write_bytes(b"x" * 8192)
            self.assertEqual(b.remaining_download_bytes(blobs, "abc", 16384), 8192)
            (blobs / "abc").write_bytes(b"x" * 16384)
            self.assertEqual(b.remaining_download_bytes(blobs, "abc", 16384), 0)

    def test_reasoner_tasks_are_staged_below_input_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = self.spec(root, ["reasoning32b"])

            def model(obj, key):
                obj.receipts.append({"key": key})
                return root / "native"

            def freeze(obj, name, identity, build):
                out = root / "frozen"
                out.mkdir()
                build(out)
                return out

            def taskbuild(out, *args):
                self.assertFalse(out.exists())
                out.mkdir()
                return out

            with (
                patch.object(
                    b.Assets, "calibration", return_value=root / "calibration.jsonl"
                ),
                patch.object(b.Assets, "model", model),
                patch.object(b.Assets, "resolve", return_value="a" * 40),
                patch.object(b.Assets, "frozen", freeze),
                patch("n4la_ae.bootstrap_tasks.prepare_reasoning_tasks", taskbuild),
            ):
                receipt = b.prepare(spec)
            config = receipt["reasoning_configs"]["math"]
            self.assertEqual(
                config["N4LA_REASONING_TASKS_DIR"], str(root / "frozen" / "requests")
            )
            self.assertNotIn("N4LA_REASONING_SPR_1_4", config)
            self.assertEqual(receipt["calibration"], str(root / "calibration.jsonl"))


if __name__ == "__main__":
    unittest.main()
