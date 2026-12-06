"""Pinned Hugging Face originals and freshly frozen public evaluation inputs.

No SPR assets are downloaded. All calibration and reasoning requests generated
here are controlled inputs, not claims of historical prompt identity.
"""

from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .cache_io import sha256_file
from .common import private_json, require
from .paper_resources import disk_budget

CONFIG_KEYS = {
    "N4LA_BOOTSTRAP_" + k
    for k in ("SOURCES", "REASONING_TASKS", "QUICK_TOKENS", "QUICK_LIMIT")
}
MODEL_SOURCES = {
    "qwen_nvfp4": ("nvidia/Qwen3-8B-NVFP4", "ccd10a893cbca613259517c3efe08e151ddf2b8e"),
    "qwen_dense": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "nano_nvfp4": (
        "nvidia/NVIDIA-Nemotron-Nano-9B-v2-NVFP4",
        "8556c9164ddb43fe1f4f4ad730593b3c5e3f7328",
    ),
    "nano_dense": (
        "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "6533e8de2c68e4536bf7c411d7a3ce5734111476",
    ),
    "reasoning_nvfp4": (
        "nm-testing/DeepSeek-R1-Distill-Qwen-32B-NVFP4",
        "df352b5db7612ac35b6e6a0c4ceafff5608befd6",
    ),
}
DATA_SOURCES = {
    "wikitext": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"),
    "c4": ("allenai/c4", "main"),
    "pg19": ("emozilla/pg19", "main"),
    "fineweb": ("HuggingFaceFW/fineweb-edu", "main"),
    "math500": ("HuggingFaceH4/MATH-500", "main"),
    "aime24": ("HuggingFaceH4/aime_2024", "main"),
    "mmlu": ("cais/mmlu", "main"),
    "gsm8k": ("openai/gsm8k", "main"),
    "gpqa_diamond": ("Idavidrein/gpqa", "main"),
}
PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "*.py",
    "*.jinja",
]


def download_snapshot(repo, revision, cache, files, workers):
    """Resume transfer failures through serial HTTP in an isolated process."""
    import httpx
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    options = dict(repo_id=repo, revision=revision, cache_dir=str(cache))
    serial_http = os.environ.get("HF_HUB_DISABLE_XET", "").upper() in {
        "1",
        "ON",
        "YES",
        "TRUE",
    }
    if serial_http:
        cached = [try_to_load_from_cache(filename=name, **options) for name in files]
        if all(isinstance(path, str) and Path(path).is_file() for path in cached):
            return snapshot_download(
                **options, allow_patterns=PATTERNS, local_files_only=True
            )
    else:
        try:
            return snapshot_download(
                **options, allow_patterns=PATTERNS, max_workers=min(4, workers)
            )
        except (OSError, RuntimeError, httpx.HTTPError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                raise
            if isinstance(error, OSError) and error.errno not in (
                None,
                errno.EIO,
                errno.EEXIST,
                errno.ECONNRESET,
                errno.ETIMEDOUT,
            ):
                raise
            if isinstance(error, RuntimeError) and not any(
                text in str(error).lower() for text in ("xet", "i/o", "connection")
            ):
                raise
    # A new interpreter reads HF_HUB_DISABLE_XET before importing the Hub.
    # Credentials stay in the inherited environment and token file.
    script = """
import json, sys
from huggingface_hub import hf_hub_download
options, files = json.loads(sys.argv[1])
for name in files:
    hf_hub_download(filename=name, **options)
"""
    request = json.dumps([options, files])
    for attempt in range(3):
        print(
            f"Resuming HF snapshot over serial HTTP (attempt {attempt + 1}/3)",
            flush=True,
        )
        try:
            subprocess.run(
                [sys.executable, "-c", script, request],
                env=dict(os.environ, HF_HUB_DISABLE_XET="1"),
                check=True,
                timeout=6 * 60 * 60,
            )
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))
    return snapshot_download(**options, allow_patterns=PATTERNS, local_files_only=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sources(overrides):
    result = {
        k: {"repo": v[0], "revision": v[1]}
        for k, v in {**MODEL_SOURCES, **DATA_SOURCES}.items()
    }
    for key, value in overrides.items():
        require(
            key in result,
            "Unsupported source override (SPR downloads are forbidden): " + key,
        )
        require(
            isinstance(value, dict) and set(value) == {"repo", "revision"},
            "Sources require repo and revision",
        )
        require(
            all(isinstance(x, str) and x for x in value.values()),
            "Invalid source identity",
        )
        result[key] = dict(value)
    return result


def remaining_download_bytes(blobs, blob_id, size):
    """Count bytes still needed for an existing or resumable HF Hub blob."""
    if not blob_id:
        return size
    blob = blobs / blob_id
    try:
        if blob.stat().st_size == size:
            return 0
    except FileNotFoundError:
        pass
    try:
        partial = blob.with_suffix(".incomplete").stat()
    except FileNotFoundError:
        return size
    return max(0, size - min(partial.st_size, partial.st_blocks * 512))


def interleave(left, right):
    for pair in itertools.zip_longest(left, right):
        for value in pair:
            if value is not None:
                yield value


def text_rows(rows, count=None, *, chunks=False):
    """Match the stock loader's ordering, whitespace and 6000-character chunks."""
    result = []
    iterator = iter(rows)
    try:
        for row in iterator:
            raw = row.get("text", "")
            if not isinstance(raw, str) or not raw.strip():
                continue
            values = [raw]
            if chunks:
                raw = raw.strip()
                values = [raw[i : i + 6000].strip() for i in range(0, len(raw), 6000)]
                values = [v for v in values if len(v) >= 200]
            for value in values:
                result.append(value)
                if count is not None and len(result) == count:
                    return result
    finally:
        close = getattr(iterator, "close", None)
        if close:
            close()
    require(
        count is None or len(result) == count,
        "Dataset ended before required text count",
    )
    return result


class Assets:
    def __init__(self, spec):
        self.spec = spec
        self.home = Path(spec["hf_home"])
        self.work = Path(spec["work_dir"])
        self.memo = self.work / ".hash_memo"
        self.settings = sources(
            json.loads(
                spec.get("source_config", {}).get("N4LA_BOOTSTRAP_SOURCES", "{}")
            )
        )
        self.lock_path = self.work / "hf-sources.lock.json"
        self.lock = (
            json.loads(self.lock_path.read_text()) if self.lock_path.exists() else {}
        )
        self.receipts = []

    def resolve(self, key):
        from huggingface_hub import HfApi

        requested = self.settings[key]
        saved = self.lock.get(key)
        if saved:
            require(
                saved["requested"] == requested, "HF source changed on resume: " + key
            )
            return saved["sha"]
        kind = "model" if key in MODEL_SOURCES else "dataset"
        info = HfApi().repo_info(
            requested["repo"], repo_type=kind, revision=requested["revision"]
        )
        require(len(info.sha) == 40, "HF returned a non-immutable revision")
        self.lock[key] = {"requested": requested, "sha": info.sha}
        private_json(self.lock_path, self.lock)
        return info.sha

    def model(self, key):
        import fnmatch

        from huggingface_hub import HfApi, try_to_load_from_cache

        repo, rev = self.settings[key]["repo"], self.resolve(key)
        print(
            f"HF original: {key} at {rev} (download, then verify file hashes)",
            flush=True,
        )
        info = HfApi().model_info(repo, revision=rev, files_metadata=True)
        files = [
            f
            for f in info.siblings
            if any(fnmatch.fnmatch(f.rfilename, p) for p in PATTERNS)
        ]
        hub = self.home / "hub"
        blobs = hub / ("models--" + repo.replace("/", "--")) / "blobs"
        missing_bytes = 0
        counted_blobs = set()
        for f in files:
            cached = try_to_load_from_cache(
                repo, f.rfilename, revision=rev, cache_dir=hub
            )
            if isinstance(cached, str) and Path(cached).is_file():
                continue
            blob_id = (
                (f.lfs.sha256 if hasattr(f.lfs, "sha256") else f.lfs["sha256"])
                if f.lfs
                else f.blob_id
            )
            if blob_id and blob_id in counted_blobs:
                continue
            counted_blobs.add(blob_id)
            missing_bytes += remaining_download_bytes(blobs, blob_id, f.size or 0)
        if missing_bytes:
            disk_budget(hub, missing_bytes)
        path = Path(
            download_snapshot(
                repo,
                rev,
                self.home / "hub",
                [f.rfilename for f in files],
                self.spec["workers"],
            )
        )
        hashes = {}
        for f in files:
            local = path / f.rfilename
            require(local.is_file(), "Incomplete HF model snapshot: " + f.rfilename)
            actual = sha256_file(local, memo_dir=self.memo)
            if f.lfs:
                expected = f.lfs.sha256 if hasattr(f.lfs, "sha256") else f.lfs["sha256"]
                require(actual == expected, "HF LFS SHA256 mismatch: " + f.rfilename)
            elif f.blob_id:
                data = local.read_bytes()
                require(
                    hashlib.sha1(
                        b"blob " + str(len(data)).encode() + b"\0" + data
                    ).hexdigest()
                    == f.blob_id,
                    "HF Git blob mismatch: " + f.rfilename,
                )
            hashes[f.rfilename] = actual
        require(
            "config.json" in hashes and any(n.endswith(".safetensors") for n in hashes),
            "Invalid model snapshot",
        )
        self.receipts.append(
            {"key": key, "repo": repo, "revision": rev, "files": hashes}
        )
        return path

    def dataset(self, key, config, split):
        from datasets import load_dataset

        rev = self.resolve(key)
        repo = self.settings[key]["repo"]
        rows = load_dataset(
            repo,
            config,
            split=split,
            revision=rev,
            streaming=True,
            cache_dir=str(self.home / "datasets"),
        )
        return rows, rev

    def frozen(self, name, identity, build):
        """Serialize publication when several models share the same input cache."""
        parent = self.home / "n4la-inputs" / name
        parent.mkdir(parents=True, exist_ok=True)
        key = digest(identity)
        with (parent / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            root = parent / key
            if (root.exists() or root.is_symlink()) and not (
                root / "complete.json"
            ).is_file():
                print(
                    f"Preserving incomplete cached input: {root}. "
                    "Preparing a verified copy in the work directory.",
                    flush=True,
                )
                root = self.work / "n4la-inputs" / name / key
            return self._frozen_locked(root, name, identity, build)

    def _frozen_locked(self, root, name, identity, build):
        """A completed input directory is immutable and rehashed on reuse."""
        receipt = root / "complete.json"
        if receipt.exists():
            print(f"Verify cached input: {name}/{digest(identity)[:12]}", flush=True)
            saved = json.loads(receipt.read_text())
            require(saved["identity"] == identity, "Frozen input identity mismatch")
            require(
                saved["files"]
                == {
                    k: sha256_file(root / k, memo_dir=self.memo) for k in saved["files"]
                },
                "Frozen dataset bytes changed",
            )
            return root
        require(
            not root.exists() and not root.is_symlink(),
            f"Incomplete frozen input in the work directory: {root}",
        )
        root.parent.mkdir(parents=True, exist_ok=True)
        import tempfile

        attempt = Path(
            tempfile.mkdtemp(prefix=digest(identity) + ".attempt-", dir=root.parent)
        )
        print(f"Freeze public input: {name}/{digest(identity)[:12]}", flush=True)
        build(attempt)
        hashes = {
            str(p.relative_to(attempt)): sha256_file(p, memo_dir=self.memo)
            for p in sorted(attempt.rglob("*"))
            if p.is_file()
        }
        private_json(attempt / "complete.json", {"identity": identity, "files": hashes})
        attempt.rename(root)
        return root

    def calibration(self, mixed=False):
        keys = ["wikitext", "c4"] if mixed else ["pg19", "fineweb"]
        revisions = {k: self.resolve(k) for k in keys}
        identity = dict(
            revisions=revisions,
            sources={k: self.settings[k] for k in keys},
            recipe=(
                "wiki-c4-interleave-12000"
                if mixed
                else "pg19-fineweb-6000chars-4000each"
            ),
            version=1,
        )

        def build(out):
            if mixed:
                a = text_rows(
                    self.dataset("wikitext", "wikitext-2-raw-v1", "train")[0], 12000
                )
                b = text_rows(self.dataset("c4", "en", "train")[0], 12000)
            else:
                a = text_rows(self.dataset("pg19", None, "train")[0], 4000, chunks=True)
                b = text_rows(
                    self.dataset("fineweb", None, "train")[0], 4000, chunks=True
                )
            with (out / "calibration.jsonl").open("w") as stream:
                for text in interleave(a, b):
                    stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            private_json(
                out / "input_receipts.json",
                dict(**identity, historical_identity_established=False),
            )

        return self.frozen("calibration", identity, build) / "calibration.jsonl"

    def evaluation_texts(self):
        identity = dict(
            revisions={k: self.resolve(k) for k in ["wikitext", "c4"]},
            sources={k: self.settings[k] for k in ["wikitext", "c4"]},
            version=1,
        )

        def build(out):
            wiki = text_rows(self.dataset("wikitext", "wikitext-2-raw-v1", "test")[0])
            c4 = text_rows(self.dataset("c4", "en", "validation")[0], 2048)
            private_json(out / "wikitext2_raw_test.json", {"texts": wiki})
            private_json(out / "c4_validation_first_2048.json", {"texts": c4})
            private_json(
                out / "input_receipts.json",
                dict(**identity, historical_identity_established=False),
            )

        return self.frozen("ppl", identity, build)


def warm_nano_code(model):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    config = json.loads((model / "config.json").read_text())
    reference = config.get("auto_map", {}).get("AutoModelForCausalLM")
    require(isinstance(reference, str), "Nano original remote-code reference missing")
    cls = get_class_from_dynamic_module(
        reference, str(model), code_revision=MODEL_SOURCES["nano_dense"][1]
    )
    import inspect

    code = Path(inspect.getfile(cls))
    require(
        sha256_file(code)
        == "9c831864760ab5d62787040fbd05039e6dfec4b6239d1fcc96ec635efc114734",
        "Nano remote modeling source differs from the qualified original",
    )


def prepare(spec):
    assets = Assets(spec)
    selected, full = spec["models"], spec["profile"] == "full"
    calibration = assets.calibration()
    suite = {
        "N4LA_CALIBRATION_JSONL": str(calibration),
        "N4LA_OUTPUT_DIR": str(Path(spec["output_root"]) / "quant"),
        "N4LA_WORKERS": spec["workers"],
        "N4LA_BATCH_SIZE": spec["batch_size"],
        "N4LA_ALLOW_NETWORK": "1",
    }
    quant = [m for m in selected if m != "reasoning32b"]
    if quant:
        suite["N4LA_MODELS"] = ",".join(quant)
        suite["N4LA_TEXTS_DIR"] = str(assets.evaluation_texts())
    for model, prefix, key in [
        ("qwen3-8b", "QWEN", "qwen"),
        ("nano9b", "NANO", "nano"),
    ]:
        if model not in selected:
            continue
        native = assets.model(key + "_nvfp4")
        suite["N4LA_" + prefix + "_MODEL_DIR"] = str(native)
        suite["N4LA_" + prefix + "_NVFP4"] = str(native)
        if full:
            suite["N4LA_" + prefix + "_DENSE_MODEL_DIR"] = str(
                assets.model(key + "_dense")
            )
        if model == "nano9b":
            warm_nano_code(native)
            if full:
                suite["N4LA_NANO_MIXED_CALIBRATION_JSONL"] = str(
                    assets.calibration(mixed=True)
                )
    reasoning = {}
    if "reasoning32b" in selected:
        from .bootstrap_tasks import prepare_reasoning_tasks

        native = assets.model("reasoning_nvfp4")
        values = spec.get("source_config", {})
        task_names = str(
            values.get(
                "N4LA_BOOTSTRAP_REASONING_TASKS",
                "mmlu,gsm8k,gpqa_diamond,aime24,math500" if full else "math500",
            )
        ).split(",")
        limit = int(values.get("N4LA_BOOTSTRAP_QUICK_LIMIT", 2))
        require(limit > 0, "Quick limit must be positive")
        identity = dict(
            revisions={k: assets.resolve(k) for k in task_names},
            sources={k: assets.settings[k] for k in task_names},
            tokenizer=assets.receipts[-1],
            tasks=task_names,
            profile=spec["profile"],
            limit=limit,
            builder_sha256=sha256_file(Path(__file__).with_name("bootstrap_tasks.py")),
        )
        taskdir = (
            assets.frozen(
                "reasoning",
                identity,
                lambda out: prepare_reasoning_tasks(
                    out / "requests",
                    native,
                    task_names,
                    spec["profile"],
                    limit,
                    assets.dataset,
                ),
            )
            / "requests"
        )
        for group, taskset in [
            ("math", {"math500", "mmlu", "gsm8k"}),
            ("lighteval", {"aime24", "gpqa_diamond"}),
        ]:
            tasks = [t for t in task_names if t in taskset]
            if not tasks:
                continue
            reasoning[group] = {
                "N4LA_REASONING_MODEL_DIR": str(native),
                "N4LA_REASONING_NVFP4": str(native),
                "N4LA_REASONING_TASKS_DIR": str(taskdir),
                "N4LA_REASONING_TASKS": ",".join(tasks),
                "N4LA_REASONING_BACKEND": "vllm-bfp8",
                "N4LA_REASONING_WORKERS": spec["workers"],
                "N4LA_REASONING_QUICK_LIMIT": limit,
                "N4LA_REASONING_QUICK_TOKENS": int(
                    values.get("N4LA_BOOTSTRAP_QUICK_TOKENS", 1024)
                ),
                "N4LA_REASONING_OUTPUT_DIR": str(
                    Path(spec["output_root"]) / ("reasoning-" + group)
                ),
            }
    return dict(
        schema_version=1,
        suite_config=suite,
        reasoning_configs=reasoning,
        calibration=str(calibration),
        assets=assets.receipts,
        scope="Fresh controlled calibration/prompts; no historical-input identity claim; SPR generated by our pruner",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    spec = json.loads(args.config.read_text())
    require(spec.get("schema_version") == 1, "Unsupported asset specification")
    os.environ["HF_HOME"] = spec["hf_home"]
    os.environ["HF_HUB_CACHE"] = str(Path(spec["hf_home"]) / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(Path(spec["hf_home"]) / "datasets")
    os.environ["HF_MODULES_CACHE"] = str(Path(spec["hf_home"]) / "modules")
    private_json(args.output, prepare(spec))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
