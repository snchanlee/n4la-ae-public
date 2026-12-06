"""Export response journals as immutable, response-free reasoning requests."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from n4la_ae.reasoning_inputs import read_requests, validate_paths  # noqa: E402

KEEP = (
    "question_id",
    "repeat",
    "prompt",
    "gold",
    "seed",
    "prompt_hash",
    "fewshot_ids",
    "fewshot_seed",
    "choices",
)
BASE = ("question_id", "repeat", "prompt", "gold", "seed")


def fail(message):
    raise ValueError(message)


def load_profile():
    profile = json.loads((ROOT / "recipes/reasoning_profiles.json").read_text())
    return profile


def archived_gsm8k_input(row):
    """Derive example identifiers from the five rendered historical turns."""
    repeat = row["repeat"]
    prompt = row["prompt"]
    if repeat not in range(5) or row["seed"] != 24680 + repeat:
        fail("Unexpected archived GSM8K repeat or seed")
    turns = prompt.split("<｜User｜>")[1:]
    if len(turns) != 6 or any("<｜Assistant｜>" not in turn for turn in turns):
        fail("Archived GSM8K prompt must contain five examples and a query")
    return dict(
        row,
        fewshot_seed=row["seed"],
        fewshot_ids=[hashlib.sha256(turn.encode()).hexdigest() for turn in turns[:5]],
    )


def read_source(item, task, source_format):
    if not isinstance(item, dict) or not isinstance(item.get("path"), str):
        fail("Each source requires path and sha256")
    expected = item.get("sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        fail("Each source requires a SHA256 hex digest")
    path = item["_resolved"]
    digest = hashlib.sha256()
    rows = {}
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            digest.update(raw)
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                fail(f"Invalid JSONL at {path.name}:{number}: {exc}")
            if not isinstance(row, dict):
                fail(f"Expected JSON object at {path.name}:{number}")
            if "task" in row and row["task"] != task:
                fail(f"Source task mismatch at {path.name}:{number}")
            if not all(key in row for key in BASE):
                fail(f"Missing request field at {path.name}:{number}")
            if source_format == "archived_gsm8k":
                row = archived_gsm8k_input(row)
                if "prompt_hash" not in row:
                    fail("Archived GSM8K row is missing its prompt hash")
            key = (str(row["question_id"]), row["repeat"])
            if key in rows:
                fail(f"Duplicate question/repeat key in {path.name}: {key}")
            clean = {field: row[field] for field in KEEP if field in row}
            actual_prompt_hash = hashlib.sha256(str(row["prompt"]).encode()).hexdigest()
            if "prompt_hash" in clean and clean["prompt_hash"] != actual_prompt_hash:
                fail(f"Prompt hash mismatch in {path.name}: {key}")
            rows[key] = clean
    if digest.hexdigest().lower() != expected.lower():
        fail(f"Source SHA256 mismatch: {path.name}")
    return rows, digest.hexdigest()


def sort_key(row):
    qid = row["question_id"]
    if isinstance(qid, int) and not isinstance(qid, bool):
        qsort = (0, qid)
    elif isinstance(qid, str):
        try:
            qsort = (0, int(qid))
        except ValueError:
            qsort = (1, qid)
    else:
        qsort = (2, str(qid))
    return qsort, row["repeat"]


def freeze(manifest_path, output):
    manifest_path = manifest_path.resolve()
    output = output.resolve()
    if output.exists():
        fail("Output directory must not already exist")
    try:
        spec = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        fail(f"Cannot read input manifest: {exc}")
    if not isinstance(spec, dict) or spec.get("schema_version") != 1:
        fail("Input manifest schema_version must be 1")
    profile = load_profile()
    task = spec.get("task")
    if task not in profile["tasks"]:
        fail("task must be a task in recipes/reasoning_profiles.json")
    for field in ("dataset_revision", "split", "prompt_source"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            fail(f"{field} must be an explicit nonempty string")
    sources = spec.get("sources")
    if not isinstance(sources, list) or not sources:
        fail("sources must be a nonempty list")
    paired = spec.get("paired_sources", [])
    if not isinstance(paired, list):
        fail("paired_sources must be a list")
    source_format = spec.get("source_format", "journal")
    if source_format not in {"journal", "archived_gsm8k"}:
        fail("Unknown source_format")
    if source_format == "archived_gsm8k" and (task != "gsm8k" or not paired):
        fail("Archived GSM8K requires paired journals")
    parsed = []
    for group in (sources, paired):
        result = []
        for item in group:
            if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                fail("Each source requires path and sha256")
            resolved = Path(item["path"])
            if not resolved.is_absolute():
                resolved = manifest_path.parent / resolved
            if not resolved.is_file():
                fail(f"Source file is missing: {resolved}")
            copied = dict(item, _resolved=resolved.resolve())
            result.append(copied)
        parsed.append(result)
    all_sources = parsed[0] + parsed[1]
    validate_paths(output, [item["_resolved"].parent for item in all_sources])
    primary = {}
    receipts = []
    for item in parsed[0]:
        rows, digest = read_source(item, task, source_format)
        if set(primary).intersection(rows):
            fail("Duplicate question/repeat keys across primary source shards")
        primary.update(rows)
        receipts.append(
            {"role": "primary", "file": item["_resolved"].name, "sha256": digest}
        )
    if parsed[1]:
        paired_rows = {}
        for item in parsed[1]:
            rows, digest = read_source(item, task, source_format)
            if set(paired_rows).intersection(rows):
                fail("Duplicate question/repeat keys across paired source shards")
            paired_rows.update(rows)
            receipts.append(
                {"role": "paired", "file": item["_resolved"].name, "sha256": digest}
            )
        if primary.keys() != paired_rows.keys():
            fail("Paired sources have different complete question/repeat grids")
        for key, row in primary.items():
            other = paired_rows[key]
            for field in ("prompt", "gold", "seed"):
                if row[field] != other[field]:
                    fail(f"Paired source {field} mismatch: {key}")
            for item_row in (row, other):
                if (
                    "prompt_hash" in item_row
                    and item_row["prompt_hash"]
                    != hashlib.sha256(item_row["prompt"].encode()).hexdigest()
                ):
                    fail(f"Paired source prompt hash mismatch: {key}")
    rows = sorted(primary.values(), key=sort_key)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.", dir=output.parent
    ) as temp:
        stage = Path(temp)
        data_path = stage / f"{task}.jsonl"
        with data_path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        frozen_manifest = {
            "schema_version": 1,
            "historical_paper_identity_established": False,
            "tasks": {
                task: {
                    "dataset_revision": spec["dataset_revision"],
                    "split": spec["split"],
                    "prompt_source": spec["prompt_source"],
                    "scorer": profile["tasks"][task]["scorer"],
                    "source_format": source_format,
                    "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                    "sources": receipts,
                }
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(frozen_manifest, indent=2) + "\n"
        )
        read_requests(stage, [task], profile, "full", 1, 1)
        if output.exists():
            fail("Output appeared while freezing; refusing to replace it")
        os.rename(stage, output)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = freeze(args.manifest, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(
        f"Frozen {count} {json.loads(args.manifest.read_text())['task']} requests to {args.output}"
    )


if __name__ == "__main__":
    main()
