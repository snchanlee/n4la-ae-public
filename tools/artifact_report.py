"""Read completed native runner outputs and present an artifact run report."""

import csv
import json
from pathlib import Path


def read_json(path):
    # A native writer may still be publishing this file during a snapshot.
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def csv_rows(path):
    try:
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        return []


def reasoning_summary_rows(summaries):
    return [
        {
            "task": row["task"],
            "method": row["variant"],
            "accuracy_pct": row["accuracy_pct"],
            "responses": row["responses"],
        }
        for row in summaries
    ]


def reasoning_data(directory):
    root = read_json(directory / "summary.json")
    control = directory / "four-tasks"
    state = read_json(control / "paper_state.json")
    rows = []
    files = []
    for case in state.get("cases", {}).values():
        for stage in case.get("plan", {}).get("stages", ()):
            path = Path(stage["result_file"])
            result = read_json(path)
            if stage["name"] != "generate":
                files.extend(
                    str(journal) for journal in path.parent.glob("*/responses.jsonl")
                )
            if result.get("status") in {
                "full_frozen_input_complete",
                "quick_limited_complete",
            }:
                files.append(str(path))
                rows.extend(reasoning_summary_rows(result["summaries"]))
    progress = {}
    for key, method in (("gsm8k-nvfp4", "nvfp4"), ("gsm8k-spr", "spr-1:4")):
        attempts = sorted((directory / key).glob("attempt-*"))
        if not attempts:
            continue
        output = attempts[-1]
        if (output / "responses.jsonl").is_file():
            files.append(str(output / "responses.jsonl"))
        current = read_json(output / "progress.json")
        if current:
            progress[key] = {
                k: current[k] for k in ("responses", "expected") if k in current
            }
        complete = read_json(output / "completion.json")
        proof = read_json(output / "supervision.json")
        if (
            complete.get("status") == proof.get("status") == "complete"
            and (complete.get("profile"), complete.get("requests"))
            in {("full", 6595), ("smoke", 10)}
            and proof.get("model_bytes_after_match")
        ):
            rows.append(
                {
                    "task": "gsm8k",
                    "method": method,
                    "accuracy_pct": complete["accuracy_pct"],
                    "responses": complete["requests"],
                }
            )
    return {
        "rows": rows,
        "artifacts": files + ([str(directory / "summary.json")] if root else []),
        "native_status": state.get("status"),
        "response_progress": progress,
        "gsm8k_pair": root.get("gsm8k"),
    }


def collect(directory, kind):
    if kind == "reasoning":
        return reasoning_data(directory)
    if kind == "quality":
        path = directory / "paper_state.json"
        state = read_json(path)
        fields = (
            "model",
            "method",
            "profile",
            "wiki_ppl",
            "c4_ppl",
            "avg_acc",
            "avg_zero_shot_accuracy",
            "accuracy_scope",
            "result_json",
        )
        return {
            "rows": [
                {key: result[key] for key in fields if key in result}
                for result in state.get("results", ())
            ],
            "artifacts": [
                str(directory / name)
                for name in ("paper_state.json", "summary.csv", "summary.json")
                if (directory / name).is_file()
            ],
            "native_status": state.get("status"),
            "current_case": state.get("current_case"),
        }
    if kind == "figure8":
        path = directory / "figure8.csv"
        return {
            "rows": csv_rows(path),
            "artifacts": [str(path)] if path.is_file() else [],
        }
    if kind == "figure10":
        path = directory / "figure10_checks.json"
        result = read_json(path)
        return {
            "rows": [
                {"metric": row["metric"], "computed_percent": row["recalculated"]}
                for row in result.get("checks", ())
            ],
            "artifacts": [
                str(directory / name)
                for name in ("figure10_checks.json", "figure10.csv")
                if (directory / name).is_file()
            ],
        }
    path = directory / "data/summary/model_averages.csv"
    result = read_json(directory / "validation/reference_comparison.json")
    return {
        "rows": csv_rows(path),
        "artifacts": [
            str(p) for p in (path, directory / "data/raw/results.csv") if p.is_file()
        ],
        "native_status": result.get("status"),
    }


def number(value, places=4):
    return "—" if value is None else f"{float(value):.{places}f}"


def show(report, emit=print):
    emit(f"Run {report['status']}   {report['work_dir']}")
    for job in report["jobs"]:
        emit(f"\n[{job['status']}] {job['label']}")
        data = job.get("data", {})
        rows = data.get("rows", [])
        if job["kind"] == "quality" and rows:
            emit(
                f"{'Model':<26} {'Method':<8} {'Wiki PPL':>10} {'C4 PPL':>10} {'AvgAcc %':>10}"
            )
            for r in rows:
                acc = r.get("avg_zero_shot_accuracy", r.get("avg_acc"))
                emit(
                    f"{r['model']:<26} {r['method']:<8} {number(r.get('wiki_ppl')):>10} "
                    f"{number(r.get('c4_ppl')):>10} {number(acc, 2):>10}"
                )
        elif job["kind"] == "reasoning" and rows:
            emit(f"{'Task':<18} {'Method':<9} {'Accuracy %':>11} {'Responses':>10}")
            for r in rows:
                emit(
                    f"{r['task']:<18} {r['method']:<9} {r['accuracy_pct']:>11.3f} {r['responses']:>10}"
                )
            if data["gsm8k_pair"]:
                pair = data["gsm8k_pair"]
                low, high = pair["paired_question_bootstrap_95ci_pp"]
                emit(
                    f"GSM8K paired Δ {pair['spr_minus_nvfp4_pp']:+.3f} pp "
                    f"(95% CI {low:+.3f} to {high:+.3f})"
                )
        elif job["kind"] == "figure8" and rows:
            emit(
                f"{'Design':<12} {'Area mm²':>10} {'Power mW':>10} {'TOPS/mm²':>10} {'TOPS/W':>10}"
            )
            for r in rows:
                emit(
                    f"{r['design']:<12} {number(r['area_mm2'], 6):>10} "
                    f"{number(r['dynamic_power_mw'], 3):>10} {number(r['tops_per_mm2'], 3):>10} "
                    f"{number(r['tops_per_w'], 3):>10}"
                )
        elif job["kind"] == "figure10" and rows:
            emit(f"{'Metric':<46} {'Computed %':>11}")
            for r in rows:
                emit(f"{r['metric']:<46} {r['computed_percent']:>11.3f}")
        elif job["kind"] == "sweep" and rows:
            emit(
                f"{len(rows)} bandwidth summary rows; reference check: {data['native_status']}"
            )
            emit(
                f"{'Bandwidth GB/s':>15} {'Phase':<8} {'Energy saved %':>15} {'Throughput gain %':>17}"
            )
            points = {
                (r["mode"], r["phase"], r["hbm_gbs"]): r
                for r in rows
                if r["batch"] == "16"
            }
            for bw in ("200", "6553.6", "10000"):
                for phase in ("prefill", "decode"):
                    energy = points.get(("iso_tp", phase, bw))
                    throughput = points.get(("iso_area", phase, bw))
                    if energy and throughput:
                        emit(
                            f"{bw:>15} {phase:<8} "
                            f"{number(energy['energy_saving_pct_vs_dense_mul'], 3):>15} "
                            f"{number(throughput['tps_gain_pct_vs_dense_mul'], 3):>17}"
                        )
        for variant, progress in data.get("response_progress", {}).items():
            emit(
                f"{variant}: {progress.get('responses', 0)}/{progress.get('expected', '?')} requests"
            )
        if job.get("error"):
            emit(job["error"])
        if job.get("log"):
            emit(f"Log {job['log']}")
