"""Scientific and input-integrity postconditions checked before stage completion."""

import math
import re

from .cache_io import fingerprint_file
from .common import read, require
from .evaluation import accuracy_validation


def validate_stage(p, out, step, metrics, audit, record, artifacts):
    if step != "quantize" and p["phase"] != "quantize":
        for key in ("ppl", "ppl_c4") if step == "evaluate" else ("wiki_ppl", "c4_ppl"):
            require(math.isfinite(metrics[key]) and metrics[key] > 0, "Invalid PPL")
        if p["accuracy"]:
            audit["accuracy"] = accuracy_validation(
                out / "accuracy_harness.json", metrics, p["acc_limit"] is not None
            )
            artifacts.append(out / "accuracy_harness.json")
        journals = list((out / "eval_resume").rglob("*_ppl.json"))
        require(len(journals) == 2, "Both PPL journals required")
        for file in journals:
            j = read(file)
            require(j["next_window"] > 0, "No PPL windows processed")
            if p["ppl_windows"] is None:
                require(
                    j["next_window"] == j["total_windows"], "Incomplete PPL journal"
                )
        artifacts += journals
    if audit.get("mixers"):
        require(
            all(x["cuda_calls"] > 0 for x in audit["mixers"].values()),
            "Native CUDA Mamba route not exercised",
        )
    if step in ("quantize", "evaluate"):
        text = (out / (step + ".log")).read_text(errors="replace")
        zero = [int(x) for x in re.findall(r"(\d+) meta→zero", text)]
        require(
            zero and not any(zero),
            "Missing parameters were silently zero-filled, or native load audit missing",
        )
        audit["meta_to_zero"] = zero
    for file, entry in record["inputs"].items():
        require(
            fingerprint_file(file) == entry["fingerprint"],
            "Original input mutated during execution",
        )
