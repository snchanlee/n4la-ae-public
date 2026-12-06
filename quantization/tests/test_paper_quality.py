"""Coverage contracts: full means official scored documents, not placeholder means."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from n4la_ae.evaluation import COUNTS
from n4la_ae.paper_quality import collect_quality, model_profiles, plan_quality


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def config(tmp_path, model, profile="quick"):
    original = tmp_path / model / "original"
    metadata = tmp_path / model / "metadata"
    original.mkdir(parents=True)
    dump(metadata / "config.json", {"model_type": "test"})
    dump(
        original / "metadata.json", {"storage": "nvfp4_packed", "stage": "quantization"}
    )
    (original / "tensor.safetensors").write_bytes(b"test fixture; not used for CUDA")
    texts = tmp_path / "texts"
    dump(texts / "wikitext2_raw_test.json", {"texts": ["frozen test"]})
    dump(texts / "c4_validation_first_2048.json", {"texts": ["frozen test"]})
    calibration = tmp_path / "calibration.jsonl"
    calibration.write_text('{"text":"test"}\n')
    return dict(
        profile=profile,
        ppl_windows=1,
        acc_limit=4,
        python="python3",
        model_inputs={
            model: dict(
                model_dir=str(metadata),
                checkpoint=str(original),
                texts=str(texts),
                calibration=str(calibration),
            )
        },
    )


@pytest.mark.parametrize("model", list(model_profiles()))
def test_six_models_split_generation_and_evaluation_gpus(tmp_path, model):
    with patch("n4la_ae.paper_quality.verify_identity", return_value={"fixture": True}):
        p = plan_quality(config(tmp_path, model), model, "spr", tmp_path / "output")
    assert [s["name"] for s in p["stages"]] == ["generate", "evaluate"]
    assert p["stages"][0]["gpu_count"] == 1
    assert p["stages"][1]["gpu_count"] == (
        2 if "122b" in model or "120b" in model else 1
    )
    job = json.loads(p["stages"][0]["argv"][-1])
    assert job["recipe"]["recipe_metadata"]["fp8_final_reround"] is False
    assert job["recipe"]["calibration"]["hessian_sequences"] == 128


def test_full_ignores_quick_caps_and_keeps_exact_qwen36_model(tmp_path):
    model = "qwen3.6-35b-a3b"
    with patch("n4la_ae.paper_quality.verify_identity", return_value={"fixture": True}):
        p = plan_quality(
            config(tmp_path, model, "full"), model, "nvfp4", tmp_path / "out"
        )
    assert p["ppl_windows"] is None and p["acc_limit"] is None
    assert p["recipe"]["hf_repo"] == "nvidia/Qwen3.6-35B-A3B-NVFP4"
    assert len(p["stages"]) == 1


def test_rejects_adopting_archived_spr_as_original(tmp_path):
    model = "qwen3-8b"
    c = config(tmp_path, model)
    original = Path(c["model_inputs"][model]["checkpoint"])
    dump(original / "metadata.json", {"stage": "pruning", "structured": "1:4"})
    with pytest.raises(ValueError, match="original NVFP4"):
        plan_quality(c, model, "spr", tmp_path / "out")


def test_llama_cannot_be_labeled_as_paper_qwen8(tmp_path):
    c = config(tmp_path, "qwen3-8b")
    folder = Path(c["model_inputs"]["qwen3-8b"]["model_dir"])
    dump(
        folder / "config.json",
        {
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 80,
            "hidden_size": 8192,
        },
    )
    with pytest.raises(ValueError, match="Wrong paper model"):
        plan_quality(c, "qwen3-8b", "nvfp4", tmp_path / "out")


def full_evidence(tmp_path):
    out = tmp_path / "out" / "evaluate"
    dump(out / "completion.json", {"status": "complete_qualified_quality"})
    capture = {"result": {"samples": {}, "results": {}}}
    for task, count in COUNTS.items():
        capture["result"]["samples"][task] = [
            dict(doc_id=i, filter="none", acc=1) for i in range(count)
        ]
        capture["result"]["results"][task] = {"acc,none": 1.0}
    dump(out / "accuracy_capture.json", capture)
    dump(
        out / "metrics.json",
        {
            "evaluation": {
                "ppl": 4.0,
                "ppl_c4": 9.0,
                "acc": {k: 100.0 for k in COUNTS},
                "avg_acc": 100.0,
            }
        },
    )
    plan = dict(
        output=str(out.parent), model="qwen3-8b", method="nvfp4", profile="full"
    )
    return plan, out, capture


def test_full_collect_requires_complete_official_denominators(tmp_path):
    plan, out, capture = full_evidence(tmp_path)
    value = collect_quality(plan)
    assert value["accuracy_scope"] == "full" and value["document_counts"] == COUNTS
    capture["result"]["samples"]["boolq"].pop()
    dump(out / "accuracy_capture.json", capture)
    with pytest.raises(ValueError, match="Incomplete official"):
        collect_quality(plan)


def test_zero_or_missing_accuracy_placeholder_is_not_success(tmp_path):
    plan, out, _ = full_evidence(tmp_path)
    dump(
        out / "metrics.json",
        {"evaluation": {"ppl": 4.0, "ppl_c4": 9.0, "acc": {}, "avg_acc": 0.0}},
    )
    with pytest.raises(ValueError, match="mean differs"):
        collect_quality(plan)


def test_quick_result_explicitly_reports_limited_accuracy(tmp_path):
    plan, out, cap = full_evidence(tmp_path)
    plan["profile"] = "quick"
    for task in COUNTS:
        cap["result"]["samples"][task] = cap["result"]["samples"][task][:4]
    dump(out / "accuracy_capture.json", cap)
    result = collect_quality(plan)
    assert result["accuracy_scope"] == "limited"
    assert result["document_counts"] == {k: 4 for k in COUNTS}
