"""Validate local inputs and construct a reproducible execution plan."""

from .common import ROOT, read, require
from .identity import code_fingerprint


def plan(args, *, root=ROOT, source_fingerprint=code_fingerprint):
    ROOT = root
    code_fingerprint = source_fingerprint
    profiles = read(ROOT / "recipes/profiles.json")
    profile = profiles[args.model]
    method = args.method
    if "methods" in profile:
        require(method in profile["methods"], "Method not registered for this model")
    if method == "spr":
        require(args.ratio in profile["spr"], "SPR ratio not registered for this model")
    require(
        not (method == "nvfp4" and args.phase == "quantize"),
        "NVFP4 is a supplied packed baseline; use --phase evaluate or all",
    )
    needs_quant = args.phase in ("quantize", "all") and method != "nvfp4"
    needs_eval = args.phase in ("evaluate", "all") or method == "nvfp4"
    require(
        args.model_dir.is_dir(),
        "--model-dir must be an existing local HF config/tokenizer snapshot",
    )
    require((args.model_dir / "config.json").is_file(), "Model config.json missing")
    source_identity = None
    if args.model == "llama3.3-70b":
        from .large_preflight import validate_generated_checkpoint, validate_source

        source_identity = validate_source(args.model_dir)
        if method == "nvfp4" or needs_quant:
            require(
                args.checkpoint is None
                or args.checkpoint.resolve() == args.model_dir.resolve(),
                "Llama70 source must be the pinned original snapshot",
            )
        elif method == "spr" and args.checkpoint:
            validate_generated_checkpoint(args.checkpoint)
    if needs_quant and method in ("spr", "msq-a8"):
        require(
            args.calibration and args.calibration.is_file(),
            "Quantization requires local --calibration JSONL",
        )
    if needs_eval:
        require(
            args.texts and args.texts.is_dir(),
            "Evaluation requires local --texts directory",
        )
        for name in ("wikitext2_raw_test.json", "c4_validation_first_2048.json"):
            require(
                (args.texts / name).is_file(),
                "Frozen evaluation input missing: " + name,
            )
    if args.checkpoint:
        require(args.checkpoint.exists(), "Checkpoint/cache path does not exist")
    if args.checkpoint and method in ("spr", "nvfp4"):
        require(args.checkpoint.is_dir(), "Packed checkpoint must be a directory")
    require(
        not (method == "spr" and args.phase == "evaluate" and not args.checkpoint),
        "SPR evaluation requires --checkpoint",
    )
    require(
        not (
            method in ("m2xfp", "msq-a8")
            and args.phase == "evaluate"
            and not args.checkpoint
        ),
        "Baseline cache evaluation requires --checkpoint tensor.pt",
    )
    require(
        args.workers > 0 and args.batch_size > 0, "Worker/batch counts must be positive"
    )
    require(
        args.ppl_windows is None or args.ppl_windows > 0,
        "PPL window limit must be positive",
    )
    require(
        args.acc_limit is None or args.acc_limit > 0, "Accuracy limit must be positive"
    )
    recipe = profile["spr"][args.ratio] if method == "spr" else None
    steps = (
        ["baseline"]
        if method in ("m2xfp", "msq-a8")
        else (
            ["quantize", "evaluate"]
            if needs_quant and needs_eval
            else ["quantize"] if needs_quant else ["evaluate"]
        )
    )
    output = args.output.resolve()
    model = args.model_dir.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    protected = [
        model,
        *([checkpoint] if checkpoint and checkpoint.is_dir() else []),
        *([args.texts.resolve()] if args.texts else []),
    ]
    require(
        not any(
            output == x or output in x.parents or output.is_relative_to(x)
            for x in protected
        ),
        "Output must not overlap model/checkpoint/text input directories",
    )
    result = dict(
        schema_version=1,
        model=args.model,
        profile=profile,
        method=method,
        phase=args.phase,
        ratio=args.ratio,
        recipe=recipe,
        model_dir=str(model),
        checkpoint=str(checkpoint) if checkpoint else None,
        calibration=str(args.calibration.resolve()) if args.calibration else None,
        texts=str(args.texts.resolve()) if args.texts else None,
        output=str(output),
        workers=args.workers,
        batch_size=args.batch_size,
        seed=args.seed if args.seed is not None else 1234 if method == "spr" else 0,
        mmap_cache=not args.eager_cache,
        hash_memo=not args.no_hash_memo,
        allow_network=args.allow_network,
        ppl_windows=args.ppl_windows,
        accuracy=not args.skip_accuracy,
        acc_limit=args.acc_limit,
        steps=steps,
        code_fingerprint=code_fingerprint(),
        scope=profile.get(
            "scope",
            "controlled_generation_or_supplied_checkpoint_evaluation; not guaranteed historical Table-I identity",
        ),
    )
    if source_identity is not None:
        result["source_identity"] = source_identity
    return result
