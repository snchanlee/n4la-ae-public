"""Pinned NVIDIA model identity and native-loader runtime auditing."""

import contextlib
import math
import sys
from pathlib import Path

from .cache_io import sha256_file
from .common import require

NANO_SOURCE_SHA256 = "9c831864760ab5d62787040fbd05039e6dfec4b6239d1fcc96ec635efc114734"


@contextlib.contextmanager
def llama70_native_loader(p, audit):
    from sms.utils import nvfp4_fast_load as loader

    from .large_preflight import (
        validate_model_config,
        validate_runtime_model,
        validate_source,
        verify_payloads,
    )

    source = validate_source(p["model_dir"])
    verify_payloads(
        p["model_dir"],
        memo_dir=Path(p["output"]) / ".hash_memo" if p["hash_memo"] else None,
    )
    source["payload_hashes_verified"] = True
    audit["large_source_identity"] = source
    original_config, original_model, original_tokenizer = (
        loader.AutoConfig,
        loader.AutoModelForCausalLM,
        loader.AutoTokenizer,
    )

    def expected_path(name):
        require(
            Path(name).resolve() == Path(p["model_dir"]).resolve(),
            "Llama70 loader received a different model source",
        )

    class Config:
        @staticmethod
        def from_pretrained(name, *args, **kw):
            expected_path(name)
            config = original_config.from_pretrained(
                name,
                *args,
                **{**kw, "trust_remote_code": False, "local_files_only": True},
            )
            validate_model_config(config.to_dict())
            return config

    class Model:
        @staticmethod
        def from_config(config, *args, **kw):
            validate_model_config(config.to_dict())
            model = original_model.from_config(
                config, *args, **{**kw, "trust_remote_code": False}
            )
            audit.update(validate_runtime_model(model))
            module = sys.modules[type(model).__module__]
            audit["model_implementation_sha256"] = sha256_file(module.__file__)
            return model

    class Tokenizer:
        @staticmethod
        def from_pretrained(name, *args, **kw):
            expected_path(name)
            tokenizer = original_tokenizer.from_pretrained(
                name,
                *args,
                **{**kw, "trust_remote_code": False, "local_files_only": True},
            )
            require(len(tokenizer) == 128256, "Llama70 tokenizer size differs")
            return tokenizer

    loader.AutoConfig, loader.AutoModelForCausalLM, loader.AutoTokenizer = (
        Config,
        Model,
        Tokenizer,
    )
    try:
        yield
    finally:
        loader.AutoConfig, loader.AutoModelForCausalLM, loader.AutoTokenizer = (
            original_config,
            original_model,
            original_tokenizer,
        )


def verify_nano_source(model, *, expected_sha256=None):
    """Require the pinned NVIDIA implementation before evaluating a Nano model."""
    if expected_sha256 is None:
        expected_sha256 = NANO_SOURCE_SHA256
    require(
        type(model).__name__ == "NemotronHForCausalLM"
        and type(model).__module__.startswith("transformers_modules."),
        "Expected original NVIDIA remote model, not native HF replacement",
    )
    module = sys.modules[type(model).__module__]
    require(
        sha256_file(module.__file__) == expected_sha256,
        "NVIDIA source revision bytes differ from recorded model",
    )
    return expected_sha256


@contextlib.contextmanager
def native_loader(p, audit):
    if p["model"] == "llama3.3-70b":
        with llama70_native_loader(p, audit):
            yield
        return
    if p["model"] != "nano9b":
        yield
        return
    from sms.utils import nvfp4_fast_load as loader

    original_config, original_model, original_tokenizer = (
        loader.AutoConfig,
        loader.AutoModelForCausalLM,
        loader.AutoTokenizer,
    )
    revision = p["profile"]["code_revision"]

    def inspect_model(model):
        expected = verify_nano_source(model)
        mixers = {}
        for name, m in model.named_modules():
            if type(m).__name__ == "NemotronHMamba2Mixer":
                require(
                    float(m.time_step_limit[0]) == 0
                    and math.isinf(float(m.time_step_limit[1])),
                    "Mamba time-step floor must be zero",
                )
                mixers[name] = dict(cuda_calls=0, torch_calls=0)
                for route, key in [
                    ("cuda_kernels_forward", "cuda_calls"),
                    ("torch_forward", "torch_calls"),
                ]:
                    fn = getattr(m, route, None)
                    if callable(fn):

                        def counted(*a, _fn=fn, _name=name, _key=key, **kw):
                            mixers[_name][_key] += 1
                            return _fn(*a, **kw)

                        setattr(m, route, counted)
        require(len(mixers) == 27, "Expected all 27 Nano Mamba mixers")
        audit.update(
            model_class=type(model).__module__ + "." + type(model).__name__,
            mixers=mixers,
            remote_code_sha256=expected,
        )
        return model

    class Config:
        @staticmethod
        def from_pretrained(name, *args, **kw):
            return original_config.from_pretrained(
                name,
                *args,
                **{**kw, "trust_remote_code": True, "code_revision": revision},
            )

    class Model:
        @staticmethod
        def from_config(config, *args, **kw):
            return inspect_model(
                original_model.from_config(
                    config,
                    *args,
                    **{**kw, "trust_remote_code": True, "code_revision": revision},
                )
            )

    loader.AutoConfig, loader.AutoModelForCausalLM = Config, Model
    try:
        yield
    finally:
        loader.AutoConfig, loader.AutoModelForCausalLM, loader.AutoTokenizer = (
            original_config,
            original_model,
            original_tokenizer,
        )
