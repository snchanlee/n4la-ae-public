"""Shared utilities — re-exports from submodules for backward compatibility."""

# FP4 constants & quantization
from .fp4 import (
    FP4V, FP4M, FP4C, M0F, BLOCK_SIZE,
    HAD16, hadamard_matrix, hadamard_condition_hessian,
    gm, get_linear_names,
    qn_chunked, qn_nearest_vals,
    count_categories, compute_shift_pct, compute_energy_pct,
    fp4_nearest, fp4_quantize_ste, fp4_quantize_with_scale,
    count_fp4_categories,
    block_hmul, block_hmse,
)
from .nvfp4 import (
    FP8_SCALE_DTYPE, PACKED_STORAGE,
    linear_weight_keys,
    is_packed_meta,
    pack_fp4_weight,
    dequantize_packed_fp4_weight,
    dequantize_packed_state_dict,
    state_dict_has_packed_weights,
)
from .nvfp4_runtime import (
    NVFP4Linear,
    native_nvfp4_available,
    packed_module_names_from_state_dict,
    replace_packed_linears,
)

# Evaluation task list. piqa (physical commonsense) and boolq (reading
# comprehension) extend the baseline four-task suite for more coverage.
TASKS = ["arc_easy", "arc_challenge", "hellaswag", "winogrande", "piqa", "boolq"]

# Collectors
from .collectors import (
    HessianCollector, BlockHessianCollector,
    ActivationCollector, InputSampleCollector,
)

# I/O
from .io import (
    checkpoint_name,
    list_checkpoint_tensor_keys,
    list_checkpoint_weight_keys,
    load_checkpoint,
    load_raw_checkpoint,
    load_raw_state_dict,
    load_state_dict,
    read_checkpoint_metadata,
    resolve_checkpoint_dir,
    save_state_dict,
)

# Model & GPU
from .model import (
    load_model_and_tokenizer, load_calib_and_eval_texts, load_c4_eval_texts,
    load_native_packed_model_and_tokenizer, load_local_packed_model_and_tokenizer,
    load_local_packed_checkpoint_model_and_tokenizer,
    CALIB_SOURCE_CHOICES,
    get_model_input_device,
    free_model, flush_gpu_memory,
    find_transformer_blocks,
    collect_activations, collect_input_samples,
)
