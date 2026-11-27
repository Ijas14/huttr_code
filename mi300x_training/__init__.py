"""Standalone MI300X high-throughput training package (zero T4 script coupling)."""

from mi300x_training.model_mi300x import (
    MAX_STATIC15_C2_BYTES,
    BatchedMuon,
    MI300XOptimizers,
    batched_ns5_step,
    build_mi300x_transformer,
    calibrate_qat_scales,
    compute_stage1_liger_loss,
    compute_stage1_loss,
    configure_mi300x_env,
    export_static15_weights,
    load_checkpoint_into_model,
    make_mi300x_optimizers,
    patch_mi300x_sdpa,
    patch_quantize_function_fp32_scales,
    slice_vocab_pad_state,
)

__all__ = [
    "MAX_STATIC15_C2_BYTES",
    "BatchedMuon",
    "MI300XOptimizers",
    "batched_ns5_step",
    "build_mi300x_transformer",
    "calibrate_qat_scales",
    "compute_stage1_liger_loss",
    "compute_stage1_loss",
    "configure_mi300x_env",
    "export_static15_weights",
    "load_checkpoint_into_model",
    "make_mi300x_optimizers",
    "patch_mi300x_sdpa",
    "patch_quantize_function_fp32_scales",
    "slice_vocab_pad_state",
]
