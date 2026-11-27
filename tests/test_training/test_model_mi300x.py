"""TDD tests for Task 1: Standalone MI300X model builder, SDPA fastpath, BatchedMuon, QAT fp32 scales, and FX2TFWC2 export."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _reference_ns5_fp32(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Explicit standalone FP32 Newton-Schulz5 reference."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.to(torch.float32)
    x = x / (x.norm() + eps)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x


def test_zero_t4_coupling() -> None:
    """mi300x_training must never import training.model_t4, vram_dataset, muon_t4, or train_t4."""
    pkg_dir = REPO_ROOT / "mi300x_training"
    assert pkg_dir.is_dir(), f"Missing package directory {pkg_dir}"
    forbidden = {"model_t4", "vram_dataset", "muon_t4", "train_t4"}

    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = set(alias.name.split("."))
                    assert parts.isdisjoint(forbidden), f"{py_file.name} imports forbidden {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod_parts = set((node.module or "").split("."))
                assert mod_parts.isdisjoint(forbidden), f"{py_file.name} imports from forbidden {node.module}"
                for alias in node.names:
                    assert alias.name not in forbidden, f"{py_file.name} imports forbidden {alias.name}"


def test_configure_mi300x_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from mi300x_training.model_mi300x import configure_mi300x_env

    monkeypatch.delenv("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", raising=False)
    info = configure_mi300x_env()
    assert isinstance(info, dict)
    assert "cuda_available" in info
    assert "device_name" in info
    assert "torch_version" in info
    assert os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") == "1"


def test_patch_mi300x_sdpa_fastpath_and_fallback() -> None:
    import pysrc.attention_function as af
    from mi300x_training.model_mi300x import patch_mi300x_sdpa

    torch.manual_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b, h, d = 1, 3, 64

    q_short = torch.randn(b, 32, h, d, device=device, dtype=torch.float32)
    k_short = torch.randn(b, 32, h, d, device=device, dtype=torch.float32)
    v_short = torch.randn(b, 32, h, d, device=device, dtype=torch.float32)

    args_causal = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_short,
        keys=k_short,
        values=v_short,
        cumulative_sequence_lengths=None,
        max_variable_sequence_length=None,
        window_size=1024,
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )
    ref_causal = af.sdpa_attention_function(args_causal)

    args_window = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_short,
        keys=k_short,
        values=v_short,
        cumulative_sequence_lengths=None,
        max_variable_sequence_length=None,
        window_size=8,
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )
    ref_window = af.sdpa_attention_function(args_window)

    # T=1024 (mask-free), T=1025 (masked fallback), cu_seqlens (masked), Tensor window_size (fallback)
    q_1024 = torch.randn(1, 1024, h, d, device=device, dtype=torch.float32)
    k_1024 = torch.randn(1, 1024, h, d, device=device, dtype=torch.float32)
    v_1024 = torch.randn(1, 1024, h, d, device=device, dtype=torch.float32)
    args_1024 = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_1024,
        keys=k_1024,
        values=v_1024,
        cumulative_sequence_lengths=None,
        max_variable_sequence_length=None,
        window_size=1024,
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )
    q_1025 = torch.randn(1, 1025, h, d, device=device, dtype=torch.float32)
    k_1025 = torch.randn(1, 1025, h, d, device=device, dtype=torch.float32)
    v_1025 = torch.randn(1, 1025, h, d, device=device, dtype=torch.float32)
    args_1025 = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_1025,
        keys=k_1025,
        values=v_1025,
        cumulative_sequence_lengths=None,
        max_variable_sequence_length=None,
        window_size=1024,
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )
    args_cu = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_short,
        keys=k_short,
        values=v_short,
        cumulative_sequence_lengths=torch.tensor([[0, 16, 32]], device=device, dtype=torch.int32),
        max_variable_sequence_length=16,
        window_size=1024,
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )
    args_tensor_ws = af.AttentionFunctionArguments(
        implementation="sdpa",
        queries=q_short,
        keys=k_short,
        values=v_short,
        cumulative_sequence_lengths=None,
        max_variable_sequence_length=None,
        window_size=torch.tensor(2048, device=device, dtype=torch.int32),
        scale=None,
        dropout=0.0,
        flex_attention_block_mask=None,
    )

    patch_mi300x_sdpa(backend="math")

    recorded: list[tuple[object, bool]] = []
    orig_sdpa = F.scaled_dot_product_attention

    def spy_sdpa(*args, **kwargs):
        recorded.append((kwargs.get("attn_mask"), kwargs.get("is_causal")))
        return orig_sdpa(*args, **kwargs)

    with patch("pysrc.attention_function.scaled_dot_product_attention", side_effect=spy_sdpa):
        fast_out = af.sdpa_attention_function(args_causal)
        win_out = af.sdpa_attention_function(args_window)
        _ = af.sdpa_attention_function(args_1024)
        _ = af.sdpa_attention_function(args_1025)
        _ = af.sdpa_attention_function(args_cu)
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("must not call .item() on Tensor ws")):
            _ = af.sdpa_attention_function(args_tensor_ws)

    assert recorded[0] == (None, True), f"Expected (None, True) for T<=window_size, got {recorded[0]}"
    assert recorded[1][0] is not None and recorded[1][1] is False
    assert recorded[2] == (None, True), f"Expected (None, True) for T=1024, got {recorded[2]}"
    assert recorded[3][0] is not None and recorded[3][1] is False, f"Expected masked fallback for T=1025, got {recorded[3]}"
    assert recorded[4][0] is not None and recorded[4][1] is False, f"Expected masked fallback for cu_seqlens, got {recorded[4]}"
    assert recorded[5][0] is not None and recorded[5][1] is False, f"Expected fallback for Tensor ws, got {recorded[5]}"
    assert (fast_out - ref_causal).abs().max().item() < 1e-5
    assert (win_out - ref_window).abs().max().item() < 1e-5
    patch_mi300x_sdpa(backend="auto")


def test_build_mi300x_transformer_6m_config_and_require_fla(monkeypatch: pytest.MonkeyPatch) -> None:
    import pysrc.model as pysrc_model
    from mi300x_training.model_mi300x import build_mi300x_transformer, load_checkpoint_into_model

    with monkeypatch.context() as m:
        m.setitem(sys.modules, "fla", None)
        m.setattr(pysrc_model, "chunk_kda", None)
        with pytest.raises(RuntimeError):
            build_mi300x_transformer(
                quantize=False,
                activation_dtype=torch.bfloat16,
                attention_dtype=torch.bfloat16,
                require_fla=True,
            )

    with pytest.raises(ValueError):
        build_mi300x_transformer(quantize=True, vocab_pad=256, require_fla=False)

    with pytest.raises(ValueError):
        build_mi300x_transformer(quantize=False, vocab_pad=210, require_fla=False)

    model = build_mi300x_transformer(
        quantize=False,
        activation_dtype=torch.bfloat16,
        attention_dtype=torch.bfloat16,
        logit_dtype=torch.float32,
        vocab_pad=205,
        require_fla=False,
    )
    cfg = model.cfg
    assert cfg.vocabulary_size == 205
    assert cfg.n_layers == 12
    assert cfg.d_model == 192
    assert cfg.d_mlp == 768
    assert cfg.activation_function == "relu_squared"
    assert cfg.logit_softcap == 15.0
    assert cfg.logit_dtype == torch.float32
    assert cfg.kimi_linear == [True, True, True, False] * 3
    assert cfg.window_size == 1024
    assert cfg.prior_embedding is True
    assert cfg.query_key_norm is True
    assert cfg.query_key_norm_gain is False
    assert cfg.prior_embedding_connections is False
    assert cfg.gradient_checkpointing is False

    ckpt_path = REPO_ROOT / "models" / "6m.tch"
    if ckpt_path.is_file():
        load_checkpoint_into_model(model, str(ckpt_path), strict=True)


def test_batched_muon_ns5_parity_and_param_grouping() -> None:
    from pysrc.quantization import Quantize
    from mi300x_training.model_mi300x import (
        BatchedMuon,
        batched_ns5_step,
        build_mi300x_transformer,
        make_mi300x_optimizers,
    )

    torch.manual_seed(0)
    shapes = [(192, 192), (768, 192), (192, 768), (64, 192)]
    tensors = [torch.randn(s, dtype=torch.float32) for s in shapes for _ in range(2)]
    batched_outs = batched_ns5_step(tensors)
    assert len(batched_outs) == len(tensors)
    for t, out in zip(tensors, batched_outs, strict=True):
        ref = _reference_ns5_fp32(t)
        assert out.dtype == torch.float32
        max_diff = (out - ref).abs().max().item()
        assert max_diff < 1e-5, f"shape={tuple(t.shape)} max_diff={max_diff}"

    model = build_mi300x_transformer(
        quantize=True,
        activation_dtype=torch.bfloat16,
        attention_dtype=torch.bfloat16,
        require_fla=False,
    )
    opts = make_mi300x_optimizers(model)
    assert isinstance(opts.second_order, BatchedMuon)

    muon_ids = {id(p) for g in opts.second_order.param_groups for p in g["params"]}
    adamw_ids = {id(p) for g in opts.adamw.param_groups for p in g["params"]}
    all_ids = {id(p) for p in model.parameters()}

    assert muon_ids.isdisjoint(adamw_ids)
    assert muon_ids | adamw_ids == all_ids

    # Verify BatchedMuon.step() parity vs pysrc.optimizer.Muon (weight_decay, momentum, match_rms_adamw)
    import pysrc.optimizer as pysrc_opt

    torch.manual_seed(7)
    p_ref = [torch.nn.Parameter(torch.randn(s, dtype=torch.float32)) for s in shapes]
    p_bat = [torch.nn.Parameter(p.detach().clone()) for p in p_ref]
    opt_ref = pysrc_opt.Muon(p_ref, lr=1e-3, momentum=0.95, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    opt_bat = BatchedMuon(p_bat, lr=1e-3, momentum=0.95, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    for step_i in range(2):
        for pr, pb in zip(p_ref, p_bat, strict=True):
            g = torch.randn_like(pr)
            pr.grad = g.clone()
            pb.grad = g.clone()
        opt_ref.step()
        opt_bat.step()
    for pr, pb in zip(p_ref, p_bat, strict=True):
        # pysrc.optimizer.Muon uses bf16 NS5 when CUDA is available, while BatchedMuon uses fp32 NS5
        assert (pr - pb).abs().max().item() < 1e-4

    opts.set_lr_multiplier(0.5)
    assert all(g["lr"] == pytest.approx(0.5 * opts.base_muon_lr) for g in opts.second_order.param_groups)
    assert all(g["lr"] == pytest.approx(0.5 * opts.base_adamw_lr) for g in opts.adamw.param_groups)

    # All Quantize.scale parameters must be in AdamW with weight_decay == 0.0
    scale_ids = {id(m.scale) for m in model.modules() if isinstance(m, Quantize)}
    assert scale_ids <= adamw_ids
    for g in opts.adamw.param_groups:
        for p in g["params"]:
            if id(p) in scale_ids:
                assert g["weight_decay"] == 0.0


def test_qat_bf16_fp32_scale_and_grad_protection() -> None:
    from pysrc.quantization import Quantize, QuantizeFunction
    from mi300x_training.model_mi300x import build_mi300x_transformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mi300x_transformer(
        quantize=True,
        activation_dtype=torch.bfloat16,
        attention_dtype=torch.bfloat16,
        logit_dtype=torch.float32,
        require_fla=False,
    ).to(device)

    # Initialize scales to non-zero fp32 values
    for mod in model.modules():
        if isinstance(mod, Quantize):
            assert mod.scale.dtype == torch.float32
            with torch.no_grad():
                mod.scale.fill_(0.05)

    # Verify 0-ULP torch.equal parity on return_ints=True
    w = torch.randn(16, 64, dtype=torch.float32, device=device)
    s = torch.full((16,), 0.05, dtype=torch.float32, device=device)
    q = next(m for m in model.modules() if isinstance(m, Quantize) and not m.batched).quant
    q_with_bs = type(q)(
        buckets=q.buckets,
        block_size=64,
        scale_dtype=q.scale_dtype,
        arithmetic_dtype=q.arithmetic_dtype,
        scale_init=q.scale_init,
        epsilon=q.epsilon,
    )
    ints_a = QuantizeFunction.apply(w.view(1, 16, 64), s, q_with_bs, True)
    ints_b = (w / s.to(torch.bfloat16).to(torch.float32).unsqueeze(-1)).round().clamp(-7, 7).to(torch.int64).view(1, 16, 64)
    assert torch.equal(ints_a, ints_b)

    # Verify grad_flat_scale preserves full float32 mantissa precision (not bf16-truncated) under bf16 QAT
    x_bf16 = torch.randn(1, 16, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    s_fp32 = torch.full((16,), 0.12345679, dtype=torch.float32, device=device, requires_grad=True)
    y_bf16 = QuantizeFunction.apply(x_bf16, s_fp32, q_with_bs, False)
    assert y_bf16.dtype == torch.bfloat16
    g_out = torch.randn_like(y_bf16)
    y_bf16.backward(g_out)
    assert s_fp32.grad is not None and s_fp32.grad.dtype == torch.float32
    s_grad_bf16_roundtrip = s_fp32.grad.to(torch.bfloat16).to(torch.float32)
    assert not torch.equal(s_fp32.grad, s_grad_bf16_roundtrip), (
        "grad_flat_scale was truncated to bf16 precision!"
    )

    # Forward + backward in bf16 QAT: scale and scale.grad must stay float32
    model.train()
    tokens = torch.randint(0, 205, (1, 16), device=device, dtype=torch.int64)
    priors = torch.full((1, 16, 205), 1.0 / 205.0, device=device, dtype=torch.bfloat16)
    loss_mask = torch.ones((1, 16), device=device, dtype=torch.bool)

    loss = model(
        input_tokens=tokens,
        priors=priors,
        loss_mask=loss_mask,
        output_tokens=tokens,
        cumulative_sequence_lengths=None,
    ) / loss_mask.sum()
    assert torch.isfinite(loss).all()
    loss.backward()

    checked = 0
    for name, mod in model.named_modules():
        if isinstance(mod, Quantize):
            assert mod.scale.dtype == torch.float32, f"{name}.scale dtype {mod.scale.dtype}"
            if mod.scale.grad is not None:
                assert mod.scale.grad.dtype == torch.float32, (
                    f"{name}.scale.grad dtype {mod.scale.grad.dtype} != float32"
                )
                assert torch.isfinite(mod.scale.grad).all()
                checked += 1
    assert checked > 0


def test_stage1_vocab_pad_inf_mask_parity_and_slice() -> None:
    from mi300x_training.model_mi300x import (
        build_mi300x_transformer,
        compute_stage1_loss,
        load_checkpoint_into_model,
        make_mi300x_optimizers,
        slice_vocab_pad_state,
    )

    torch.manual_seed(4)
    logits_205 = torch.randn(2, 16, 205, dtype=torch.float32, requires_grad=True)
    logits_256_base = torch.cat(
        [logits_205.detach().clone(), torch.randn(2, 16, 51, dtype=torch.float32) * 10.0], dim=-1
    ).requires_grad_(True)
    targets = torch.randint(0, 205, (2, 16), dtype=torch.int64)
    mask = torch.ones((2, 16), dtype=torch.bool)
    mask[:, :4] = False

    loss_205 = compute_stage1_loss(logits_205, targets, mask, vocab_size=205)
    loss_256 = compute_stage1_loss(logits_256_base, targets, mask, vocab_size=205)
    assert torch.allclose(loss_205, loss_256, atol=1e-5, rtol=1e-5)
    loss_205.backward()
    loss_256.backward()
    assert logits_256_base.grad is not None and logits_205.grad is not None
    assert torch.equal(logits_256_base.grad[..., 205:], torch.zeros_like(logits_256_base.grad[..., 205:]))
    assert torch.allclose(logits_256_base.grad[..., :205], logits_205.grad, atol=1e-5, rtol=1e-5)

    # Test load with vocab_pad=256 and slicing state + AdamW moments back to 205 with distinct values
    model_256 = build_mi300x_transformer(
        quantize=False,
        activation_dtype=torch.float32,
        attention_dtype=torch.float32,
        vocab_pad=256,
        require_fla=False,
    )
    ckpt_path = REPO_ROOT / "models" / "6m.tch"
    if ckpt_path.is_file():
        load_checkpoint_into_model(model_256, str(ckpt_path), strict=True)

    opts = make_mi300x_optimizers(model_256)
    for val, p in zip(
        (1.0, 2.0, 3.0),
        (model_256.embedding.weight, model_256.prior_embedding.weight, model_256.unembedding.weight),
        strict=True,
    ):
        opts.adamw.state[p]["exp_avg"] = torch.full_like(p, val)
        opts.adamw.state[p]["exp_avg_sq"] = torch.full_like(p, val * 10.0)

    sliced_sd, sliced_opt = slice_vocab_pad_state(
        model_256.state_dict(),
        adamw_optimizer=opts.adamw,
        model=model_256,
        vocab_size=205,
    )
    assert sliced_sd["embedding.weight"].shape == (205, 192)
    assert sliced_sd["prior_embedding.weight"].shape == (192, 205)
    assert sliced_sd["unembedding.weight"].shape == (205, 192)
    assert sliced_opt["embedding.weight"]["exp_avg"].shape == (205, 192)
    assert sliced_opt["prior_embedding.weight"]["exp_avg"].shape == (192, 205)
    assert sliced_opt["unembedding.weight"]["exp_avg"].shape == (205, 192)
    assert torch.equal(sliced_opt["embedding.weight"]["exp_avg"], torch.full((205, 192), 1.0))
    assert torch.equal(sliced_opt["prior_embedding.weight"]["exp_avg"], torch.full((192, 205), 2.0))
    assert torch.equal(sliced_opt["unembedding.weight"]["exp_avg"], torch.full((205, 192), 3.0))


def test_calibrate_qat_scales() -> None:
    from pysrc.quantization import Quantize
    from mi300x_training.model_mi300x import build_mi300x_transformer, calibrate_qat_scales

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mi300x_transformer(
        quantize=True,
        activation_dtype=torch.bfloat16,
        attention_dtype=torch.bfloat16,
        require_fla=False,
    ).to(device)

    def batches():
        while True:
            tok = torch.randint(0, 205, (1, 16), device=device, dtype=torch.int64)
            pri = torch.full((1, 16, 205), 1.0 / 205.0, device=device, dtype=torch.bfloat16)
            msk = torch.ones((1, 16), device=device, dtype=torch.bool)
            yield tok, tok, msk, pri

    calibrate_qat_scales(model, batches(), activation_steps=3, device=device)
    for name, mod in model.named_modules():
        if isinstance(mod, Quantize):
            assert torch.isfinite(mod.scale).all(), f"Non-finite scale in {name}"
            assert (mod.scale.abs() > 0).all(), f"Zero scale in {name}"


def test_stage1_liger_loss_restrictions() -> None:
    from mi300x_training.model_mi300x import build_mi300x_transformer, compute_stage1_liger_loss

    model_qat = build_mi300x_transformer(quantize=True, vocab_pad=205, require_fla=False)
    act = torch.randn(2, 8, 192, dtype=torch.bfloat16)
    tok = torch.randint(0, 205, (2, 8), dtype=torch.int64)
    msk = torch.ones((2, 8), dtype=torch.bool)
    with pytest.raises(ValueError):
        compute_stage1_liger_loss(model_qat, act, tok, msk, vocab_size=205)

    model_pad = build_mi300x_transformer(quantize=False, vocab_pad=256, require_fla=False)
    with pytest.raises(ValueError):
        compute_stage1_liger_loss(model_pad, act, tok, msk, vocab_size=205)


def test_export_static15_weights_fx2tfwc2(tmp_path: Path) -> None:
    from pysrc.weights_compress import MAGIC_V2
    from mi300x_training.model_mi300x import export_static15_weights

    ckpt_q4 = REPO_ROOT / "models" / "6m-q4-fp32.tch"
    if not ckpt_q4.is_file():
        pytest.skip("Missing models/6m-q4-fp32.tch")

    out_bin = tmp_path / "weights.bin"
    out_c2 = tmp_path / "static15_weights_tierb.bin"
    c2_size = export_static15_weights(str(ckpt_q4), str(out_bin), str(out_c2), device="cpu")
    data = out_c2.read_bytes()
    assert data[:8] == MAGIC_V2
    assert c2_size == len(data) <= 2_940_000


def test_bench_build_sweep_grid_filtering() -> None:
    from mi300x_training.bench_mi300x import build_sweep_grid

    grid = build_sweep_grid(preset="full")
    assert len(grid) > 0
    assert len(grid) == len(set(grid)), "build_sweep_grid returned duplicate configs"
    losses_present = {c.stage1_loss for c in grid}
    assert {"ce_205", "ce_208", "ce_256", "liger_205"} <= losses_present

    quick_grid = build_sweep_grid(preset="quick")
    assert 0 < len(quick_grid) < len(grid)
    assert len(quick_grid) == len(set(quick_grid))

    for cfg in grid:
        if cfg.mode.startswith("qat_"):
            assert cfg.vocab_pad == 205, f"QAT must only use vocab_pad=205, got {cfg}"
            assert cfg.stage1_loss == "ce_205", f"QAT must only use ce_205, got {cfg}"
            assert cfg.compile_mode == "off", f"QAT must only use compile_mode='off', got {cfg}"
        if cfg.stage1_loss == "liger_205":
            assert cfg.mode == "stage1_bf16", f"liger_205 must only use stage1_bf16, got {cfg}"
            assert cfg.vocab_pad == 205, f"liger_205 must only use vocab_pad=205, got {cfg}"


def test_make_mi300x_optimizers_cpu_even_when_cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    from mi300x_training.model_mi300x import build_mi300x_transformer, make_mi300x_optimizers

    model = build_mi300x_transformer(
        quantize=False,
        activation_dtype=torch.bfloat16,
        attention_dtype=torch.bfloat16,
        require_fla=False,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    opts = make_mi300x_optimizers(model)
    assert opts.adamw.defaults["fused"] is False
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opts.step()


def test_bench_oom_and_error_isolation(tmp_path: Path) -> None:
    import json
    import mi300x_training.model_mi300x as model_mod
    from mi300x_training.bench_mi300x import BenchConfig, run_benchmark_sweep

    cfg_oom = BenchConfig("stage1_bf16", 1, 16, "off", "math", "ce_205", 205, "batched_muon")
    cfg_err = BenchConfig("stage1_bf16", 1, 16, "off", "math", "ce_256", 256, "batched_muon")
    cfg_nan = BenchConfig("stage1_bf16", 1, 16, "off", "math", "liger_205", 205, "batched_muon")
    cfg_ok = BenchConfig("stage1_bf16", 1, 16, "off", "math", "ce_208", 208, "batched_muon")

    call_count = 0

    def fake_build(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        if call_count == 2:
            raise RuntimeError("kernel launch failed")
        from mi300x_training.model_mi300x import build_mi300x_transformer

        return build_mi300x_transformer(*args, **kwargs)

    def fake_liger(*args, **kwargs):
        return torch.tensor(float("nan"), dtype=torch.float32, requires_grad=True)

    with (
        patch("mi300x_training.bench_mi300x.build_mi300x_transformer", side_effect=fake_build),
        patch("mi300x_training.bench_mi300x.compute_stage1_liger_loss", side_effect=fake_liger),
    ):
        results = run_benchmark_sweep(
            [cfg_oom, cfg_err, cfg_nan, cfg_ok],
            steps=1,
            warmup=1,
            device="cpu",
            require_fla=False,
        )

    assert model_mod._sdpa_backend == "auto"
    assert len(results) == 4
    by_loss = {r["stage1_loss"]: r for r in results}
    assert by_loss["ce_205"]["status"] == "OOM" and by_loss["ce_205"]["min_per_epoch"] is None
    assert by_loss["ce_256"]["status"] == "ERR" and by_loss["ce_256"]["min_per_epoch"] is None
    assert by_loss["liger_205"]["status"] == "NAN" and by_loss["liger_205"]["min_per_epoch"] is None
    assert by_loss["ce_208"]["status"] == "OK" and by_loss["ce_208"]["tok_s"] > 0.0

    # Strict valid JSON check (no NaN / Infinity)
    dumped = json.dumps(results, allow_nan=False)
    assert "Infinity" not in dumped and "NaN" not in dumped


def test_bench_modes_compile_and_helpers() -> None:
    from mi300x_training.bench_mi300x import (
        BenchConfig,
        bench_ufp8_unpack,
        benchmark_single_config,
        build_recommendations,
        format_leaderboard,
        probe_liger_ce_parity,
    )

    # 1. ce_208, qat_bf16, adamw
    r_208 = benchmark_single_config(
        BenchConfig("stage1_bf16", 1, 16, "off", "math", "ce_208", 208, "adamw"),
        steps=1,
        warmup=1,
        device="cpu",
        require_fla=False,
    )
    assert r_208["status"] == "OK" and r_208["tok_s"] > 0.0

    r_qat = benchmark_single_config(
        BenchConfig("qat_bf16", 1, 16, "off", "math", "ce_205", 205, "batched_muon"),
        steps=1,
        warmup=1,
        device="cpu",
        require_fla=False,
    )
    assert r_qat["status"] == "OK" and r_qat["tok_s"] > 0.0

    # 2. torch.compile invoked for ce_208 when compile_mode != "off" and dynamo reset called
    compile_calls: list[str] = []

    def fake_compile(fn, mode=None, **kwargs):
        compile_calls.append(str(mode))
        return fn

    with (
        patch("torch.compile", side_effect=fake_compile),
        patch("torch._dynamo.reset") as mock_dynamo_reset,
    ):
        r_comp = benchmark_single_config(
            BenchConfig("stage1_bf16", 1, 16, "default", "math", "ce_208", 208, "batched_muon"),
            steps=1,
            warmup=1,
            device="cpu",
            require_fla=False,
        )
    assert r_comp["status"] == "OK"
    assert compile_calls == ["default"]
    mock_dynamo_reset.assert_called_once()

    # 3. build_recommendations order-independence & all-failed
    unsorted = [
        {"mode": "stage1_bf16", "batch_size": 1, "seq_len": 16, "compile_mode": "off", "sdpa_backend": "math", "stage1_loss": "ce_205", "optimizer": "adamw", "status": "OK", "tok_s": 100.0, "min_per_epoch": 74085.0, "peak_vram_gb": 0.0},
        {"mode": "stage1_bf16", "batch_size": 2, "seq_len": 16, "compile_mode": "off", "sdpa_backend": "math", "stage1_loss": "ce_208", "optimizer": "batched_muon", "status": "OK", "tok_s": 500.0, "min_per_epoch": 14817.0, "peak_vram_gb": 0.0},
        {"mode": "qat_bf16", "batch_size": 1, "seq_len": 16, "compile_mode": "off", "sdpa_backend": "math", "stage1_loss": "ce_205", "optimizer": "batched_muon", "status": "OK", "tok_s": 250.0, "min_per_epoch": 29634.0, "peak_vram_gb": 0.0},
    ]
    rec = build_recommendations(unsorted)
    assert rec["stage1"]["config"]["tok_s"] == 500.0
    assert rec["qat"]["config"]["tok_s"] == 250.0

    all_fail = [{**unsorted[0], "status": "OOM", "tok_s": 0.0, "min_per_epoch": None}]
    rec_fail = build_recommendations(all_fail)
    assert rec_fail["stage1"]["config"] is None and rec_fail["stage1"]["cli_flags"] is None
    assert rec_fail["qat"]["config"] is None and rec_fail["qat"]["cli_flags"] is None

    # 4. format_leaderboard handles None min_per_epoch cleanly
    lb = format_leaderboard(all_fail + unsorted)
    assert "OOM" in lb and "N/A" in lb

    # 5. bench_ufp8_unpack
    ufp8 = bench_ufp8_unpack(batch_size=2, seq_len=16, steps=1, warmup=1, device="cpu")
    assert ufp8["tok_s"] > 0.0

    # 6. probe_liger_ce_parity error path when liger_kernel is mocked to exist on cpu/cuda
    with (
        patch.dict(sys.modules, {"liger_kernel": object()}),
        patch("mi300x_training.bench_mi300x.torch.device", return_value=torch.device("cuda")),
        patch("mi300x_training.bench_mi300x.build_mi300x_transformer", side_effect=RuntimeError("mock liger fail")),
    ):
        lig_err = probe_liger_ce_parity(device="cuda")
    assert lig_err["status"] == "error" and lig_err["parity_ok"] is False


def test_bench_cli_dry_run_and_cpu_smoke(tmp_path: Path) -> None:
    import json
    import subprocess

    py = sys.executable
    dry = subprocess.run(
        [
            py,
            "-m",
            "mi300x_training.bench_mi300x",
            "--dry-run",
            "--no-require-fla",
            "--device",
            "cpu",
            "--batch-sizes",
            "2",
            "--seq-lens",
            "16",
            "--modes",
            "stage1_bf16",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, f"dry-run failed: {dry.stderr}"

    out_json = tmp_path / "bench_smoke.json"
    smoke = subprocess.run(
        [
            py,
            "-m",
            "mi300x_training.bench_mi300x",
            "--no-require-fla",
            "--device",
            "cpu",
            "--batch-sizes",
            "1",
            "--seq-lens",
            "16",
            "--compile-modes",
            "off",
            "--sdpa-backends",
            "math",
            "--modes",
            "stage1_bf16",
            "--stage1-losses",
            "ce_205",
            "--optimizers",
            "batched_muon",
            "--steps",
            "1",
            "--warmup",
            "1",
            "--out-json",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert smoke.returncode == 0, f"CPU smoke run failed: {smoke.stderr}\n{smoke.stdout}"
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "preflight" in payload
    assert "ufp8_unpack" in payload
    assert "results" in payload and len(payload["results"]) == 1
    assert "recommendations" in payload

    row = payload["results"][0]
    assert row["status"] == "OK"
    assert row["tok_s"] > 0.0
    assert row["min_per_epoch"] == pytest.approx(444_510_200 / row["tok_s"] / 60.0, rel=1e-6)


# ---------------------------------------------------------------------------
# Task 5: train_mi300x.py, setup_mi300x.sh, package_mi300x_bundle.sh, notebook
# ---------------------------------------------------------------------------


def _write_synthetic_full205_dataset(
    out_dir: Path,
    n_total: int = 54,
) -> Path:
    """Create a tiny valid full205_ufp8 dataset for CPU 2-step tests."""
    import json
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    tokens = rng.integers(0, 205, size=n_total, dtype=np.uint8)
    mask = np.ones(n_total, dtype=np.uint8)
    priors = rng.integers(1, 255, size=(n_total, 205), dtype=np.uint8)

    tokens.tofile(out_dir / "aligned_tokens.uint8")
    mask.tofile(out_dir / "loss_mask.uint8")
    priors.tofile(out_dir / "priors_full205.ufp8")
    (out_dir / "mass_diagnostic.json").write_text(
        json.dumps({"format": "full205_ufp8", "n_tokens": n_total}),
        encoding="utf-8",
    )
    return out_dir


def test_train_mi300x_zero_t4_imports_and_bench_json_loading(tmp_path: Path) -> None:
    import json
    from mi300x_training.train_mi300x import parse_args, resolve_stage_configs

    train_py = REPO_ROOT / "mi300x_training" / "train_mi300x.py"
    assert train_py.is_file()
    src = train_py.read_text(encoding="utf-8")
    assert "t4" not in src.lower() or "zero t4" in src.lower()
    tree = ast.parse(src, filename=str(train_py))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "t4" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert "t4" not in (node.module or "")

    bench_json = tmp_path / "bench.json"
    bench_json.write_text(
        json.dumps(
            {
                "recommendations": {
                    "stage1": {
                        "config": {
                            "mode": "stage1_bf16",
                            "batch_size": 64,
                            "seq_len": 2048,
                            "compile_mode": "default",
                            "sdpa_backend": "flash",
                            "stage1_loss": "ce_208",
                            "vocab_pad": 208,
                            "optimizer": "batched_muon",
                        }
                    },
                    "qat": {
                        "config": {
                            "mode": "qat_bf16",
                            "batch_size": 32,
                            "seq_len": 1024,
                            "compile_mode": "off",
                            "sdpa_backend": "efficient",
                            "stage1_loss": "ce_205",
                            "vocab_pad": 205,
                            "optimizer": "adamw",
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    args = parse_args(["--bench-json", str(bench_json), "--batch-size", "16"])
    cfgs = resolve_stage_configs(args)
    # Explicit --batch-size overrides bench_json, other fields come from bench_json
    assert cfgs["stage1"]["batch_size"] == 16
    assert cfgs["stage1"]["seq_len"] == 2048
    assert cfgs["stage1"]["compile_mode"] == "default"
    assert cfgs["stage1"]["sdpa_backend"] == "flash"
    assert cfgs["stage1"]["vocab_pad"] == 208
    assert cfgs["stage1"]["loss_mode"] == "ce_208"
    assert cfgs["qat"]["batch_size"] == 16
    assert cfgs["qat"]["seq_len"] == 1024
    assert cfgs["qat"]["compile_mode"] == "off"
    assert cfgs["qat"]["vocab_pad"] == 205
    assert cfgs["qat"]["optimizer"] == "adamw"


def test_train_mi300x_e2e_synthetic_stage1_to_qat_to_cooldown_export(tmp_path: Path) -> None:
    from mi300x_training.model_mi300x import MAX_STATIC15_C2_BYTES
    from mi300x_training.train_mi300x import main as train_main

    data_dir = _write_synthetic_full205_dataset(tmp_path / "priors_205", n_total=54)
    out_dir = tmp_path / "ckpt_out"

    rc = train_main(
        [
            "--mode",
            "all",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--no-require-fla",
            "--batch-size",
            "1",
            "--seq-len",
            "16",
            "--dev-tokens",
            "20",
            "--eval-every",
            "1",
            "--vocab-pad",
            "208",
            "--loss-mode",
            "ce_208",
            "--compile-mode",
            "off",
            "--sdpa",
            "math",
            "--optimizer",
            "batched_muon",
            "--stage1-epochs",
            "1",
            "--qat-epochs",
            "1",
            "--cooldown-epochs",
            "1",
            "--warmup-steps",
            "1",
            "--cal-steps",
            "1",
            "--lr",
            "1.5e-5",
            "--min-lr-ratio",
            "0.025",
        ]
    )
    assert rc == 0

    s1_ckpt = torch.load(out_dir / "stage1_bf16_ep1.tch", map_location="cpu", weights_only=True)
    qat_ckpt = torch.load(out_dir / "qat_ep1.tch", map_location="cpu", weights_only=True)
    cd_ckpt = torch.load(out_dir / "cooldown_export_ep1.tch", map_location="cpu", weights_only=True)

    assert s1_ckpt["vocab_pad"] == 208
    assert s1_ckpt["model"]["embedding.weight"].shape[0] == 208
    assert s1_ckpt["global_step"] == 2

    assert qat_ckpt["vocab_pad"] == 205
    assert qat_ckpt["model"]["embedding.weight"].shape[0] == 205
    assert qat_ckpt["global_step"] == 4
    assert qat_ckpt["total_steps"] == 6

    # Continuous LR schedule: no reset up at stage1 -> qat, decays smoothly toward min_lr_ratio
    assert qat_ckpt["last_lr_mult"] <= s1_ckpt["last_lr_mult"]
    assert cd_ckpt["global_step"] == 6
    assert cd_ckpt["last_lr_mult"] == pytest.approx(0.025, abs=1e-4)

    # Quantize.scale params initialized (non-zero) and in weight_decay=0.0 AdamW group
    scale_keys = [k for k in qat_ckpt["model"] if k.endswith(".scale")]
    assert len(scale_keys) > 0
    assert any(torch.any(qat_ckpt["model"][k] != 0) for k in scale_keys)
    scale_wd_groups = [
        g["weight_decay"]
        for g in qat_ckpt["adamw"]["param_groups"]
        if g.get("name") == "quant_scales"
    ]
    assert scale_wd_groups == [0.0]

    # Name-matched optimizer state migrated (muon & adamw states non-empty)
    assert len(qat_ckpt["muon"]["state"]) > 0
    assert len(qat_ckpt["adamw"]["state"]) > 0

    # Exported FX2TFWC2 container <= 2,940,000 B
    c2_path = out_dir / "static15_weights_tierb.bin"
    assert c2_path.is_file()
    c2_bytes = c2_path.read_bytes()
    assert c2_bytes[:8] == b"FX2TFWC2"
    assert len(c2_bytes) <= MAX_STATIC15_C2_BYTES


def test_package_mi300x_bundle_code_only_and_shell_syntax(tmp_path: Path) -> None:
    import subprocess
    import zipfile

    setup_sh = REPO_ROOT / "mi300x_training" / "setup_mi300x.sh"
    pkg_sh = REPO_ROOT / "mi300x_training" / "package_mi300x_bundle.sh"
    assert setup_sh.is_file()
    assert pkg_sh.is_file()

    for sh in (setup_sh, pkg_sh):
        res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed for {sh}: {res.stderr}"

    out_zip = tmp_path / "tier_b_mi300x_code.zip"
    res = subprocess.run(
        ["bash", str(pkg_sh), "--code-only", "--out-code-zip", str(out_zip)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"package_mi300x_bundle.sh --code-only failed: {res.stderr}\n{res.stdout}"
    assert out_zip.is_file()
    assert out_zip.stat().st_size < 500_000

    with zipfile.ZipFile(out_zip, "r") as zf:
        assert zf.testzip() is None
        names = zf.namelist()
        assert any(n.endswith("mi300x_training/train_mi300x.py") or n == "mi300x_training/train_mi300x.py" for n in names)
        assert not any("t4" in n.lower() for n in names), f"Found forbidden T4 entry in zip: {names}"
        assert not any(n.startswith("data/") or n.startswith("models/") for n in names)


def test_mi300x_notebook_and_gitignore() -> None:
    import json

    nb_path = REPO_ROOT / "mi300x_training" / "mi300x_train.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 5
    full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "DATA_ROOT=/scratch/hutter_prz" in full_text
    assert "CODE_ROOT=/scratch/hutter_prz/mi300x_train" in full_text
    assert "setup_mi300x.sh" in full_text
    assert "bench_mi300x" in full_text
    assert "precompute_full205_ppmd" in full_text
    assert "train_mi300x" in full_text

    gi_path = REPO_ROOT / "mi300x_training" / ".gitignore"
    assert gi_path.is_file()
    gi = gi_path.read_text(encoding="utf-8")
    for pat in ("data/", "models/", "*.ufp8", "*.tch", "*.bin", "*.zip", "priors_205/", "checkpoints/", "__pycache__/"):
        assert pat in gi, f"Missing {pat!r} in mi300x_training/.gitignore"


def test_train_mi300x_standalone_resume_stage1_to_qat_to_cooldown_export(tmp_path: Path) -> None:
    from mi300x_training.model_mi300x import MAX_STATIC15_C2_BYTES
    from mi300x_training.train_mi300x import main as train_main

    data_dir = _write_synthetic_full205_dataset(tmp_path / "priors_205", n_total=54)
    out_dir = tmp_path / "ckpt_resume"
    common = [
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--no-require-fla",
        "--batch-size", "1",
        "--seq-len", "16",
        "--dev-tokens", "20",
        "--compile-mode", "off",
        "--sdpa", "math",
        "--optimizer", "batched_muon",
        "--warmup-steps", "1",
        "--lr", "1.5e-5",
        "--min-lr-ratio", "0.025",
    ]

    assert train_main([
        *common, "--mode", "stage1_bf16", "--stage1-epochs", "1",
        "--vocab-pad", "208", "--loss-mode", "ce_208",
    ]) == 0
    s1_ckpt = torch.load(out_dir / "stage1_bf16_ep1.tch", map_location="cpu", weights_only=True)
    assert s1_ckpt["global_step"] == 2
    assert s1_ckpt["total_steps"] == 2

    # Resume completed stage1_bf16 into standalone qat with cal_steps=5 (> len(ds)=2)
    assert train_main([
        *common, "--mode", "qat", "--qat-epochs", "1",
        "--resume", str(out_dir / "stage1_bf16_ep1.tch"),
        "--cal-steps", "5",
    ]) == 0
    qat_ckpt = torch.load(out_dir / "qat_ep1.tch", map_location="cpu", weights_only=True)
    assert qat_ckpt["global_step"] == 4
    assert qat_ckpt["total_steps"] == 4
    assert qat_ckpt["last_lr_mult"] == pytest.approx(0.025, abs=1e-4)
    assert "embedding.weight" in qat_ckpt["adamw_named"]
    assert qat_ckpt["adamw_named"]["embedding.weight"]["exp_avg"].shape[0] == 205

    # Resume standalone qat into standalone cooldown_export
    assert train_main([
        *common, "--mode", "cooldown_export", "--cooldown-epochs", "1",
        "--resume", str(out_dir / "qat_ep1.tch"),
    ]) == 0
    cd_ckpt = torch.load(out_dir / "cooldown_export_ep1.tch", map_location="cpu", weights_only=True)
    assert cd_ckpt["global_step"] == 6
    assert cd_ckpt["total_steps"] == 6
    c2_path = out_dir / "static15_weights_tierb.bin"
    assert c2_path.is_file()
    c2_bytes = c2_path.read_bytes()
    assert c2_bytes[:8] == b"FX2TFWC2"
    assert len(c2_bytes) <= MAX_STATIC15_C2_BYTES


def test_train_mi300x_nan_loss_aborts_before_step(tmp_path: Path) -> None:
    from mi300x_training.train_mi300x import main as train_main

    data_dir = _write_synthetic_full205_dataset(tmp_path / "priors_205", n_total=54)
    out_dir = tmp_path / "ckpt_nan"

    with (
        patch("mi300x_training.train_mi300x.compute_stage1_loss", return_value=torch.tensor(float("nan"))),
        patch("mi300x_training.model_mi300x.MI300XOptimizers.step") as mock_step,
    ):
        with pytest.raises(RuntimeError, match="Non-finite loss"):
            train_main([
                "--mode", "stage1_bf16",
                "--data-dir", str(data_dir),
                "--out-dir", str(out_dir),
                "--device", "cpu",
                "--no-require-fla",
                "--batch-size", "1",
                "--seq-len", "16",
                "--vocab-pad", "208",
                "--loss-mode", "ce_208",
                "--compile-mode", "off",
                "--sdpa", "math",
                "--stage1-epochs", "1",
            ])
        mock_step.assert_not_called()


def test_restore_named_opt_states_fused_adamw_step_device() -> None:
    from types import SimpleNamespace
    from mi300x_training.train_mi300x import _restore_named_opt_states

    p_meta = torch.nn.Parameter(torch.zeros(4, device="meta"))
    fake_model_meta = SimpleNamespace(named_parameters=lambda: [("w", p_meta)])
    fake_adamw_fused = SimpleNamespace(
        defaults={"fused": True},
        param_groups=[{"params": [p_meta]}],
        state={},
    )
    opts_fused = SimpleNamespace(second_order=None, adamw=fake_adamw_fused)

    adamw_named = {
        "w": {
            "step": torch.tensor(3.0),
            "exp_avg": torch.ones(4),
            "exp_avg_sq": torch.ones(4),
        }
    }

    _restore_named_opt_states(fake_model_meta, opts_fused, {}, adamw_named)  # type: ignore[arg-type]
    assert fake_adamw_fused.state[p_meta]["step"].device == torch.device("meta")

    p_cpu = torch.nn.Parameter(torch.zeros(4))
    fake_model_cpu = SimpleNamespace(named_parameters=lambda: [("w", p_cpu)])
    fake_adamw_unfused = SimpleNamespace(
        defaults={"fused": False},
        param_groups=[{"params": [p_cpu]}],
        state={},
    )
    opts_unfused = SimpleNamespace(second_order=None, adamw=fake_adamw_unfused)
    _restore_named_opt_states(fake_model_cpu, opts_unfused, {}, adamw_named)  # type: ignore[arg-type]
    assert fake_adamw_unfused.state[p_cpu]["step"].device == torch.device("cpu")


def test_train_mi300x_live_logging_and_metrics_jsonl(tmp_path: Path) -> None:
    import json
    from mi300x_training.train_mi300x import main as train_main

    data_dir = _write_synthetic_full205_dataset(tmp_path / "priors_205", n_total=54)
    out_dir = tmp_path / "ckpt_logs"
    log_path = out_dir / "custom_train.log"

    rc = train_main([
        "--mode", "all",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--no-require-fla",
        "--batch-size", "1",
        "--seq-len", "16",
        "--dev-tokens", "20",
        "--eval-every", "1",
        "--log-every", "1",
        "--log-file", str(log_path),
        "--vocab-pad", "205",
        "--loss-mode", "ce_205",
        "--compile-mode", "off",
        "--sdpa", "math",
        "--optimizer", "batched_muon",
        "--stage1-epochs", "1",
        "--qat-epochs", "1",
        "--cooldown-epochs", "1",
        "--warmup-steps", "1",
        "--cal-steps", "1",
    ])
    assert rc == 0
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "[stage1_bf16]" in log_text
    assert "[qat]" in log_text
    assert "[cooldown_export]" in log_text
    assert "dev_bpt=" in log_text
    assert "FX2TFWC2" in log_text

    metrics_path = out_dir / "metrics.jsonl"
    assert metrics_path.is_file()
    records = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    step_recs = [r for r in records if r.get("event") == "step"]
    assert len(step_recs) == 6
    for rec in step_recs:
        for key in ("stage", "ep", "step", "total_steps", "bpt", "loss", "lr", "tok_s", "elapsed_s", "eta_s", "peak_vram_gb"):
            assert key in rec, f"Missing {key!r} in metrics.jsonl step record: {rec}"
        assert rec["peak_vram_gb"] == 0.0

    assert any(r.get("event") == "eval" and "dev_bpt" in r for r in records)
    assert any(r.get("event") == "export" and "c2_bytes" in r for r in records)

    # Resume appends rather than truncating
    prev_lines = len(log_text.splitlines())
    prev_metrics = len(records)
    rc2 = train_main([
        "--mode", "cooldown_export",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--resume", str(out_dir / "qat_ep1.tch"),
        "--device", "cpu",
        "--no-require-fla",
        "--batch-size", "1",
        "--seq-len", "16",
        "--dev-tokens", "20",
        "--log-every", "1",
        "--log-file", str(log_path),
        "--sdpa", "math",
        "--cooldown-epochs", "1",
    ])
    assert rc2 == 0
    assert len(log_path.read_text(encoding="utf-8").splitlines()) > prev_lines
    assert len(metrics_path.read_text(encoding="utf-8").splitlines()) > prev_metrics


def test_bench_mi300x_live_progress_and_log_file(tmp_path: Path) -> None:
    from mi300x_training.bench_mi300x import main as bench_main

    out_json = tmp_path / "bench_out.json"
    rc = bench_main([
        "--no-require-fla",
        "--device", "cpu",
        "--batch-sizes", "1",
        "--seq-lens", "16",
        "--compile-modes", "off",
        "--sdpa-backends", "math",
        "--modes", "stage1_bf16",
        "--stage1-losses", "ce_205",
        "--optimizers", "batched_muon",
        "--steps", "1",
        "--warmup", "1",
        "--out-json", str(out_json),
    ])
    assert rc == 0
    auto_log = Path(f"{out_json}.log")
    assert auto_log.is_file()
    auto_text = auto_log.read_text(encoding="utf-8")
    assert "[1/1]" in auto_text
    assert "tok/s" in auto_text
    assert "OK" in auto_text

    explicit_log = tmp_path / "explicit_bench.log"
    rc2 = bench_main([
        "--no-require-fla",
        "--device", "cpu",
        "--batch-sizes", "1",
        "--seq-lens", "16",
        "--compile-modes", "off",
        "--sdpa-backends", "math",
        "--modes", "stage1_bf16",
        "--stage1-losses", "ce_205",
        "--optimizers", "batched_muon",
        "--steps", "1",
        "--warmup", "1",
        "--log-file", str(explicit_log),
    ])
    assert rc2 == 0
    assert explicit_log.is_file()
    assert "[1/1]" in explicit_log.read_text(encoding="utf-8")


def test_train_mi300x_mid_epoch_save_every_and_resume(tmp_path: Path) -> None:
    import json
    from mi300x_training.train_mi300x import main as train_main

    # n_total=70, dev_tokens=20 -> n_train=50 -> (50-1)//16 = 3 steps per epoch
    data_dir = _write_synthetic_full205_dataset(tmp_path / "priors_205", n_total=70)
    out_dir = tmp_path / "ckpt_mid"
    common = [
        "--mode", "stage1_bf16",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--device", "cpu",
        "--no-require-fla",
        "--batch-size", "1",
        "--seq-len", "16",
        "--dev-tokens", "20",
        "--vocab-pad", "205",
        "--loss-mode", "ce_205",
        "--compile-mode", "off",
        "--sdpa", "math",
        "--optimizer", "batched_muon",
        "--stage1-epochs", "1",
        "--save-every", "1",
        "--log-every", "1",
    ]

    # Simulate crash on step 2 (after step 1 saved stage1_bf16_latest_step.tch)
    call_count = 0
    orig_eval = __import__("mi300x_training.train_mi300x", fromlist=["evaluate_dev_bpt"]).evaluate_dev_bpt

    def _crash_on_second_step(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            raise RuntimeError("simulated mid-epoch preemption")
        return orig_eval(*args, **kwargs)

    with patch("mi300x_training.train_mi300x.evaluate_dev_bpt", side_effect=_crash_on_second_step):
        with pytest.raises(RuntimeError, match="simulated mid-epoch preemption"):
            train_main([*common, "--eval-every", "1"])

    mid_ckpt_path = out_dir / "stage1_bf16_latest_step.tch"
    assert mid_ckpt_path.is_file()
    mid_ckpt = torch.load(mid_ckpt_path, map_location="cpu", weights_only=True)
    assert mid_ckpt["stage"] == "stage1_bf16"
    assert mid_ckpt["epoch"] == 1
    assert mid_ckpt["step_in_epoch"] == 2
    assert mid_ckpt["global_step"] == 2
    assert mid_ckpt["total_steps"] == 3
    assert mid_ckpt["vocab_pad"] == 205

    # Resume from mid-epoch checkpoint: should skip first 1 batch and finish at global_step=3
    rc = train_main([*common, "--resume", str(mid_ckpt_path)])
    assert rc == 0
    ep_ckpt = torch.load(out_dir / "stage1_bf16_ep1.tch", map_location="cpu", weights_only=True)
    assert ep_ckpt["global_step"] == 3
    assert ep_ckpt["total_steps"] == 3

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r.get("event") == "checkpoint" and "stage1_bf16_latest_step.tch" in r.get("path", "") for r in metrics)


def test_train_mi300x_strata_eval_json_logs_and_metrics(tmp_path: Path) -> None:
    import json
    import numpy as np
    from mi300x_training.train_mi300x import main as train_main

    # 160 tokens: 5 strata spans of 20 tokens each (4 title + 16 body) + 60 non-dev tokens
    n_total = 160
    data_dir = tmp_path / "priors_205"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(314)
    tokens = rng.integers(0, 205, size=n_total, dtype=np.uint8)
    mask = np.ones(n_total, dtype=np.uint8)
    for start in range(0, 100, 20):
        mask[start : start + 4] = 0
    priors = rng.integers(1, 255, size=(n_total, 205), dtype=np.uint8)
    tokens.tofile(data_dir / "aligned_tokens.uint8")
    mask.tofile(data_dir / "loss_mask.uint8")
    priors.tofile(data_dir / "priors_full205.ufp8")
    (data_dir / "mass_diagnostic.json").write_text(
        json.dumps({"format": "full205_ufp8", "n_tokens": n_total}), encoding="utf-8"
    )

    strata_defs = [
        ("S0_very_easy", 0.05, [{"aligned_start": 0, "aligned_end": 20}]),
        ("S1_easy", 0.10, [{"aligned_start": 20, "aligned_end": 40}]),
        ("S2_medium", 0.25, [{"aligned_start": 40, "aligned_end": 60}]),
        ("S3_hard", 0.45, [{"aligned_start": 60, "aligned_end": 80}]),
        ("S4_extreme", 0.15, [{"aligned_start": 80, "aligned_end": 100}]),
    ]
    strata_json = tmp_path / "stratified_dev_spans.json"
    strata_json.write_text(
        json.dumps({"strata": {n: {"weight": w, "spans": sp} for n, w, sp in strata_defs}}),
        encoding="utf-8",
    )

    out_dir = tmp_path / "ckpt_strata"
    rc = train_main([
        "--mode", "stage1_bf16",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--strata-eval-json", str(strata_json),
        "--device", "cpu",
        "--no-require-fla",
        "--batch-size", "1",
        "--seq-len", "16",
        "--dev-tokens", "0",
        "--eval-every", "2",
        "--log-every", "2",
        "--vocab-pad", "205",
        "--loss-mode", "ce_205",
        "--compile-mode", "off",
        "--sdpa", "math",
        "--optimizer", "batched_muon",
        "--stage1-epochs", "1",
    ])
    assert rc == 0

    log_text = (out_dir / "train.log").read_text(encoding="utf-8")
    assert "dev_bpt=" in log_text
    for tag in ("S0=", "S1=", "S2=", "S3=", "S4="):
        assert tag in log_text, f"Missing {tag} in train.log:\n{log_text}"

    records = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_recs = [r for r in records if r.get("event") == "eval"]
    assert len(eval_recs) >= 1
    ev = eval_recs[0]
    assert "strata" in ev
    assert set(ev["strata"].keys()) == {n for n, _, _ in strata_defs}
    expected_w_bpt = sum(w * ev["strata"][n] for n, w, _ in strata_defs) / sum(w for _, w, _ in strata_defs)
    assert ev["dev_bpt"] == pytest.approx(expected_w_bpt, abs=1e-4)






