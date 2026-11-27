"""Standalone MI300X preflight probes, UFP8 unpack microbenchmark, and training throughput sweep."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import torch

import mi300x_training.model_mi300x as model_mi300x
import pysrc.model as pysrc_model
from mi300x_training.model_mi300x import (
    BASE_VOCAB_SIZE,
    build_mi300x_transformer,
    calibrate_qat_scales,
    compute_stage1_liger_loss,
    compute_stage1_loss,
    configure_mi300x_env,
    make_mi300x_optimizers,
    patch_mi300x_sdpa,
)

TOKENS_PER_EPOCH = 444_510_200
TARGET_MIN_PER_EPOCH = 10.0
TARGET_TOK_S = TOKENS_PER_EPOCH / (TARGET_MIN_PER_EPOCH * 60.0)  # 740,850.33 tok/s

FULL_BATCH_SIZES = (16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
FULL_SEQ_LENS = (512, 1024, 2048, 4096)
FULL_COMPILE_MODES = ("off", "default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")
FULL_SDPA_BACKENDS = ("flash", "efficient", "math")
FULL_STAGE1_LOSSES = ("ce_205", "ce_208", "ce_256", "liger_205")
FULL_MODES = ("stage1_bf16", "qat_bf16", "qat_fp32")
FULL_OPTIMIZERS = ("batched_muon", "adamw")

QUICK_BATCH_SIZES = (32, 64)
QUICK_SEQ_LENS = (1024, 2048)
QUICK_COMPILE_MODES = ("off", "default")
QUICK_SDPA_BACKENDS = ("flash", "efficient")
QUICK_STAGE1_LOSSES = ("ce_205", "ce_256", "liger_205")
QUICK_MODES = ("stage1_bf16", "qat_bf16")
QUICK_OPTIMIZERS = ("batched_muon",)

_STAGE1_LOSS_TO_VOCAB_PAD = {
    "ce_205": 205,
    "ce_208": 208,
    "ce_256": 256,
    "liger_205": 205,
}


@dataclass(frozen=True, slots=True)
class BenchConfig:
    mode: Literal["stage1_bf16", "qat_bf16", "qat_fp32"]
    batch_size: int
    seq_len: int
    compile_mode: str
    sdpa_backend: str
    stage1_loss: str
    vocab_pad: int
    optimizer: str


def build_sweep_grid(
    preset: Literal["quick", "full"] = "quick",
    batch_sizes: Sequence[int] | None = None,
    seq_lens: Sequence[int] | None = None,
    compile_modes: Sequence[str] | None = None,
    sdpa_backends: Sequence[str] | None = None,
    stage1_losses: Sequence[str] | None = None,
    modes: Sequence[str] | None = None,
    optimizers: Sequence[str] | None = None,
) -> list[BenchConfig]:
    """Build deduplicated sweep grid, strictly excluding invalid mode/loss/compile/vocab combinations."""
    if preset not in ("quick", "full"):
        raise ValueError(f"Unsupported preset: {preset}")

    is_full = preset == "full"
    bs_list = tuple(batch_sizes) if batch_sizes is not None else (FULL_BATCH_SIZES if is_full else QUICK_BATCH_SIZES)
    sl_list = tuple(seq_lens) if seq_lens is not None else (FULL_SEQ_LENS if is_full else QUICK_SEQ_LENS)
    cm_list = tuple(compile_modes) if compile_modes is not None else (FULL_COMPILE_MODES if is_full else QUICK_COMPILE_MODES)
    sb_list = tuple(sdpa_backends) if sdpa_backends is not None else (FULL_SDPA_BACKENDS if is_full else QUICK_SDPA_BACKENDS)
    loss_list = tuple(stage1_losses) if stage1_losses is not None else (FULL_STAGE1_LOSSES if is_full else QUICK_STAGE1_LOSSES)
    mode_list = tuple(modes) if modes is not None else (FULL_MODES if is_full else QUICK_MODES)
    opt_list = tuple(optimizers) if optimizers is not None else (FULL_OPTIMIZERS if is_full else QUICK_OPTIMIZERS)

    seen: set[BenchConfig] = set()
    grid: list[BenchConfig] = []

    for mode, bs, sl, cm, sb, s1_loss, opt in product(
        mode_list, bs_list, sl_list, cm_list, sb_list, loss_list, opt_list
    ):
        if s1_loss not in _STAGE1_LOSS_TO_VOCAB_PAD:
            raise ValueError(f"Unknown stage1_loss: {s1_loss}")
        vocab_pad = _STAGE1_LOSS_TO_VOCAB_PAD[s1_loss]

        # QAT modes: strictly vocab_pad == 205, non-Liger CE (ce_205), and compile_mode == "off"
        if mode.startswith("qat_"):
            if vocab_pad != BASE_VOCAB_SIZE or s1_loss != "ce_205" or cm != "off":
                continue

        # liger_205: strictly stage1_bf16 and vocab_pad == 205
        if s1_loss == "liger_205":
            if mode != "stage1_bf16" or vocab_pad != BASE_VOCAB_SIZE:
                continue

        cfg = BenchConfig(
            mode=mode,  # type: ignore[arg-type]
            batch_size=int(bs),
            seq_len=int(sl),
            compile_mode=cm,
            sdpa_backend=sb,
            stage1_loss=s1_loss,
            vocab_pad=vocab_pad,
            optimizer=opt,
        )
        if cfg not in seen:
            seen.add(cfg)
            grid.append(cfg)

    return grid


def _check_fla_active(require_fla: bool) -> dict[str, Any]:
    try:
        import fla  # noqa: F401
        fla_installed = True
    except (ImportError, ModuleNotFoundError):
        fla_installed = False

    chunk_fn = getattr(pysrc_model, "chunk_kda", None)
    rmsnorm_cls = getattr(pysrc_model, "FusedRMSNormGated", None)

    chunk_active = (
        fla_installed
        and chunk_fn is not None
        and getattr(chunk_fn, "__name__", None) == "chunk_kda"
        and getattr(chunk_fn, "__module__", "") != "pysrc.model"
    )
    rmsnorm_active = (
        fla_installed
        and rmsnorm_cls is not None
        and getattr(rmsnorm_cls, "__module__", "") != "pysrc.model"
    )
    active = bool(chunk_active and rmsnorm_active)

    if require_fla and not active:
        raise RuntimeError(
            "require_fla=True, but fla chunk_kda / FusedRMSNormGated are not active."
        )

    return {
        "fla_installed": fla_installed,
        "chunk_kda_active": chunk_active,
        "fused_rmsnorm_gated_active": rmsnorm_active,
        "fla_active": active,
    }


@torch.no_grad()
def probe_fla_flash_kda_parity(
    device: torch.device | str = "cuda",
    require_fla: bool = True,
) -> dict[str, Any]:
    """Compare FLA_FLASH_KDA='0' vs '1' in isolated subprocesses against kda_recurrent_reference."""
    dev = torch.device(device)
    fla_info = _check_fla_active(require_fla=require_fla)
    if dev.type != "cuda" or not fla_info["fla_active"]:
        return {
            "status": "skipped",
            "reason": "CUDA/HIP GPU or active fla unavailable",
            "max_abs_diff": None,
            "parity_ok": None,
        }

    dev_str = str(dev)
    script = (
        "import json, math, os, torch; "
        "from fla.ops.kda import chunk_kda; "
        "from pysrc.kda_reference import kda_recurrent_reference; "
        f"dev = torch.device({dev_str!r}); "
        "torch.manual_seed(42); "
        "T, H, K, V = 128, 3, 64, 64; "
        "q = torch.nn.functional.silu(torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16)); "
        "k = torch.nn.functional.silu(torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16)); "
        "v = torch.nn.functional.silu(torch.randn(1, T, H, V, device=dev, dtype=torch.bfloat16)); "
        "g_raw = torch.randn(1, T, H, K, device=dev, dtype=torch.float32) * math.sqrt(2.0); "
        "beta = torch.sigmoid(torch.randn(1, T, H, device=dev, dtype=torch.float32)); "
        "A_log = torch.empty(H, device=dev, dtype=torch.float32).uniform_(1.0, 16.0).log(); "
        "dt_bias = torch.full((H * K,), -4.0, device=dev, dtype=torch.float32); "
        "ref = kda_recurrent_reference(q.float(), k.float(), v.float(), g_raw, beta, A_log, dt_bias, cu_seqlens=None, dtype=torch.float64); "
        "out, _ = chunk_kda(q=q, k=k, v=v, g=g_raw, beta=beta, A_log=A_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True); "
        "print(json.dumps({'max_abs_diff': float((out.double() - ref).abs().max().item())}))"
    )

    diffs: dict[str, float] = {}
    try:
        for flag in ("0", "1"):
            env = {**os.environ, "FLA_FLASH_KDA": flag}
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            diffs[f"flag_{flag}"] = float(payload["max_abs_diff"])
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "error": str(exc),
            "max_abs_diff": None,
            "parity_ok": False,
        }

    max_diff = max(diffs.values())
    parity_ok = max_diff < 5e-2
    return {
        "status": "ok" if parity_ok else "mismatch",
        "max_abs_diff": max_diff,
        "details": diffs,
        "parity_ok": parity_ok,
    }


def probe_liger_ce_parity(
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Verify compute_stage1_liger_loss vs compute_stage1_loss forward + grad parity if liger_kernel is installed."""
    try:
        import liger_kernel  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return {
            "status": "skipped",
            "reason": "liger_kernel not installed",
            "parity_ok": None,
        }

    try:
        dev = torch.device(device)
        if dev.type != "cuda":
            return {
                "status": "skipped",
                "reason": "liger_kernel parity probe requires CUDA/HIP device",
                "parity_ok": None,
            }

        torch.manual_seed(7)
        model = build_mi300x_transformer(
            quantize=False,
            activation_dtype=torch.bfloat16,
            attention_dtype=torch.bfloat16,
            logit_dtype=torch.float32,
            vocab_pad=BASE_VOCAB_SIZE,
            require_fla=False,
        ).to(dev)

        B, T, D = 2, 32, model.cfg.d_model
        act_base = torch.randn(B, T, D, device=dev, dtype=torch.bfloat16)
        tokens = torch.randint(0, BASE_VOCAB_SIZE, (B, T), device=dev, dtype=torch.int64)
        mask = torch.ones((B, T), device=dev, dtype=torch.bool)
        mask[:, :4] = False

        # Reference path
        model.zero_grad(set_to_none=True)
        act_ref = act_base.detach().clone().requires_grad_(True)
        logits_ref = model.last_activation_to_logits(act_ref, priors=None)
        loss_ref = compute_stage1_loss(logits_ref, tokens, mask, vocab_size=BASE_VOCAB_SIZE)
        loss_ref.backward()
        grad_act_ref = act_ref.grad.detach().clone()
        grad_w_ref = model.unembedding.weight.grad.detach().clone()

        # Liger path
        model.zero_grad(set_to_none=True)
        act_lig = act_base.detach().clone().requires_grad_(True)
        loss_lig = compute_stage1_liger_loss(model, act_lig, tokens, mask, vocab_size=BASE_VOCAB_SIZE)
        loss_lig.backward()
        grad_act_lig = act_lig.grad.detach().clone()
        grad_w_lig = model.unembedding.weight.grad.detach().clone()

        loss_diff = float((loss_ref - loss_lig).abs().item())
        act_grad_diff = float((grad_act_ref.float() - grad_act_lig.float()).abs().max().item())
        w_grad_diff = float((grad_w_ref.float() - grad_w_lig.float()).abs().max().item())
        parity_ok = loss_diff < 1e-1 and act_grad_diff < 5e-2 and w_grad_diff < 5e-2

        return {
            "status": "ok" if parity_ok else "mismatch",
            "loss_abs_diff": loss_diff,
            "act_grad_max_diff": act_grad_diff,
            "unembed_grad_max_diff": w_grad_diff,
            "parity_ok": parity_ok,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error",
            "error": str(exc),
            "parity_ok": False,
        }


def run_preflight_probes(
    device: torch.device | str = "cuda",
    require_fla: bool = True,
) -> dict[str, Any]:
    """Run hardware, fla, flash-kda parity, and liger CE parity preflight probes."""
    env_info = configure_mi300x_env()
    dev = torch.device(device)
    fla_info = _check_fla_active(require_fla=require_fla)

    vram_gb = 0.0
    device_name = "cpu"
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index or 0
        device_name = torch.cuda.get_device_name(idx)
        vram_gb = round(torch.cuda.get_device_properties(idx).total_memory / (1024**3), 2)

    flash_kda_probe = probe_fla_flash_kda_parity(device=dev, require_fla=require_fla)
    liger_probe = probe_liger_ce_parity(device=dev)

    return {
        "torch_version": env_info["torch_version"],
        "hip_version": env_info["hip_version"],
        "device_name": device_name,
        "vram_gb": vram_gb,
        **fla_info,
        "flash_kda_parity": flash_kda_probe,
        "liger_ce_parity": liger_probe,
    }


@torch.no_grad()
def bench_ufp8_unpack(
    batch_size: int = 32,
    seq_len: int = 1024,
    steps: int = 5,
    warmup: int = 2,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Microbenchmark uint8[B, T, 205] LUT unpack + float32 row renormalization -> bfloat16."""
    dev = torch.device(device)
    lut = torch.exp(torch.linspace(-12.0, 0.0, 256, dtype=torch.float32, device=dev))
    raw = torch.randint(0, 256, (batch_size, seq_len, BASE_VOCAB_SIZE), dtype=torch.uint8, device=dev)

    def _unpack_once() -> torch.Tensor:
        probs = lut[raw.long()]
        probs = probs / probs.sum(dim=-1, keepdim=True)
        return probs.to(torch.bfloat16)

    for _ in range(max(1, warmup)):
        _ = _unpack_once()

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(max(1, steps)):
        out = _unpack_once()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    tok_s = (batch_size * seq_len * max(1, steps)) / elapsed
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "elapsed_s": elapsed,
        "tok_s": tok_s,
        "out_dtype": str(out.dtype),
    }


def _make_synthetic_batch(
    batch_size: int,
    seq_len: int,
    vocab_pad: int,
    prior_dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, BASE_VOCAB_SIZE, (batch_size, seq_len), device=device, dtype=torch.int64)
    loss_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
    priors = torch.zeros((batch_size, seq_len, vocab_pad), device=device, dtype=prior_dtype)
    priors[..., :BASE_VOCAB_SIZE] = 1.0 / BASE_VOCAB_SIZE
    return tokens, tokens, loss_mask, priors


def benchmark_single_config(
    cfg: BenchConfig,
    *,
    steps: int = 5,
    warmup: int = 2,
    device: torch.device | str = "cuda",
    require_fla: bool = True,
) -> dict[str, Any]:
    """Run warmup + timed steps for a single BenchConfig with OOM/ERR isolation."""
    dev = torch.device(device)
    base_record: dict[str, Any] = {
        **asdict(cfg),
        "tok_s": 0.0,
        "min_per_epoch": None,
        "peak_vram_gb": 0.0,
        "status": "ERR",
        "error": None,
    }

    is_cuda = dev.type == "cuda"
    prev_sdpa_backend = model_mi300x._sdpa_backend
    model = None
    opt = None
    try:
        if is_cuda and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)

        patch_mi300x_sdpa(backend=cfg.sdpa_backend)  # type: ignore[arg-type]

        is_qat = cfg.mode.startswith("qat_")
        act_dtype = torch.float32 if cfg.mode == "qat_fp32" else torch.bfloat16
        model = build_mi300x_transformer(
            quantize=is_qat,
            activation_dtype=act_dtype,
            attention_dtype=act_dtype,
            logit_dtype=torch.float32,
            vocab_pad=cfg.vocab_pad,
            require_fla=require_fla,
        ).to(dev)

        inp, out, msk, pri = _make_synthetic_batch(
            cfg.batch_size, cfg.seq_len, cfg.vocab_pad, act_dtype, dev
        )

        if is_qat:
            calibrate_qat_scales(model, [(inp, out, msk, pri), (inp, out, msk, pri)], activation_steps=1, device=dev)

        if cfg.optimizer == "batched_muon":
            opt = make_mi300x_optimizers(model)
        elif cfg.optimizer == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1, fused=is_cuda)
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

        def _forward_loss() -> torch.Tensor:
            if cfg.stage1_loss == "liger_205":
                act = model.compute_last_activation(
                    input_tokens=inp, priors=pri, cumulative_sequence_lengths=None
                )
                return compute_stage1_liger_loss(model, act, out, msk, vocab_size=BASE_VOCAB_SIZE)
            if cfg.vocab_pad > BASE_VOCAB_SIZE:
                act = model.compute_last_activation(
                    input_tokens=inp, priors=pri, cumulative_sequence_lengths=None
                )
                logits = model.last_activation_to_logits(act, priors=pri)
                return compute_stage1_loss(logits, out, msk, vocab_size=BASE_VOCAB_SIZE)
            return model(
                input_tokens=inp,
                priors=pri,
                loss_mask=msk,
                output_tokens=out,
                cumulative_sequence_lengths=None,
            )

        compiled_forward = (
            torch.compile(_forward_loss, mode=cfg.compile_mode)
            if cfg.compile_mode != "off"
            else _forward_loss
        )

        def _train_step() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            loss = compiled_forward()
            (loss / msk.sum().clamp_min(1)).backward()
            opt.step()
            return loss.detach()

        model.train()
        for _ in range(max(0, warmup)):
            _ = _train_step()

        if is_cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
        for _ in range(max(1, steps)):
            loss_acc = loss_acc + _train_step()
        if is_cuda:
            torch.cuda.synchronize(dev)
        elapsed = max(time.perf_counter() - t0, 1e-9)

        if not bool(torch.isfinite(loss_acc).all().item()):
            base_record["status"] = "NAN"
            return base_record

        tok_s = (cfg.batch_size * cfg.seq_len * max(1, steps)) / elapsed
        min_per_epoch = TOKENS_PER_EPOCH / tok_s / 60.0
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if is_cuda else 0.0
        )

        base_record.update(
            {
                "tok_s": tok_s,
                "min_per_epoch": min_per_epoch,
                "peak_vram_gb": peak_vram_gb,
                "status": "OK",
            }
        )
        return base_record

    except torch.OutOfMemoryError as exc:
        base_record["status"] = "OOM"
        base_record["error"] = str(exc)
        return base_record
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            base_record["status"] = "OOM"
        else:
            base_record["status"] = "ERR"
        base_record["error"] = str(exc)
        return base_record
    finally:
        patch_mi300x_sdpa(backend=prev_sdpa_backend)
        if cfg.compile_mode != "off":
            torch._dynamo.reset()
        del model, opt
        gc.collect()
        if is_cuda and torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_benchmark_sweep(
    grid: Sequence[BenchConfig],
    *,
    steps: int = 5,
    warmup: int = 2,
    device: torch.device | str = "cuda",
    require_fla: bool = True,
    on_result: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run all configs in `grid`, isolating OOM/ERR per config and returning sorted results."""
    total = len(grid)
    results: list[dict[str, Any]] = []
    for idx, cfg in enumerate(grid, start=1):
        res = benchmark_single_config(
            cfg,
            steps=steps,
            warmup=warmup,
            device=device,
            require_fla=require_fla,
        )
        results.append(res)
        if on_result is not None:
            on_result(idx, total, res)
    results.sort(key=lambda r: (r["status"] == "OK", r["tok_s"]), reverse=True)
    return results


def build_recommendations(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Extract top Stage-1 and QAT winners and format recommended CLI flags."""
    ok_rows = [r for r in results if r["status"] == "OK"]
    stage1_rows = [r for r in ok_rows if r["mode"] == "stage1_bf16"]
    qat_rows = [r for r in ok_rows if str(r["mode"]).startswith("qat_")]

    def _to_cli(row: dict[str, Any] | None) -> str | None:
        if row is None:
            return None
        return (
            f"--mode {row['mode']} --batch-size {row['batch_size']} --seq-len {row['seq_len']} "
            f"--compile-mode {row['compile_mode']} --sdpa-backend {row['sdpa_backend']} "
            f"--stage1-loss {row['stage1_loss']} --optimizer {row['optimizer']}"
        )

    best_stage1 = max(stage1_rows, key=lambda r: r["tok_s"], default=None)
    best_qat = max(qat_rows, key=lambda r: r["tok_s"], default=None)
    return {
        "stage1": {"config": best_stage1, "cli_flags": _to_cli(best_stage1)},
        "qat": {"config": best_qat, "cli_flags": _to_cli(best_qat)},
    }


def format_leaderboard(results: Sequence[dict[str, Any]]) -> str:
    """Format a human-readable leaderboard highlighting <= 10.0 min/epoch winners."""
    lines = [
        f"{'WIN':<3} {'MODE':<11} {'B':>4} {'T':>5} {'COMPILE':<26} {'SDPA':<9} "
        f"{'LOSS':<9} {'OPT':<12} {'TOK/S':>10} {'MIN/EP':>8} {'VRAM':>6} {'STAT':<4}"
    ]
    lines.append("-" * len(lines[0]))
    for r in results:
        mep_val = r["min_per_epoch"]
        win = "*" if r["status"] == "OK" and mep_val is not None and mep_val <= TARGET_MIN_PER_EPOCH else " "
        mep = f"{mep_val:.2f}" if mep_val is not None and math.isfinite(mep_val) else "N/A"
        lines.append(
            f"{win:<3} {r['mode']:<11} {r['batch_size']:>4} {r['seq_len']:>5} "
            f"{r['compile_mode']:<26} {r['sdpa_backend']:<9} {r['stage1_loss']:<9} "
            f"{r['optimizer']:<12} {r['tok_s']:>10.1f} {mep:>8} {r['peak_vram_gb']:>6.2f} {r['status']:<4}"
        )
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MI300X training throughput & parity benchmark")
    p.add_argument("--preset", choices=("quick", "full"), default="quick")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    p.add_argument("--seq-lens", type=int, nargs="+", default=None)
    p.add_argument("--compile-modes", type=str, nargs="+", default=None)
    p.add_argument("--sdpa-backends", type=str, nargs="+", default=None)
    p.add_argument("--stage1-losses", type=str, nargs="+", default=None)
    p.add_argument("--modes", type=str, nargs="+", default=None)
    p.add_argument("--optimizers", type=str, nargs="+", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out-json", type=str, default=None)
    p.add_argument("--log-file", type=str, default=None)
    p.add_argument("--no-require-fla", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    require_fla = not args.no_require_fla

    grid = build_sweep_grid(
        preset=args.preset,
        batch_sizes=args.batch_sizes,
        seq_lens=args.seq_lens,
        compile_modes=args.compile_modes,
        sdpa_backends=args.sdpa_backends,
        stage1_losses=args.stage1_losses,
        modes=args.modes,
        optimizers=args.optimizers,
    )

    if args.dry_run:
        print(f"DRY RUN: {len(grid)} valid configs in sweep grid (preset={args.preset})")
        for cfg in grid[:20]:
            print(f"  {cfg}")
        if len(grid) > 20:
            print(f"  ... ({len(grid) - 20} more)")
        return 0

    log_path_str = args.log_file or (f"{args.out_json}.log" if args.out_json else None)
    log_fp = None
    if log_path_str:
        lp = Path(log_path_str)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(lp, "w", buffering=1, encoding="utf-8")

    def _emit(msg: str) -> None:
        print(msg, flush=True)
        if log_fp is not None:
            log_fp.write(msg + "\n")
            log_fp.flush()

    try:
        preflight = run_preflight_probes(device=args.device, require_fla=require_fla)
        _emit("\n=== MI300X Preflight ===")
        _emit(json.dumps(preflight, indent=2))

        ufp8_bs = min(grid, key=lambda c: c.batch_size).batch_size if grid else 2
        ufp8_sl = min(grid, key=lambda c: c.seq_len).seq_len if grid else 16
        ufp8 = bench_ufp8_unpack(
            batch_size=ufp8_bs,
            seq_len=ufp8_sl,
            steps=args.steps,
            warmup=args.warmup,
            device=args.device,
        )
        _emit("\n=== UFP8 Unpack Microbenchmark ===")
        _emit(f"  tok/s={ufp8['tok_s']:.1f} (B={ufp8['batch_size']}, T={ufp8['seq_len']})")
        _emit(f"\n=== Running {len(grid)} Benchmark Configs ===")

        def _on_result(idx: int, total: int, r: dict[str, Any]) -> None:
            mep_val = r["min_per_epoch"]
            mep = f"{mep_val:.2f}" if mep_val is not None and math.isfinite(mep_val) else "N/A"
            _emit(
                f"[{idx}/{total}] {r['mode']} B={r['batch_size']} T={r['seq_len']} "
                f"compile={r['compile_mode']} sdpa={r['sdpa_backend']} loss={r['stage1_loss']} "
                f"opt={r['optimizer']} -> tok/s={r['tok_s']:.1f} min/epoch={mep} "
                f"peak_vram_gb={r['peak_vram_gb']:.2f} status={r['status']}"
            )

        results = run_benchmark_sweep(
            grid,
            steps=args.steps,
            warmup=args.warmup,
            device=args.device,
            require_fla=require_fla,
            on_result=_on_result,
        )
        recommendations = build_recommendations(results)

        _emit(f"\n=== MI300X Leaderboard (target <= {TARGET_MIN_PER_EPOCH:.1f} min/epoch, >= {TARGET_TOK_S:,.0f} tok/s) ===")
        _emit(format_leaderboard(results))
        _emit("\n=== Recommended CLI Flags ===")
        _emit(f"  Stage 1: {recommendations['stage1']['cli_flags']}")
        _emit(f"  QAT:     {recommendations['qat']['cli_flags']}")

        if args.out_json:
            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "preflight": preflight,
                "ufp8_unpack": ufp8,
                "results": results,
                "recommendations": recommendations,
            }
            out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

        return 0
    finally:
        if log_fp is not None:
            log_fp.close()


if __name__ == "__main__":
    raise SystemExit(main())
