"""Standalone MI300X training pipeline: stage1_bf16 -> qat -> cooldown_export."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch.optim import AdamW

from mi300x_training.mi300x_dataset import Full205VRAMDataset
from mi300x_training.model_mi300x import (
    BASE_VOCAB_SIZE,
    VALID_VOCAB_PADS,
    BatchedMuon,
    MI300XOptimizers,
    build_mi300x_transformer,
    calibrate_qat_scales,
    compute_stage1_liger_loss,
    compute_stage1_loss,
    configure_mi300x_env,
    export_static15_weights,
    load_checkpoint_into_model,
    patch_mi300x_sdpa,
    slice_vocab_pad_state,
    _pad_vocab_tensor,
)
from pysrc.model import Transformer
from pysrc.quantization import Quantize


@dataclass(slots=True)
class _AdamWOnlyWrapper:
    """Adapter matching MI300XOptimizers interface when --optimizer adamw is chosen."""

    adamw: AdamW
    base_adamw_lr: float
    second_order: None = None

    def step(self) -> None:
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(self, multiplier: float) -> None:
        for group in self.adamw.param_groups:
            group["lr"] = multiplier * self.base_adamw_lr


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MI300X Stage-1 BF16 -> QAT -> Cooldown Export")
    p.add_argument(
        "--mode",
        choices=("stage1_bf16", "qat", "cooldown_export", "all"),
        default="all",
    )
    p.add_argument("--data-dir", type=str, default="data/priors_205")
    p.add_argument("--out-dir", type=str, default="checkpoints/mi300x")
    p.add_argument("--init-ckpt", type=str, default="models/6m.tch")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--bench-json", type=str, default=None)

    p.add_argument("--stage1-epochs", type=int, default=1)
    p.add_argument("--qat-epochs", type=int, default=1)
    p.add_argument("--cooldown-epochs", type=int, default=1)

    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--compile-mode", type=str, default=None)
    p.add_argument("--sdpa", "--sdpa-backend", dest="sdpa", type=str, default=None)
    p.add_argument("--vocab-pad", type=int, default=None)
    p.add_argument(
        "--loss-mode",
        choices=("ce_205", "ce_208", "ce_256", "liger_205"),
        default=None,
    )
    p.add_argument("--optimizer", choices=("batched_muon", "adamw"), default=None)

    p.add_argument("--lr", type=float, default=1.5e-5)
    p.add_argument("--adamw-lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.025)
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--cal-steps", type=int, default=64)
    p.add_argument("--total-steps", type=int, default=None)

    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--log-file", type=str, default=None)
    p.add_argument("--dev-tokens", type=int, default=0)
    p.add_argument("--strata-eval-json", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--no-require-fla", action="store_true")
    p.add_argument("--verify-cpp-bin", type=str, default=None)
    return p.parse_args(argv)


def _loss_mode_to_vocab(loss_mode: str) -> int:
    return {"ce_205": 205, "ce_208": 208, "ce_256": 256, "liger_205": 205}[loss_mode]


def resolve_stage_configs(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Resolve Stage-1 and QAT/Cooldown configs from --bench-json + explicit CLI overrides."""
    bench_s1: dict[str, Any] = {}
    bench_qat: dict[str, Any] = {}
    if args.bench_json:
        payload = json.loads(Path(args.bench_json).read_text(encoding="utf-8"))
        recs = payload.get("recommendations", {})
        if isinstance(recs.get("stage1"), dict) and isinstance(recs["stage1"].get("config"), dict):
            bench_s1 = recs["stage1"]["config"]
        if isinstance(recs.get("qat"), dict) and isinstance(recs["qat"].get("config"), dict):
            bench_qat = recs["qat"]["config"]

    def _pick(cli_val: Any, bench_dict: dict[str, Any], key: str, default: Any) -> Any:
        if cli_val is not None:
            return cli_val
        if key in bench_dict and bench_dict[key] is not None:
            return bench_dict[key]
        return default

    s1_loss = _pick(args.loss_mode, bench_s1, "stage1_loss", "ce_205")
    s1_vocab = _pick(args.vocab_pad, bench_s1, "vocab_pad", _loss_mode_to_vocab(s1_loss))
    if args.vocab_pad is None and args.loss_mode is not None:
        s1_vocab = _loss_mode_to_vocab(s1_loss)
    if s1_vocab not in VALID_VOCAB_PADS:
        raise ValueError(f"Invalid Stage-1 vocab_pad={s1_vocab}; expected {VALID_VOCAB_PADS}")
    if s1_loss == "liger_205" and s1_vocab != BASE_VOCAB_SIZE:
        raise ValueError("liger_205 requires vocab_pad == 205")

    stage1_cfg = {
        "batch_size": int(_pick(args.batch_size, bench_s1, "batch_size", 128)),
        "seq_len": int(_pick(args.seq_len, bench_s1, "seq_len", 1024)),
        "compile_mode": str(_pick(args.compile_mode, bench_s1, "compile_mode", "off")),
        "sdpa_backend": str(_pick(args.sdpa, bench_s1, "sdpa_backend", "auto")),
        "vocab_pad": int(s1_vocab),
        "loss_mode": str(s1_loss),
        "optimizer": str(_pick(args.optimizer, bench_s1, "optimizer", "batched_muon")),
    }

    qat_cfg = {
        "batch_size": int(_pick(args.batch_size, bench_qat, "batch_size", stage1_cfg["batch_size"])),
        "seq_len": int(_pick(args.seq_len, bench_qat, "seq_len", stage1_cfg["seq_len"])),
        "compile_mode": "off",  # Strictly disabled when quantize=True
        "sdpa_backend": str(_pick(args.sdpa, bench_qat, "sdpa_backend", stage1_cfg["sdpa_backend"])),
        "vocab_pad": BASE_VOCAB_SIZE,
        "loss_mode": "ce_205",
        "optimizer": str(_pick(args.optimizer, bench_qat, "optimizer", stage1_cfg["optimizer"])),
    }

    return {"stage1": stage1_cfg, "qat": qat_cfg, "cooldown": dict(qat_cfg)}


def compute_lr_multiplier(
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    """Short linear warmup at step 0 only, then smooth global cosine decay to min_lr_ratio."""
    total = max(1, int(total_steps))
    eff_warmup = min(int(warmup_steps), max(1, total // 4)) if warmup_steps > 0 else 0
    if eff_warmup > 0 and global_step < eff_warmup:
        return float(global_step + 1) / float(eff_warmup)
    denom = max(1, total - 1 - eff_warmup)
    progress = min(max((global_step - eff_warmup) / float(denom), 0.0), 1.0)
    return float(min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress)))


def _build_optimizers(
    model: Transformer,
    optimizer_name: str,
    lr: float,
    adamw_lr: float,
    is_qat: bool,
) -> MI300XOptimizers | _AdamWOnlyWrapper:
    """Build BatchedMuon+AdamW or AdamW-only, placing Quantize.scale in a weight_decay=0.0 group."""
    scale_params: list[Parameter] = []
    scale_ids: set[int] = set()
    if is_qat:
        for mod in model.modules():
            if isinstance(mod, Quantize):
                scale_params.append(mod.scale)
                scale_ids.add(id(mod.scale))

    block_params = list(model.blocks.parameters())
    use_cuda = any(p.is_cuda for p in model.parameters())

    if optimizer_name == "batched_muon":
        muon_params = [p for p in block_params if p.ndim == 2 and id(p) not in scale_ids]
        muon_ids = {id(p) for p in muon_params}
        adamw_non_scale = [
            p for p in model.parameters() if id(p) not in muon_ids and id(p) not in scale_ids
        ]
        decay_params = [p for p in adamw_non_scale if p.ndim > 1]
        no_decay_params = [p for p in adamw_non_scale if p.ndim <= 1]
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": 0.1, "name": "decay"})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0, "name": "no_decay"})
        if scale_params:
            groups.append({"params": scale_params, "weight_decay": 0.0, "name": "quant_scales"})
        return MI300XOptimizers(
            second_order=BatchedMuon(
                muon_params,
                lr=lr,
                momentum=0.95,
                weight_decay=0.1,
                adjust_lr_fn="match_rms_adamw",
            ),
            adamw=AdamW(groups, lr=adamw_lr, betas=(0.9, 0.95), fused=use_cuda),
            base_muon_lr=lr,
            base_adamw_lr=adamw_lr,
        )

    if optimizer_name == "adamw":
        adamw_non_scale = [p for p in model.parameters() if id(p) not in scale_ids]
        decay_params = [p for p in adamw_non_scale if p.ndim > 1]
        no_decay_params = [p for p in adamw_non_scale if p.ndim <= 1]
        groups = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": 0.1, "name": "decay"})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0, "name": "no_decay"})
        if scale_params:
            groups.append({"params": scale_params, "weight_decay": 0.0, "name": "quant_scales"})
        return _AdamWOnlyWrapper(
            adamw=AdamW(groups, lr=adamw_lr, betas=(0.9, 0.95), fused=use_cuda),
            base_adamw_lr=adamw_lr,
        )

    raise ValueError(f"Unknown optimizer: {optimizer_name}")


def _extract_named_opt_states(
    model: Transformer,
    opts: MI300XOptimizers | _AdamWOnlyWrapper,
    slice_to_base_vocab: bool = False,
) -> tuple[dict[str, dict[str, Tensor]], dict[str, dict[str, Any]]]:
    """Extract BatchedMuon and AdamW states keyed by parameter name (slicing vocab > 205 if requested)."""
    id_to_name = {id(p): name for name, p in model.named_parameters()}
    muon_named: dict[str, dict[str, Tensor]] = {}
    adamw_named: dict[str, dict[str, Any]] = {}

    if opts.second_order is not None:
        for group in opts.second_order.param_groups:
            for p in group["params"]:
                name = id_to_name.get(id(p))
                st = opts.second_order.state.get(p)
                if name and st and "momentum_buffer" in st:
                    muon_named[name] = {"momentum_buffer": st["momentum_buffer"].detach().cpu().clone()}

    sliced_vocab: dict[str, dict[str, Tensor]] = {}
    if slice_to_base_vocab and model.cfg.vocabulary_size > BASE_VOCAB_SIZE:
        _, sliced_vocab = slice_vocab_pad_state(
            model.state_dict(),
            adamw_optimizer=opts.adamw,
            model=model,
            vocab_size=BASE_VOCAB_SIZE,
        )

    for group in opts.adamw.param_groups:
        for p in group["params"]:
            name = id_to_name.get(id(p))
            st = opts.adamw.state.get(p)
            if not name or not st:
                continue
            entry: dict[str, Any] = {}
            if "step" in st:
                step_val = st["step"]
                entry["step"] = step_val.detach().cpu().clone() if isinstance(step_val, Tensor) else step_val
            for key in ("exp_avg", "exp_avg_sq"):
                if name in sliced_vocab and key in sliced_vocab[name]:
                    entry[key] = sliced_vocab[name][key].detach().cpu().clone()
                elif key in st and isinstance(st[key], Tensor):
                    entry[key] = st[key].detach().cpu().clone()
            adamw_named[name] = entry

    return muon_named, adamw_named


def _restore_named_opt_states(
    model: Transformer,
    opts: MI300XOptimizers | _AdamWOnlyWrapper,
    muon_named: dict[str, dict[str, Tensor]],
    adamw_named: dict[str, dict[str, Any]],
) -> None:
    """Restore BatchedMuon and AdamW states by parameter name."""
    id_to_name = {id(p): name for name, p in model.named_parameters()}

    if opts.second_order is not None:
        for group in opts.second_order.param_groups:
            for p in group["params"]:
                name = id_to_name.get(id(p))
                if name and name in muon_named:
                    buf = muon_named[name]["momentum_buffer"]
                    if buf.shape == p.shape:
                        opts.second_order.state[p] = {
                            "momentum_buffer": buf.to(device=p.device, dtype=torch.float32).clone()
                        }

    for group in opts.adamw.param_groups:
        for p in group["params"]:
            name = id_to_name.get(id(p))
            if not name or name not in adamw_named:
                continue
            src = adamw_named[name]
            ea = src.get("exp_avg")
            eas = src.get("exp_avg_sq")
            if ea is None or eas is None or ea.shape != p.shape or eas.shape != p.shape:
                continue
            dst_state: dict[str, Any] = {
                "exp_avg": ea.to(device=p.device, dtype=p.dtype).clone(),
                "exp_avg_sq": eas.to(device=p.device, dtype=p.dtype).clone(),
            }
            if "step" in src:
                step_val = src["step"]
                is_fused = bool(opts.adamw.defaults.get("fused", False))
                step_device = p.device if is_fused else torch.device("cpu")
                if isinstance(step_val, Tensor):
                    dst_state["step"] = step_val.to(device=step_device).clone()
                elif is_fused:
                    dst_state["step"] = torch.tensor(float(step_val), device=step_device)
                else:
                    dst_state["step"] = step_val
            opts.adamw.state[p] = dst_state


def _scales_uninitialized(model: Transformer) -> bool:
    scales = [mod.scale for mod in model.modules() if isinstance(mod, Quantize)]
    if not scales:
        return False
    return all(bool(torch.all(s == 0).item()) for s in scales)


def _pad_priors_if_needed(pri: Tensor, target_vocab: int) -> Tensor:
    if pri.size(-1) == target_vocab:
        return pri
    return F.pad(pri, (0, target_vocab - pri.size(-1)))


@torch.no_grad()
def _eval_batches_bpt(
    model: Transformer,
    batches: Any,
    device: torch.device,
) -> float:
    """Evaluate a sequence of (inp, out, msk, pri) batches in bits-per-token (loss / ln(2))."""
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    total_tokens = torch.zeros((), device=device, dtype=torch.float32)
    for inp, out, msk, pri in batches:
        pri_in = _pad_priors_if_needed(pri, model.cfg.vocabulary_size)
        if model.cfg.vocabulary_size > BASE_VOCAB_SIZE:
            act = model.compute_last_activation(
                input_tokens=inp, priors=pri_in, cumulative_sequence_lengths=None
            )
            logits = model.last_activation_to_logits(act, priors=pri_in)
            loss = compute_stage1_loss(logits, out, msk, vocab_size=BASE_VOCAB_SIZE)
        else:
            loss = model(
                input_tokens=inp,
                priors=pri,
                loss_mask=msk,
                output_tokens=out,
                cumulative_sequence_lengths=None,
            )
        total_loss = total_loss + loss.to(torch.float32)
        total_tokens = total_tokens + msk.sum().to(torch.float32)

    denom = max(float(total_tokens.item()), 1.0)
    return float(total_loss.item()) / denom / math.log(2.0)


@torch.no_grad()
def evaluate_dev_bpt(
    model: Transformer,
    dataset: Full205VRAMDataset,
    device: torch.device,
) -> float | None:
    """Evaluate dev split in bits-per-token (loss / ln(2)) without updating weights."""
    if dataset.n_dev_windows == 0:
        return None
    was_training = model.training
    model.eval()
    try:
        return _eval_batches_bpt(model, dataset.iter_dev(), device)
    finally:
        model.train(was_training)


@torch.no_grad()
def _evaluate_dev(
    model: Transformer,
    dataset: Full205VRAMDataset,
    device: torch.device,
) -> tuple[float | None, dict[str, float] | None]:
    """Evaluate stratified Dev (S0..S4) if configured, otherwise fallback to tail dev_tokens."""
    if not getattr(dataset, "has_strata_dev", False):
        return evaluate_dev_bpt(model, dataset, device), None

    was_training = model.training
    model.eval()
    strata_bpt: dict[str, float] = {}
    weighted_num = 0.0
    weighted_den = 0.0
    try:
        for name, weight, batches in dataset.iter_dev_strata():
            if not batches:
                continue
            bpt_s = _eval_batches_bpt(model, batches, device)
            strata_bpt[name] = bpt_s
            weighted_num += weight * bpt_s
            weighted_den += weight
    finally:
        model.train(was_training)

    if not strata_bpt or weighted_den <= 0.0:
        return None, None
    return weighted_num / weighted_den, strata_bpt


class _TrainLogger:
    """Dual stdout (unbuffered) + persistent train.log + structured metrics.jsonl logger."""

    def __init__(self, log_path: Path, metrics_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fp = open(log_path, "a", buffering=1, encoding="utf-8")
        self._metrics_fp = open(metrics_path, "a", buffering=1, encoding="utf-8")

    def log(self, msg: str) -> None:
        print(msg, flush=True)
        self._log_fp.write(msg + "\n")
        self._log_fp.flush()

    def metric(self, record: dict[str, Any]) -> None:
        self._metrics_fp.write(json.dumps(record, allow_nan=False) + "\n")
        self._metrics_fp.flush()

    def close(self) -> None:
        self._log_fp.close()
        self._metrics_fp.close()


def _peak_vram_gb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
    return 0.0


def _save_checkpoint(
    path: Path,
    model: Transformer,
    opts: MI300XOptimizers | _AdamWOnlyWrapper,
    global_step: int,
    total_steps: int,
    mode: str,
    epoch: int,
    last_lr_mult: float,
    step_in_epoch: int = 0,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    muon_sd = opts.second_order.state_dict() if opts.second_order is not None else None
    muon_named, adamw_named = _extract_named_opt_states(model, opts, slice_to_base_vocab=False)
    payload = {
        "model": model.state_dict(),
        "muon": muon_sd,
        "adamw": opts.adamw.state_dict(),
        "muon_named": muon_named,
        "adamw_named": adamw_named,
        "global_step": int(global_step),
        "total_steps": int(total_steps),
        "vocab_pad": int(model.cfg.vocabulary_size),
        "stage": mode,
        "mode": mode,
        "epoch": int(epoch),
        "step_in_epoch": int(step_in_epoch),
        "last_lr_mult": float(last_lr_mult),
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _run_stage(
    *,
    stage_name: str,
    epochs: int,
    model: Transformer,
    opts: MI300XOptimizers | _AdamWOnlyWrapper,
    dataset: Full205VRAMDataset,
    cfg: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    global_step: int,
    total_steps: int,
    last_lr_mult: float,
    logger: _TrainLogger,
    run_t0: float,
    start_global_step: int,
    resume_epoch: int = 1,
    resume_step_in_epoch: int = 0,
) -> tuple[int, float]:
    """Run `epochs` of training for one stage, saving `{stage_name}_ep{e}.tch` after each epoch."""
    is_qat = stage_name in ("qat", "cooldown_export")
    compile_mode = "off" if is_qat else cfg["compile_mode"]

    def _forward_loss(inp: Tensor, out: Tensor, msk: Tensor, pri: Tensor) -> Tensor:
        pri_in = _pad_priors_if_needed(pri, model.cfg.vocabulary_size)
        if not is_qat and cfg["loss_mode"] == "liger_205":
            act = model.compute_last_activation(
                input_tokens=inp, priors=pri_in, cumulative_sequence_lengths=None
            )
            return compute_stage1_liger_loss(model, act, out, msk, vocab_size=BASE_VOCAB_SIZE)
        if model.cfg.vocabulary_size > BASE_VOCAB_SIZE:
            act = model.compute_last_activation(
                input_tokens=inp, priors=pri_in, cumulative_sequence_lengths=None
            )
            logits = model.last_activation_to_logits(act, priors=pri_in)
            return compute_stage1_loss(logits, out, msk, vocab_size=BASE_VOCAB_SIZE)
        return model(
            input_tokens=inp,
            priors=pri,
            loss_mask=msk,
            output_tokens=out,
            cumulative_sequence_lengths=None,
        )

    compiled_forward = (
        torch.compile(_forward_loss, mode=compile_mode) if compile_mode != "off" else _forward_loss
    )

    model.train()
    for ep in range(resume_epoch, epochs + 1):
        loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        tok_acc = torch.zeros((), device=device, dtype=torch.float32)
        win_loss_acc = torch.zeros((), device=device, dtype=torch.float32)
        win_tok_acc = torch.zeros((), device=device, dtype=torch.float32)
        t0 = time.perf_counter()
        win_t0 = t0

        for step_idx, (inp, out, msk, pri) in enumerate(dataset.iter_epoch(ep - 1)):
            if ep == resume_epoch and step_idx < resume_step_in_epoch:
                continue
            last_lr_mult = compute_lr_multiplier(
                global_step=global_step,
                total_steps=total_steps,
                warmup_steps=args.warmup_steps,
                min_lr_ratio=args.min_lr_ratio,
            )
            opts.set_lr_multiplier(last_lr_mult)
            opts.zero_grad(set_to_none=True)

            loss = compiled_forward(inp, out, msk, pri)
            if not torch.isfinite(loss).all():
                raise RuntimeError(
                    f"[{stage_name}] Non-finite loss at ep={ep} step={global_step}: {loss.item()}"
                )
            denom = msk.sum().clamp_min(1)
            (loss / denom).backward()
            opts.step()
            if is_qat:
                with torch.no_grad():
                    for mod in model.modules():
                        if isinstance(mod, Quantize):
                            mod.scale.clamp_(min=1e-6)

            loss_det = loss.detach().to(torch.float32)
            tok_det = denom.to(torch.float32)
            loss_acc = loss_acc + loss_det
            tok_acc = tok_acc + tok_det
            win_loss_acc = win_loss_acc + loss_det
            win_tok_acc = win_tok_acc + tok_det
            global_step += 1

            if args.log_every > 0 and (step_idx + 1) % args.log_every == 0:
                now = time.perf_counter()
                win_elapsed = max(now - win_t0, 1e-9)
                elapsed_s = max(now - run_t0, 1e-9)
                steps_done = max(1, global_step - start_global_step)
                eta_s = max(0, total_steps - global_step) * (elapsed_s / steps_done)
                w_loss = float(win_loss_acc.item())
                w_tok = max(float(win_tok_acc.item()), 1.0)
                avg_loss = w_loss / w_tok
                bpt = avg_loss / math.log(2.0)
                tok_s = w_tok / win_elapsed
                lr_val = args.lr * last_lr_mult
                vram_gb = _peak_vram_gb(device)
                logger.log(
                    f"[{stage_name}] ep={ep}/{epochs} step={global_step}/{total_steps} "
                    f"bpt={bpt:.4f} loss={avg_loss:.4f} lr={lr_val:.3e} tok/s={tok_s:.1f} "
                    f"elapsed={elapsed_s:.1f}s eta={eta_s:.1f}s vram={vram_gb:.2f}GB"
                )
                logger.metric(
                    {
                        "event": "step",
                        "stage": stage_name,
                        "ep": ep,
                        "step": global_step,
                        "total_steps": total_steps,
                        "bpt": round(bpt, 6),
                        "loss": round(avg_loss, 6),
                        "lr": lr_val,
                        "tok_s": round(tok_s, 2),
                        "elapsed_s": round(elapsed_s, 2),
                        "eta_s": round(eta_s, 2),
                        "peak_vram_gb": vram_gb,
                    }
                )
                win_loss_acc.zero_()
                win_tok_acc.zero_()
                win_t0 = now

            if args.save_every > 0 and (step_idx + 1) % args.save_every == 0:
                mid_path = out_dir / f"{stage_name}_latest_step.tch"
                _save_checkpoint(
                    mid_path,
                    model,
                    opts,
                    global_step,
                    total_steps,
                    stage_name,
                    ep,
                    last_lr_mult,
                    step_in_epoch=step_idx + 1,
                )
                logger.log(f"[{stage_name}] ep={ep} step={global_step} saved {mid_path}")
                logger.metric(
                    {
                        "event": "checkpoint",
                        "stage": stage_name,
                        "ep": ep,
                        "step_in_epoch": step_idx + 1,
                        "step": global_step,
                        "path": str(mid_path),
                    }
                )

            if args.eval_every > 0 and (step_idx + 1) % args.eval_every == 0:
                dev_bpt, strata_bpt = _evaluate_dev(model, dataset, device)
                if dev_bpt is not None:
                    if strata_bpt:
                        strata_summary = " ".join(
                            f"{name.split('_', 1)[0]}={val:.4f}"
                            for name, val in strata_bpt.items()
                        )
                        logger.log(
                            f"[{stage_name}] ep={ep} step={global_step} dev_bpt={dev_bpt:.4f} ({strata_summary})"
                        )
                        logger.metric(
                            {
                                "event": "eval",
                                "stage": stage_name,
                                "ep": ep,
                                "step": global_step,
                                "dev_bpt": round(dev_bpt, 6),
                                "strata": {k: round(v, 6) for k, v in strata_bpt.items()},
                            }
                        )
                    else:
                        logger.log(f"[{stage_name}] ep={ep} step={global_step} dev_bpt={dev_bpt:.4f}")
                        logger.metric(
                            {
                                "event": "eval",
                                "stage": stage_name,
                                "ep": ep,
                                "step": global_step,
                                "dev_bpt": round(dev_bpt, 6),
                            }
                        )

        elapsed = max(time.perf_counter() - t0, 1e-9)
        train_bpt = float(loss_acc.item()) / max(float(tok_acc.item()), 1.0) / math.log(2.0)
        tok_s = float(tok_acc.item()) / elapsed
        vram_gb = _peak_vram_gb(device)
        logger.log(
            f"[{stage_name}] ep={ep}/{epochs} step={global_step}/{total_steps} "
            f"train_bpt={train_bpt:.4f} lr_mult={last_lr_mult:.4f} tok/s={tok_s:.1f} vram={vram_gb:.2f}GB"
        )
        logger.metric(
            {
                "event": "epoch",
                "stage": stage_name,
                "ep": ep,
                "step": global_step,
                "total_steps": total_steps,
                "train_bpt": round(train_bpt, 6),
                "lr_mult": round(last_lr_mult, 6),
                "tok_s": round(tok_s, 2),
                "peak_vram_gb": vram_gb,
            }
        )

        ckpt_path = out_dir / f"{stage_name}_ep{ep}.tch"
        _save_checkpoint(ckpt_path, model, opts, global_step, total_steps, stage_name, ep, last_lr_mult)

    if compile_mode != "off":
        torch._dynamo.reset()

    return global_step, last_lr_mult


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_mi300x_env()
    cfgs = resolve_stage_configs(args)

    device = torch.device(args.device)
    require_fla = not args.no_require_fla
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else (out_dir / "train.log")
    metrics_path = out_dir / "metrics.jsonl"
    logger = _TrainLogger(log_path, metrics_path)
    adamw_lr = args.adamw_lr if args.adamw_lr is not None else args.lr

    try:
        if args.mode == "all":
            stages = ["stage1_bf16", "qat", "cooldown_export"]
        else:
            stages = [args.mode]

        # Build datasets per unique (batch_size, seq_len) to reuse VRAM when identical
        ds_cache: dict[tuple[int, int], Full205VRAMDataset] = {}

        def _get_dataset(bs: int, sl: int) -> Full205VRAMDataset:
            key = (bs, sl)
            if key not in ds_cache:
                ds_cache[key] = Full205VRAMDataset(
                    data_dir=args.data_dir,
                    seq_len=sl,
                    batch_size=bs,
                    device=device,
                    prior_dtype=torch.bfloat16,
                    seed=args.seed,
                    dev_tokens=args.dev_tokens,
                    strata_eval_json=args.strata_eval_json,
                )
            return ds_cache[key]

        stage_epochs_map = {
            "stage1_bf16": args.stage1_epochs,
            "qat": args.qat_epochs,
            "cooldown_export": args.cooldown_epochs,
        }
        stage_cfg_key = {
            "stage1_bf16": "stage1",
            "qat": "qat",
            "cooldown_export": "cooldown",
        }

        if args.total_steps is not None:
            total_steps = int(args.total_steps)
        else:
            stage_steps = 0
            for st in stages:
                sc = cfgs[stage_cfg_key[st]]
                ds = _get_dataset(sc["batch_size"], sc["seq_len"])
                stage_steps += len(ds) * stage_epochs_map[st]
            total_steps = max(1, stage_steps)

        global_step = 0
        last_lr_mult = 1.0
        prev_model: Transformer | None = None
        prev_opts: MI300XOptimizers | _AdamWOnlyWrapper | None = None

        resume_payload: dict[str, Any] | None = None
        if args.resume:
            loaded = torch.load(args.resume, map_location="cpu", weights_only=True)
            if isinstance(loaded, dict) and "model" in loaded:
                resume_payload = loaded
                global_step = int(loaded.get("global_step", 0))
                if args.total_steps is None:
                    loaded_total = int(loaded.get("total_steps", 0))
                    if global_step >= loaded_total:
                        total_steps = global_step + max(1, stage_steps)
                    else:
                        total_steps = max(total_steps, loaded_total)

        start_global_step = global_step
        run_t0 = time.perf_counter()

        for idx, st in enumerate(stages):
            sc = cfgs[stage_cfg_key[st]]
            is_qat = st in ("qat", "cooldown_export")
            patch_mi300x_sdpa(backend=sc["sdpa_backend"])
            ds = _get_dataset(sc["batch_size"], sc["seq_len"])

            logger.log(
                f"[{st}] starting stage (B={sc['batch_size']}, T={sc['seq_len']}, "
                f"vocab_pad={sc['vocab_pad']}, loss={sc['loss_mode']}, opt={sc['optimizer']}, "
                f"compile={'off' if is_qat else sc['compile_mode']}, sdpa={sc['sdpa_backend']})"
            )
            logger.metric({"event": "stage_start", "stage": st, "step": global_step, **sc})

            model = build_mi300x_transformer(
                quantize=is_qat,
                activation_dtype=torch.bfloat16,
                attention_dtype=torch.bfloat16,
                logit_dtype=torch.float32,
                vocab_pad=sc["vocab_pad"],
                require_fla=require_fla,
            ).to(device)

            muon_named: dict[str, dict[str, Tensor]] = {}
            adamw_named: dict[str, dict[str, Any]] = {}

            if idx == 0:
                if resume_payload is not None:
                    raw_sd = dict(resume_payload["model"])
                    muon_named = resume_payload.get("muon_named", {})
                    adamw_named = dict(resume_payload.get("adamw_named", {}))
                    if is_qat and resume_payload.get("vocab_pad", BASE_VOCAB_SIZE) > BASE_VOCAB_SIZE:
                        raw_sd, _ = slice_vocab_pad_state(raw_sd, vocab_size=BASE_VOCAB_SIZE)
                        vocab_axes = {
                            "embedding.weight": 0,
                            "prior_embedding.weight": 1,
                            "unembedding.weight": 0,
                        }
                        for vkey, vdim in vocab_axes.items():
                            if vkey in adamw_named:
                                entry = dict(adamw_named[vkey])
                                for m_name in ("exp_avg", "exp_avg_sq"):
                                    t = entry.get(m_name)
                                    if isinstance(t, Tensor) and t.size(vdim) > BASE_VOCAB_SIZE:
                                        entry[m_name] = t.narrow(vdim, 0, BASE_VOCAB_SIZE).clone()
                                adamw_named[vkey] = entry
                    elif not is_qat and model.cfg.vocabulary_size > BASE_VOCAB_SIZE:
                        for vkey, vdim in (
                            ("embedding.weight", 0),
                            ("prior_embedding.weight", 1),
                            ("unembedding.weight", 0),
                        ):
                            if vkey in raw_sd and raw_sd[vkey].size(vdim) < model.cfg.vocabulary_size:
                                raw_sd[vkey] = _pad_vocab_tensor(raw_sd[vkey], model.cfg.vocabulary_size, dim=vdim)
                    missing, unexpected = model.load_state_dict(raw_sd, strict=False)
                    if unexpected:
                        raise RuntimeError(f"Unexpected keys loading resume checkpoint: {unexpected}")
                    if any(not k.endswith(".scale") for k in missing):
                        raise RuntimeError(f"Missing non-scale keys loading resume checkpoint: {missing}")
                elif args.resume:
                    load_checkpoint_into_model(model, args.resume, strict=not is_qat)
                elif args.init_ckpt:
                    load_checkpoint_into_model(model, args.init_ckpt, strict=not is_qat)
            else:
                assert prev_model is not None and prev_opts is not None
                muon_named, adamw_named = _extract_named_opt_states(
                    prev_model,
                    prev_opts,
                    slice_to_base_vocab=is_qat,
                )
                sd = prev_model.state_dict()
                if is_qat and prev_model.cfg.vocabulary_size > BASE_VOCAB_SIZE:
                    sd, _ = slice_vocab_pad_state(sd, vocab_size=BASE_VOCAB_SIZE)
                missing, unexpected = model.load_state_dict(sd, strict=False)
                if unexpected:
                    raise RuntimeError(f"Unexpected keys during stage transition to {st}: {unexpected}")
                if any(not k.endswith(".scale") for k in missing):
                    raise RuntimeError(f"Missing non-scale keys during stage transition to {st}: {missing}")
                del prev_model, prev_opts

            if is_qat and _scales_uninitialized(model):
                def _cal_batches():
                    ep_idx = 0
                    while True:
                        yield from ds.iter_epoch(ep_idx)
                        ep_idx += 1

                calibrate_qat_scales(
                    model,
                    _cal_batches(),
                    activation_steps=args.cal_steps,
                    device=device,
                )

            opts = _build_optimizers(model, sc["optimizer"], args.lr, adamw_lr, is_qat=is_qat)
            if muon_named or adamw_named:
                _restore_named_opt_states(model, opts, muon_named, adamw_named)

            resume_ep = 1
            resume_step_in_ep = 0
            if idx == 0 and resume_payload is not None:
                res_stage = resume_payload.get("stage") or resume_payload.get("mode")
                res_step_in_ep = int(resume_payload.get("step_in_epoch", 0))
                if res_stage == st and res_step_in_ep > 0:
                    resume_ep = int(resume_payload.get("epoch", 1))
                    resume_step_in_ep = res_step_in_ep

            global_step, last_lr_mult = _run_stage(
                stage_name=st,
                epochs=stage_epochs_map[st],
                model=model,
                opts=opts,
                dataset=ds,
                cfg=sc,
                args=args,
                device=device,
                out_dir=out_dir,
                global_step=global_step,
                total_steps=total_steps,
                last_lr_mult=last_lr_mult,
                logger=logger,
                run_t0=run_t0,
                start_global_step=start_global_step,
                resume_epoch=resume_ep,
                resume_step_in_epoch=resume_step_in_ep,
            )

            if st == "cooldown_export":
                raw_bin = out_dir / "static15_weights.bin"
                c2_bin = out_dir / "static15_weights_tierb.bin"
                c2_bytes = export_static15_weights(model, raw_bin, c2_bin, device="cpu")
                logger.log(f"[cooldown_export] Exported {c2_bin} ({c2_bytes} bytes, magic=FX2TFWC2)")
                logger.metric(
                    {
                        "event": "export",
                        "c2_path": str(c2_bin),
                        "c2_bytes": int(c2_bytes),
                        "magic": "FX2TFWC2",
                    }
                )
                if args.verify_cpp_bin:
                    subprocess.run([args.verify_cpp_bin, str(c2_bin)], check=True)

            prev_model = model
            prev_opts = opts

        return 0
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
