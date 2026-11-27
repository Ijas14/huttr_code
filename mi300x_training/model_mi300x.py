"""Standalone MI300X model builder, SDPA fastpath, BatchedMuon, QAT fp32 scales, and FX2TFWC2 export."""

from __future__ import annotations

import os
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Parameter
from torch.optim import AdamW, Optimizer

import pysrc.attention_function as af
import pysrc.model as pysrc_model
import pysrc.quantization as pysrc_quant
from pysrc.export_weights import export_weights
from pysrc.model import InitializeScales, MatmulQuantization, Transformer, TransformerConfig
from pysrc.quantization import Quantization, Quantize
from pysrc.weights_compress import MAGIC_V2, _entries_from_reference, write_tensor_file_v2

BASE_VOCAB_SIZE = 205
VALID_VOCAB_PADS = (205, 208, 256)
MAX_STATIC15_C2_BYTES = 2_940_000

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315

_orig_sdpa_attention_function = af.sdpa_attention_function
_sdpa_backend: Literal["flash", "efficient", "math", "auto"] = "auto"

_orig_quantize_forward = pysrc_quant.QuantizeFunction.forward
_orig_quantize_backward = pysrc_quant.QuantizeFunction.backward


def configure_mi300x_env() -> dict[str, str]:
    """Set ROCm/AOTriton env defaults without overriding user settings and probe device state."""
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    hip_version = str(getattr(torch.version, "hip", None) or "none")

    return {
        "cuda_available": str(cuda_ok),
        "device_name": device_name,
        "hip_version": hip_version,
        "torch_version": torch.__version__,
        "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"],
        "MIOPEN_FIND_MODE": os.environ["MIOPEN_FIND_MODE"],
    }


def _sdpa_kernel_context(backend: Literal["flash", "efficient", "math", "auto"]):
    if backend == "auto":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mapping = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    return sdpa_kernel(mapping[backend])


def patch_mi300x_sdpa(backend: Literal["flash", "efficient", "math", "auto"] = "auto") -> None:
    """Patch pysrc.attention_function.sdpa_attention_function for mask-free causal SDPA when T <= window_size."""
    global _sdpa_backend
    if backend not in ("flash", "efficient", "math", "auto"):
        raise ValueError(f"Unsupported SDPA backend: {backend}")
    _sdpa_backend = backend

    if getattr(af.sdpa_attention_function, "_mi300x_patched", False):
        return

    def sdpa_attention_function(args: af.AttentionFunctionArguments) -> Tensor:
        ws = args.window_size
        ws_covers_seq = ws is None or (isinstance(ws, int) and ws >= args.sequence_length)
        with _sdpa_kernel_context(_sdpa_backend):
            if args.cumulative_sequence_lengths is None and ws_covers_seq:
                return af.scaled_dot_product_attention(
                    query=args.queries.transpose(-2, -3),
                    key=args.keys.transpose(-2, -3),
                    value=args.values.transpose(-2, -3),
                    attn_mask=None,
                    scale=args.scale,
                    dropout_p=args.dropout,
                    is_causal=True,
                    enable_gqa=args.queries.size(-2) != args.keys.size(-2),
                ).transpose(-2, -3)
            return _orig_sdpa_attention_function(args)

    sdpa_attention_function._mi300x_patched = True  # type: ignore[attr-defined]
    af.sdpa_attention_function = sdpa_attention_function


class _MI300XQuantizeFunction(torch.autograd.Function):
    """Wraps QuantizeFunction so flat_scale gradients remain float32 under bf16 QAT."""

    @staticmethod
    def forward(
        ctx: Any,
        blocks: Tensor,
        flat_scale: Tensor,
        quant: Quantization,
        return_ints: bool,
    ) -> Tensor:
        ctx.scale_dtype = flat_scale.dtype
        return _orig_quantize_forward(ctx, blocks, flat_scale, quant, return_ints)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor, None, None]:
        (scaled_blocks,) = ctx.saved_tensors
        quant: Quantization = ctx.quant
        grad_dtype = grad_out.dtype
        grad_out = grad_out.to(quant.arithmetic_dtype)

        if quant.buckets == 2:
            too_small = scaled_blocks < -1
            too_big = 1 < scaled_blocks
            within_bounds = too_small.logical_not().logical_and(too_big.logical_not())
            grad_input = grad_out * within_bounds.type_as(grad_out)
            grad_flat_scale = (
                (grad_out * pysrc_quant.nonzero_sign(scaled_blocks)).sum(0).sum(-1)
                / sqrt(scaled_blocks.numel())
            )
        elif quant.buckets in (3, 4):
            n_levels, shift = pysrc_quant._stretched_elastic_params(quant.buckets)
            clip_val = pysrc_quant._STRETCHED_ELASTIC_CLIP_VAL
            qp_paper = (n_levels - shift) / n_levels
            qn_paper = -qp_paper
            too_small = scaled_blocks < -clip_val
            too_big = clip_val < scaled_blocks
            within_bounds = too_small.logical_not().logical_and(too_big.logical_not())
            grad_input = grad_out * within_bounds.type_as(grad_out)
            clamped = scaled_blocks.clamp(-clip_val, clip_val)
            rounded = ((clamped * n_levels - shift).round() + shift) / n_levels
            middle = rounded - scaled_blocks
            grad_flat_scale = (
                (
                    grad_out
                    * (
                        too_small.type_as(grad_out) * qn_paper
                        + too_big.type_as(grad_out) * qp_paper
                        + within_bounds.type_as(grad_out) * middle
                    )
                )
                .sum(0)
                .sum(-1)
                / sqrt(scaled_blocks.numel())
            )
        else:
            too_small = scaled_blocks < quant.qmin
            too_big = quant.qmax < scaled_blocks
            within_bounds = too_small.logical_not().logical_and(too_big.logical_not())
            grad_input = grad_out * within_bounds.type_as(grad_out)
            grad_flat_scale = (
                (
                    grad_out
                    * (
                        too_small.type_as(grad_out) * quant.qmin
                        + too_big.type_as(grad_out) * quant.qmax
                        + within_bounds.type_as(grad_out) * (scaled_blocks.round() - scaled_blocks)
                    )
                )
                .sum(0)
                .sum(-1)
                / sqrt(scaled_blocks.numel() * quant.qmax)
            )

        return grad_input.to(grad_dtype), grad_flat_scale.to(ctx.scale_dtype), None, None


def patch_quantize_function_fp32_scales() -> None:
    """Ensure QuantizeFunction keeps scale and grad_flat_scale in float32 during bf16 QAT."""
    if pysrc_quant.QuantizeFunction is not _MI300XQuantizeFunction:
        pysrc_quant.QuantizeFunction = _MI300XQuantizeFunction  # type: ignore[misc]


def _assert_fla_active() -> None:
    try:
        import fla  # noqa: F401
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "require_fla=True, but 'fla' is not installed; refusing slow reference fallback."
        ) from exc

    chunk_fn = getattr(pysrc_model, "chunk_kda", None)
    if (
        chunk_fn is None
        or getattr(chunk_fn, "__name__", None) != "chunk_kda"
        or getattr(chunk_fn, "__module__", "") == "pysrc.model"
    ):
        raise RuntimeError(
            "require_fla=True, but pysrc.model.chunk_kda is not backed by fla."
        )


def _patch_reference_rmsnorm_dtype() -> None:
    """When fla is absent, ensure pysrc.model.FusedRMSNormGated preserves input dtype (e.g. bfloat16)."""
    cls = getattr(pysrc_model, "FusedRMSNormGated", None)
    if cls is None or getattr(cls, "__module__", "") != "pysrc.model":
        return
    if getattr(cls.forward, "_mi300x_dtype_patched", False):
        return
    orig_forward = cls.forward

    def forward_preserving_dtype(self, x: Tensor, gate: Tensor) -> Tensor:
        return orig_forward(self, x, gate).to(gate.dtype)

    forward_preserving_dtype._mi300x_dtype_patched = True  # type: ignore[attr-defined]
    cls.forward = forward_preserving_dtype  # type: ignore[method-assign]


def build_mi300x_transformer(
    quantize: bool = False,
    activation_dtype: torch.dtype = torch.bfloat16,
    attention_dtype: torch.dtype = torch.bfloat16,
    logit_dtype: torch.dtype = torch.float32,
    vocab_pad: int = BASE_VOCAB_SIZE,
    require_fla: bool = True,
) -> Transformer:
    """Construct the exact 6m.tch Transformer for MI300X Stage-1 (optional vocab_pad) or QAT."""
    if require_fla:
        _assert_fla_active()
    else:
        _patch_reference_rmsnorm_dtype()
    if vocab_pad not in VALID_VOCAB_PADS:
        raise ValueError(f"vocab_pad must be one of {VALID_VOCAB_PADS}, got {vocab_pad}")
    if quantize and vocab_pad != BASE_VOCAB_SIZE:
        raise ValueError(f"vocab_pad={vocab_pad} > {BASE_VOCAB_SIZE} is strictly Stage-1-only (quantize=False)")
    if logit_dtype != torch.float32:
        raise ValueError(f"logit_dtype must be torch.float32 (got {logit_dtype})")

    if quantize:
        patch_quantize_function_fp32_scales()
        weight_quantization = Quantization(
            buckets=15,
            block_size=None,
            scale_dtype=torch.bfloat16,
            arithmetic_dtype=torch.float32,
            scale_init="scaled_max",
            epsilon=None,
        )
        activation_quantization = Quantization(
            buckets=256,
            block_size=None,
            scale_dtype=torch.bfloat16,
            arithmetic_dtype=torch.float32,
            scale_init="scaled_mean",
            epsilon=None,
        )
        matmul_quantization: MatmulQuantization | None = MatmulQuantization(
            weight=weight_quantization,
            activation=activation_quantization,
        )
    else:
        weight_quantization = None  # type: ignore[assignment]
        activation_quantization = None  # type: ignore[assignment]
        matmul_quantization = None

    cfg = TransformerConfig(
        vocabulary_size=vocab_pad,
        prior_embedding=True,
        prior_logit_mixing=False,
        max_variable_sequence_length=None,
        n_layers=12,
        attention_weight_sharing_pattern=list(range(12)),
        mlp_weight_sharing_pattern=list(range(12)),
        d_model=192,
        kimi_linear=[True, True, True, False] * 3,
        window_size=1024,
        window_size_multipliers=None,
        n_query_heads=3,
        n_key_value_heads=3,
        d_head=64,
        d_mla=None,
        rope_base=10_000,
        half_truncate_rope=False,
        query_key_norm=True,
        query_key_norm_gain=False,
        kimi_linear_d_head=64,
        kimi_linear_n_heads=3,
        kimi_linear_convolution_size=4,
        value_embedding_pattern=None,
        prior_value_embedding=False,
        attention_scale=None,
        d_mlp=768,
        activation_function="relu_squared",
        embedding_norm=True,
        prior_embedding_norm=True,
        skip_connections=True,
        token_embedding_connections=True,
        prior_embedding_connections=False,
        dropout=0.0,
        logit_softcap=15.0,
        prior_logprob_cap=-12.0,
        prior_embedding_on_logprobs=False,
        gradient_checkpointing=False,
        embedding_init="normal",
        prior_embedding_init="normal",
        up_init="kaiming_uniform",
        down_init="kaiming_uniform",
        convolution_init="kaiming_uniform",
        unembedding_init="kaiming_uniform",
        logit_mixing_head_init="zero",
        activation_dtype=activation_dtype,
        attention_dtype=attention_dtype,
        logit_dtype=logit_dtype,
        weight_dtype=torch.float32,
        mlp_quantization=matmul_quantization,
        attention_full_rank_quantization=matmul_quantization,
        attention_low_rank_quantization=matmul_quantization,
        qkv_quantization=activation_quantization if quantize else None,
        kimi_linear_full_rank_quantization=matmul_quantization,
        kimi_linear_low_rank_quantization=matmul_quantization,
        kimi_linear_beta_projection_quantization=None,
        kimi_linear_convolution_quantization=None,
        embedding_quantization=weight_quantization if quantize else None,
        prior_embedding_quantization=matmul_quantization,
        unembedding_quantization=matmul_quantization,
        logit_mixing_head_quantization=None,
        adamw_quantization_scales=True,
        attention_implementation="sdpa",
    )
    return Transformer(cfg)


def compute_stage1_loss(
    logits: Tensor,
    output_tokens: Tensor,
    loss_mask: Tensor,
    vocab_size: int = BASE_VOCAB_SIZE,
) -> Tensor:
    """Compute Stage-1 sum cross-entropy in float32, masking padded vocab logits > vocab_size to -inf."""
    if logits.size(-1) > vocab_size:
        logits = logits.clone()
        logits[..., vocab_size:] = -float("inf")
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        output_tokens.flatten().long(),
        reduction="none",
    )
    return torch.where(loss_mask.flatten().bool(), loss.to(torch.float32), 0.0).sum()


def compute_stage1_liger_loss(
    model: Transformer,
    last_activation: Tensor,
    output_tokens: Tensor,
    loss_mask: Tensor,
    vocab_size: int = BASE_VOCAB_SIZE,
) -> Tensor:
    """Stage-1-only LigerFusedLinearCrossEntropyLoss(softcap=15.0, ignore_index=-100, reduction='sum')."""
    if model.cfg.unembedding_quantization is not None:
        raise ValueError("LigerFusedLinearCrossEntropyLoss is strictly Stage-1-only (quantize=False)")
    if model.cfg.vocabulary_size != BASE_VOCAB_SIZE or vocab_size != BASE_VOCAB_SIZE:
        raise ValueError("LigerFusedLinearCrossEntropyLoss requires vocabulary_size == 205")
    if model.cfg.logit_softcap != 15.0 or model.cfg.prior_logit_mixing:
        raise ValueError("LigerFusedLinearCrossEntropyLoss requires logit_softcap=15.0 and prior_logit_mixing=False")

    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("liger_kernel is not installed in this environment") from exc

    loss_fn = LigerFusedLinearCrossEntropyLoss(
        softcap=15.0,
        ignore_index=-100,
        reduction="sum",
    )
    targets = torch.where(loss_mask.flatten().bool(), output_tokens.flatten().long(), -100)
    weight = model.unembedding.weight.type_as(last_activation)
    hidden = last_activation.view(-1, last_activation.size(-1))
    return loss_fn(weight, hidden, targets).to(torch.float32)


@torch.no_grad()
def batched_ns5_step(
    tensors: list[Tensor],
    steps: int = 5,
    eps: float = 1e-7,
) -> list[Tensor]:
    """Run 5-step Newton-Schulz orthogonalization in float32, grouped by 2D shape via torch.bmm."""
    if not tensors:
        return []

    outputs: list[Tensor | None] = [None] * len(tensors)
    groups: dict[tuple[int, int, torch.device], list[tuple[int, Tensor]]] = defaultdict(list)

    for idx, tensor in enumerate(tensors):
        if tensor.ndim != 2:
            raise ValueError(f"batched_ns5_step expects 2D tensors, got shape {tuple(tensor.shape)}")
        groups[(tensor.size(0), tensor.size(1), tensor.device)].append((idx, tensor))

    for (rows, cols, _dev), items in groups.items():
        stacked = torch.stack([t.to(torch.float32) for _, t in items], dim=0)
        norms = stacked.flatten(1).norm(dim=1).view(-1, 1, 1)
        x = stacked / (norms + eps)

        transposed = rows > cols
        if transposed:
            x = x.transpose(-2, -1).contiguous()

        for _ in range(steps):
            a_mat = torch.bmm(x, x.transpose(-2, -1))
            b_mat = _NS5_B * a_mat + _NS5_C * torch.bmm(a_mat, a_mat)
            x = _NS5_A * x + torch.bmm(b_mat, x)

        if transposed:
            x = x.transpose(-2, -1).contiguous()

        for batch_i, (orig_idx, _) in enumerate(items):
            outputs[orig_idx] = x[batch_i]

    return [out for out in outputs if out is not None]


class BatchedMuon(Optimizer):
    """Muon optimizer with batched FP32 NS5, decoupled weight decay, and RMS-matched LR scaling."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 5e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        adjust_lr_fn: Literal["original", "match_rms_adamw"] = "match_rms_adamw",
        ns_steps: int = 5,
        eps: float = 1e-7,
    ) -> None:
        if adjust_lr_fn not in ("original", "match_rms_adamw"):
            raise ValueError(f"Unknown adjust_lr_fn: {adjust_lr_fn}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            adjust_lr_fn=adjust_lr_fn,
            ns_steps=ns_steps,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            momentum: float = group["momentum"]
            weight_decay: float = group["weight_decay"]
            adjust_lr_fn: str = group["adjust_lr_fn"]
            ns_steps: int = group["ns_steps"]
            eps: float = group["eps"]

            active_params: list[Tensor] = []
            bufs: list[Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g, dtype=torch.float32)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g.to(torch.float32))
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                active_params.append(p)
                bufs.append(buf)

            if not active_params:
                continue

            updates = batched_ns5_step(bufs, steps=ns_steps, eps=eps)
            for p, u in zip(active_params, updates, strict=True):
                if adjust_lr_fn == "match_rms_adamw":
                    u = u * (max(1.0, u.size(0) / u.size(1)) ** 0.5)
                p.add_(u.to(p.dtype), alpha=-lr)

        return loss


@dataclass(frozen=True, slots=True)
class MI300XOptimizers:
    second_order: BatchedMuon
    adamw: AdamW
    base_muon_lr: float
    base_adamw_lr: float

    def step(self) -> None:
        self.second_order.step()
        self.adamw.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.second_order.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def set_lr_multiplier(self, multiplier: float) -> None:
        for group in self.second_order.param_groups:
            group["lr"] = multiplier * self.base_muon_lr
        for group in self.adamw.param_groups:
            group["lr"] = multiplier * self.base_adamw_lr


def make_mi300x_optimizers(
    model: Transformer,
    muon_lr: float = 5e-4,
    muon_wd: float = 0.1,
    muon_momentum: float = 0.95,
    adamw_lr: float = 3e-4,
    adamw_wd: float = 0.1,
    adamw_betas: tuple[float, float] = (0.9, 0.95),
) -> MI300XOptimizers:
    """Create BatchedMuon + AdamW with exact pysrc/optimizer.py parameter grouping."""
    adamw_parameters: list[Parameter] = list(model.embedding.parameters())
    if model.cfg.prior_embedding:
        adamw_parameters += list(model.prior_embedding.parameters())
    if model.cfg.prior_embedding_connections:
        adamw_parameters += list(model.initial_prior_embedding_coefficient.parameters())
    if model.cfg.prior_logit_mixing:
        adamw_parameters += list(model.logit_mixing_head.parameters())
    if model.cfg.value_embedding_pattern is not None:
        adamw_parameters += list(model.value_embeddings.parameters())
    if model.cfg.prior_value_embedding:
        adamw_parameters += list(model.prior_value_embeddings.parameters())
    adamw_parameters += list(model.unembedding.parameters())
    if model.cfg.skip_connections:
        adamw_parameters += list(model.skip_connection_weights.parameters())

    block_params = list(model.blocks.parameters())
    assert all(p.ndim <= 2 for p in block_params)
    muon_parameters = [p for p in block_params if p.ndim == 2]
    adamw_parameters += [p for p in block_params if p.ndim != 2]

    assert len(muon_parameters) + len(adamw_parameters) == len(list(model.parameters()))
    assert {id(p) for p in muon_parameters}.isdisjoint({id(p) for p in adamw_parameters})

    decay_params = [p for p in adamw_parameters if p.ndim > 1]
    no_decay_params = [p for p in adamw_parameters if p.ndim <= 1]
    adamw_groups = []
    if decay_params:
        adamw_groups.append({"params": decay_params, "weight_decay": adamw_wd})
    if no_decay_params:
        adamw_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    use_fused = any(p.is_cuda for p in adamw_parameters)
    return MI300XOptimizers(
        second_order=BatchedMuon(
            muon_parameters,
            lr=muon_lr,
            momentum=muon_momentum,
            weight_decay=muon_wd,
            adjust_lr_fn="match_rms_adamw",
        ),
        adamw=AdamW(
            adamw_groups,
            lr=adamw_lr,
            betas=adamw_betas,
            fused=use_fused,
        ),
        base_muon_lr=muon_lr,
        base_adamw_lr=adamw_lr,
    )


def _pad_vocab_tensor(tensor: Tensor, target_vocab: int, dim: int) -> Tensor:
    if tensor.size(dim) == target_vocab:
        return tensor
    if tensor.size(dim) > target_vocab:
        raise ValueError(f"Cannot pad tensor of size {tensor.size(dim)} to smaller {target_vocab}")
    pad_shape = list(tensor.shape)
    pad_shape[dim] = target_vocab - tensor.size(dim)
    zeros = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, zeros], dim=dim)


def load_checkpoint_into_model(
    model: Transformer,
    ckpt_path: str | os.PathLike[str],
    strict: bool = True,
) -> Any:
    """Load a checkpoint into `model`, zero-padding vocab matrices when Stage-1 vocab_pad > 205."""
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(loaded, dict) and "model" in loaded and isinstance(loaded["model"], dict):
        state = dict(loaded["model"])
    else:
        state = dict(loaded)

    target_vocab = model.cfg.vocabulary_size
    if target_vocab > BASE_VOCAB_SIZE:
        for key, dim in (
            ("embedding.weight", 0),
            ("prior_embedding.weight", 1),
            ("unembedding.weight", 0),
        ):
            if key in state and state[key].size(dim) < target_vocab:
                state[key] = _pad_vocab_tensor(state[key], target_vocab, dim=dim)

    return model.load_state_dict(state, strict=strict)


def slice_vocab_pad_state(
    state_dict: dict[str, Tensor],
    adamw_optimizer: AdamW | None = None,
    model: Transformer | None = None,
    vocab_size: int = BASE_VOCAB_SIZE,
) -> tuple[dict[str, Tensor], dict[str, dict[str, Tensor]]]:
    """Slice padded vocab weights and optional AdamW exp_avg/exp_avg_sq moments back to `vocab_size`."""
    vocab_axes = {
        "embedding.weight": 0,
        "prior_embedding.weight": 1,
        "unembedding.weight": 0,
    }
    sliced_sd = dict(state_dict)
    for key, dim in vocab_axes.items():
        if key in sliced_sd and sliced_sd[key].size(dim) > vocab_size:
            sliced_sd[key] = sliced_sd[key].narrow(dim, 0, vocab_size).clone()

    sliced_opt: dict[str, dict[str, Tensor]] = {}
    if adamw_optimizer is not None:
        if model is None:
            raise ValueError("model must be provided when slicing adamw_optimizer state (prevents shape collision)")
        param_id_to_name = {id(p): name for name, p in model.named_parameters()}
        for group in adamw_optimizer.param_groups:
            for p in group["params"]:
                name = param_id_to_name.get(id(p))
                if name not in vocab_axes:
                    continue
                st = adamw_optimizer.state.get(p)
                if not st:
                    continue
                dim = vocab_axes[name]
                entry: dict[str, Tensor] = {}
                for m_name in ("exp_avg", "exp_avg_sq"):
                    if m_name in st and isinstance(st[m_name], Tensor):
                        t = st[m_name]
                        entry[m_name] = t.narrow(dim, 0, vocab_size).clone() if t.size(dim) > vocab_size else t.clone()
                sliced_opt[name] = entry

    return sliced_sd, sliced_opt


@torch.no_grad()
def calibrate_qat_scales(
    raw_model: Transformer,
    batches_iter: Iterable[Any],
    activation_steps: int = 64,
    device: torch.device | str = "cuda",
) -> None:
    """Initialize QAT weight scales (1 step) and activation scales (`activation_steps` steps)."""
    target_device = torch.device(device)
    iterator = iter(batches_iter)

    init_weight = InitializeScales(weight_steps=1, activation_steps=None)
    init_act = InitializeScales(weight_steps=None, activation_steps=activation_steps)

    was_training = raw_model.training
    raw_model.eval()
    try:
        inp, out, msk, pri = next(iterator)
        raw_model(
            input_tokens=inp.to(device=target_device, non_blocking=True),
            priors=pri.to(device=target_device, non_blocking=True),
            loss_mask=msk.to(device=target_device, non_blocking=True),
            output_tokens=out.to(device=target_device, non_blocking=True),
            cumulative_sequence_lengths=None,
            initialize_scales=init_weight,
        )
        for _ in range(activation_steps):
            inp, out, msk, pri = next(iterator)
            raw_model(
                input_tokens=inp.to(device=target_device, non_blocking=True),
                priors=pri.to(device=target_device, non_blocking=True),
                loss_mask=msk.to(device=target_device, non_blocking=True),
                output_tokens=out.to(device=target_device, non_blocking=True),
                cumulative_sequence_lengths=None,
                initialize_scales=init_act,
            )
    finally:
        raw_model.train(was_training)


def export_static15_weights(
    raw_model_or_ckpt: Transformer | str | os.PathLike[str],
    out_weights_bin: str | os.PathLike[str],
    out_c2_path: str | os.PathLike[str],
    device: torch.device | str | None = None,
) -> int:
    """Export quantized model (vocabulary_size=205) to weights.bin and compressed FX2TFWC2 container."""
    target_device = torch.device("cpu" if device is None else device)

    export_model = build_mi300x_transformer(
        quantize=True,
        activation_dtype=torch.float32,
        attention_dtype=torch.float32,
        logit_dtype=torch.float32,
        vocab_pad=BASE_VOCAB_SIZE,
        require_fla=False,
    ).to(target_device)

    if isinstance(raw_model_or_ckpt, (str, os.PathLike)):
        load_checkpoint_into_model(export_model, raw_model_or_ckpt, strict=True)
    else:
        if raw_model_or_ckpt.cfg.vocabulary_size != BASE_VOCAB_SIZE:
            raise ValueError(
                f"export_static15_weights requires vocabulary_size=205, got {raw_model_or_ckpt.cfg.vocabulary_size}"
            )
        export_model.load_state_dict(raw_model_or_ckpt.state_dict(), strict=True)
    export_model.eval()

    bin_path = Path(out_weights_bin)
    c2_path = Path(out_c2_path)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    c2_path.parent.mkdir(parents=True, exist_ok=True)

    export_weights(export_model, str(bin_path))
    entries = _entries_from_reference(str(bin_path))
    write_tensor_file_v2(str(c2_path), entries)

    c2_bytes = c2_path.read_bytes()
    if c2_bytes[:8] != MAGIC_V2:
        raise AssertionError(f"Expected magic {MAGIC_V2!r}, got {c2_bytes[:8]!r}")
    c2_size = len(c2_bytes)
    if c2_size > MAX_STATIC15_C2_BYTES:
        raise AssertionError(f"Compressed weights {c2_path} size {c2_size} > {MAX_STATIC15_C2_BYTES}")
    return c2_size
