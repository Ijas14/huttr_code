"""Standalone MI300X full-205 uFP8 VRAM dataset (zero T4 script coupling)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

VOCAB_SIZE = 205


def build_ufp8_lut(
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build 256-entry uFP8 decode LUT matching C++ DecodeUFP8(code) = 2^(-18 * (255 - code) / 255)."""
    codes = torch.arange(256, dtype=torch.float32, device=device)
    lut = torch.exp2(-18.0 * (255.0 - codes) / 255.0)
    return lut.to(dtype=dtype)


def _parse_stratum_spans(raw_spans: list[dict[str, int] | list[int] | tuple[int, int]], n_total: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for sp in raw_spans:
        if isinstance(sp, dict):
            s, e = int(sp["aligned_start"]), int(sp["aligned_end"])
        elif isinstance(sp, (list, tuple)) and len(sp) == 2:
            s, e = int(sp[0]), int(sp[1])
        else:
            raise ValueError(f"Invalid stratum span entry: {sp!r}")
        if s < 0 or e <= s or e > n_total:
            raise ValueError(f"Stratum span [{s}, {e}) out of bounds for n_total={n_total}")
        spans.append((s, e))
    return spans


def _build_stratum_windows(
    spans: list[tuple[int, int]],
    orig_loss_mask: np.ndarray,
    seq_len: int,
    n_total: int,
) -> tuple[list[int], np.ndarray]:
    """Build exact causal seq_len windows and non-overlapping per-token loss masks for Dev spans."""
    starts: list[int] = []
    masks: list[np.ndarray] = []
    for s, e in spans:
        pos = s
        while pos < e:
            win_start = pos if pos + seq_len + 1 <= n_total else max(0, n_total - (seq_len + 1))
            out_start = win_start + 1
            out_end = out_start + seq_len
            if win_start == pos:
                lo = max(s + 1, pos + 1)
            else:
                lo = max(s, pos + 1 if pos > s else s)
            hi = min(e, out_end)
            if hi > lo:
                win_mask = np.zeros(seq_len, dtype=bool)
                win_mask[lo - out_start : hi - out_start] = orig_loss_mask[lo:hi] != 0
                if np.any(win_mask):
                    starts.append(int(win_start))
                    masks.append(win_mask)
            if out_end >= e:
                break
            pos = win_start + seq_len
    if not masks:
        return [], np.zeros((0, seq_len), dtype=bool)
    return starts, np.stack(masks, axis=0)


class Full205VRAMDataset:
    """VRAM-resident full-205 uFP8 prior dataset with double-buffered H2D DMA and float32 renormalization."""

    def __init__(
        self,
        data_dir: str | Path,
        seq_len: int = 1024,
        batch_size: int = 128,
        device: torch.device | str = "cuda",
        prior_dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
        format: str = "auto",
        dev_tokens: int = 0,
        chunk_bytes: int = 64 * 1024 * 1024,
        strata_eval_json: str | Path | None = None,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")
        if chunk_bytes <= 0:
            raise ValueError(f"chunk_bytes must be > 0, got {chunk_bytes}")
        if dev_tokens < 0:
            raise ValueError(f"dev_tokens must be >= 0, got {dev_tokens}")
        if format not in ("auto", "full205_ufp8"):
            raise ValueError(f"Unsupported format {format!r}; expected 'auto' or 'full205_ufp8'")

        self.data_dir = Path(data_dir)
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        self.prior_dtype = prior_dtype
        self.seed = int(seed)
        self.dev_tokens = int(dev_tokens)
        self.strata_eval_json = Path(strata_eval_json) if strata_eval_json is not None else None

        diag_path = self.data_dir / "mass_diagnostic.json"
        tok_path = self.data_dir / "aligned_tokens.uint8"
        mask_path = self.data_dir / "loss_mask.uint8"
        priors_path = self.data_dir / "priors_full205.ufp8"

        for p in (diag_path, tok_path, mask_path, priors_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required dataset file missing: {p}")

        with open(diag_path, "r", encoding="utf-8") as f:
            diag = json.load(f)
        if diag.get("format") != "full205_ufp8":
            raise ValueError(
                f"Expected mass_diagnostic.json format='full205_ufp8', got {diag.get('format')!r}"
            )

        aligned_tokens = np.fromfile(tok_path, dtype=np.uint8)
        loss_mask = np.fromfile(mask_path, dtype=np.uint8)

        n_total = int(aligned_tokens.size)
        if n_total == 0:
            raise ValueError(f"aligned_tokens.uint8 is empty: {tok_path}")
        if "n_tokens" in diag and int(diag["n_tokens"]) != n_total:
            raise ValueError(
                f"mass_diagnostic.json n_tokens ({diag['n_tokens']}) != aligned_tokens length ({n_total})"
            )
        if int(loss_mask.size) == 0 or int(loss_mask.size) != n_total:
            raise ValueError(
                f"loss_mask.uint8 length ({loss_mask.size}) must be non-empty and match aligned_tokens ({n_total})"
            )
        if int(np.count_nonzero(loss_mask)) == 0:
            raise ValueError("loss_mask.uint8 contains no active (non-zero) tokens")
        if int(aligned_tokens.max()) >= VOCAB_SIZE:
            raise ValueError(
                f"aligned_tokens.uint8 contains OOV token {int(aligned_tokens.max())} >= {VOCAB_SIZE}"
            )

        expected_prior_bytes = int(n_total) * VOCAB_SIZE
        actual_prior_bytes = os.path.getsize(priors_path)
        if actual_prior_bytes != expected_prior_bytes:
            raise ValueError(
                f"priors_full205.ufp8 size mismatch: expected {expected_prior_bytes} bytes "
                f"({n_total} * {VOCAB_SIZE}), got {actual_prior_bytes}"
            )

        n_train = n_total - self.dev_tokens
        if n_train < self.seq_len + 1:
            raise ValueError(
                f"Insufficient train tokens ({n_train}) after reserving dev_tokens={self.dev_tokens}; "
                f"need at least seq_len + 1 = {self.seq_len + 1}"
            )

        self.n_total = n_total
        self.n_train = n_train
        self.n_train_windows = (self.n_train - 1) // self.seq_len
        if self.batch_size > self.n_train_windows:
            raise ValueError(
                f"batch_size ({self.batch_size}) exceeds available train windows ({self.n_train_windows})"
            )
        self.n_dev_windows = (
            (self.dev_tokens - 1) // self.seq_len if self.dev_tokens >= self.seq_len + 1 else 0
        )

        self._dev_strata: list[tuple[str, float, list[int], np.ndarray]] = []
        if self.strata_eval_json is not None:
            if not self.strata_eval_json.is_file():
                raise FileNotFoundError(f"Strata eval JSON not found: {self.strata_eval_json}")
            strata_payload = json.loads(self.strata_eval_json.read_text(encoding="utf-8"))
            strata_dict = strata_payload.get("strata")
            if not isinstance(strata_dict, dict) or not strata_dict:
                raise ValueError(f"strata_eval_json missing non-empty 'strata' dict: {self.strata_eval_json}")
            all_dev_spans: list[tuple[int, int]] = []
            for s_name, s_info in strata_dict.items():
                weight = float(s_info["weight"])
                if not np.isfinite(weight) or weight < 0.0:
                    raise ValueError(f"Invalid weight for stratum {s_name!r}: {weight}")
                spans = _parse_stratum_spans(s_info.get("spans", []), n_total=n_total)
                all_dev_spans.extend(spans)
                win_starts, win_masks = _build_stratum_windows(
                    spans=spans,
                    orig_loss_mask=loss_mask,
                    seq_len=self.seq_len,
                    n_total=n_total,
                )
                self._dev_strata.append((str(s_name), weight, win_starts, win_masks))
            for s, e in all_dev_spans:
                loss_mask[s:e] = 0

        self._ufp8_lut_f32 = build_ufp8_lut(device=self.device, dtype=torch.float32)
        self._win_offsets = torch.arange(self.seq_len + 1, device=self.device, dtype=torch.int64)
        self.tokens = torch.from_numpy(aligned_tokens).to(device=self.device)
        self.loss_mask = torch.from_numpy(loss_mask).to(device=self.device)

        if self.device.type == "cuda":
            self.priors_u8 = self._load_priors_cuda_dma(
                priors_path=priors_path,
                total_bytes=expected_prior_bytes,
                chunk_bytes=int(chunk_bytes),
            )
        else:
            priors_np = np.fromfile(priors_path, dtype=np.uint8).reshape(self.n_total, VOCAB_SIZE)
            self.priors_u8 = torch.from_numpy(priors_np).to(device=self.device)

    def _load_priors_cuda_dma(
        self,
        priors_path: Path,
        total_bytes: int,
        chunk_bytes: int,
    ) -> torch.Tensor:
        """Load priors_full205.ufp8 to VRAM via double-buffered pinned host staging and async H2D DMA."""
        priors_u8 = torch.empty((self.n_total, VOCAB_SIZE), dtype=torch.uint8, device=self.device)
        priors_flat = priors_u8.view(-1)

        buf_size = min(chunk_bytes, total_bytes)
        staging = [torch.empty(buf_size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        events = [torch.cuda.Event(), torch.cuda.Event()]
        stream = torch.cuda.Stream(device=self.device)

        offset = 0
        buf_idx = 0
        with open(priors_path, "rb") as f:
            while offset < total_bytes:
                n_read = min(buf_size, total_bytes - offset)
                events[buf_idx].synchronize()
                staging_view = staging[buf_idx][:n_read]
                mv = memoryview(staging_view.numpy())
                bytes_read = 0
                while bytes_read < n_read:
                    n = f.readinto(mv[bytes_read:])
                    if not n:
                        raise ValueError(
                            f"Short read from {priors_path}: expected {n_read} bytes, got {bytes_read}"
                        )
                    bytes_read += n
                with torch.cuda.stream(stream):
                    priors_flat[offset : offset + n_read].copy_(staging_view, non_blocking=True)
                    events[buf_idx].record(stream)
                offset += n_read
                buf_idx ^= 1

        stream.synchronize()
        return priors_u8

    def __len__(self) -> int:
        return self.n_train_windows // self.batch_size

    def _gather_batch(
        self,
        starts: list[int],
        mask_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.seq_len
        starts_t = torch.tensor(starts, device=self.device, dtype=torch.int64)
        idx = starts_t.unsqueeze(1) + self._win_offsets.unsqueeze(0)
        tok_batch = self.tokens[idx].to(dtype=torch.long)
        if mask_override is None:
            out_mask = self.loss_mask[idx].to(dtype=torch.bool)[:, 1:]
        else:
            out_mask = mask_override.to(device=self.device, dtype=torch.bool)
        u8_batch = torch.stack([self.priors_u8[s : s + t] for s in starts])

        priors_f32 = self._ufp8_lut_f32[u8_batch.to(torch.int64)]
        priors_f32 = priors_f32 / priors_f32.sum(dim=-1, keepdim=True)
        priors = priors_f32.to(dtype=self.prior_dtype)

        return tok_batch[:, :-1], tok_batch[:, 1:], out_mask, priors

    def iter_epoch(
        self, epoch: int
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield shuffled (input_tokens, output_tokens, loss_mask, priors) batches from [0, n_train)."""
        n_batches = len(self)
        if n_batches == 0:
            return
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + int(epoch))
        perm = torch.randperm(self.n_train_windows, generator=g).tolist()
        limit = n_batches * self.batch_size
        for i in range(0, limit, self.batch_size):
            starts = [perm[j] * self.seq_len for j in range(i, i + self.batch_size)]
            yield self._gather_batch(starts)

    def iter_dev(
        self,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield deterministic sequential (input_tokens, output_tokens, loss_mask, priors) batches from [n_train, n_total)."""
        if self.n_dev_windows == 0:
            return
        for i in range(0, self.n_dev_windows, self.batch_size):
            end = min(i + self.batch_size, self.n_dev_windows)
            starts = [self.n_train + j * self.seq_len for j in range(i, end)]
            yield self._gather_batch(starts)

    @property
    def has_strata_dev(self) -> bool:
        return len(self._dev_strata) > 0

    def iter_dev_strata(
        self,
    ) -> Iterator[tuple[str, float, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]]:
        """Yield (stratum_name, weight, batches) for each stratified Dev bucket directly from HBM3."""
        for name, weight, starts, masks_np in self._dev_strata:
            batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for i in range(0, len(starts), self.batch_size):
                end = min(i + self.batch_size, len(starts))
                batch_starts = starts[i:end]
                batch_mask = torch.from_numpy(masks_np[i:end])
                batches.append(self._gather_batch(batch_starts, mask_override=batch_mask))
            yield name, weight, batches
