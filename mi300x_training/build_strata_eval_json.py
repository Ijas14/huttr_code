"""Build stratified Dev evaluation spans JSON with exact aligned_tokens.uint8 offsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

STRATA: tuple[tuple[str, float, float], ...] = (
    ("S0_very_easy", 0.0, 1.5),
    ("S1_easy", 1.5, 2.0),
    ("S2_medium", 2.0, 2.5),
    ("S3_hard", 2.5, 3.0),
    ("S4_extreme", 3.0, float("inf")),
)
STRATA_NAMES: tuple[str, ...] = tuple(name for name, _, _ in STRATA)


def _load_validated_inputs(
    bounds_path: Path,
    titles_bounds_path: Path,
    order_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bounds = np.fromfile(bounds_path, dtype=np.int32)
    titles_bounds = np.fromfile(titles_bounds_path, dtype=np.int32)
    order = np.fromfile(order_path, dtype=np.int32)

    if bounds.size < 2 or titles_bounds.size != bounds.size or order.size != bounds.size - 1:
        raise ValueError(
            f"Boundary/order size mismatch: bounds={bounds.size}, "
            f"titles_bounds={titles_bounds.size}, order={order.size}"
        )
    if int(bounds[0]) != 0 or int(titles_bounds[0]) != 0:
        raise ValueError("bounds[0] and titles_bounds[0] must both be 0")
    if np.any(np.diff(bounds) < 0) or np.any(np.diff(titles_bounds) < 0):
        raise ValueError("bounds and titles_bounds must be monotonically non-decreasing")

    n_articles = int(order.size)
    if int(order.min()) < 0 or int(order.max()) >= n_articles:
        raise ValueError("order contains out-of-range article index")
    if np.unique(order).size != n_articles:
        raise ValueError("order must be a permutation with no duplicate indices")

    return bounds, titles_bounds, order


def _sample_uniform(
    cands: list[tuple[int, int, int, float]],
    target_tokens: int,
) -> list[tuple[int, int, int, float]]:
    if not cands:
        return []
    mean_t = sum(c[2] for c in cands) / len(cands)
    need_n = max(1, int(round(target_tokens / max(mean_t, 1.0))))
    step = max(1, len(cands) // need_n)
    chosen: list[tuple[int, int, int, float]] = []
    acc = 0
    for idx in range(0, len(cands), step):
        chosen.append(cands[idx])
        acc += cands[idx][2]
        if acc >= target_tokens:
            break
    return chosen


def build_strata_eval_json(
    difficulty_tsv: str | Path,
    bounds_path: str | Path,
    titles_bounds_path: str | Path,
    order_path: str | Path,
    target_tokens: int = 1_500_000,
    min_stratum_tokens: int = 100_000,
) -> dict[str, Any]:
    """Compute stratified Dev article spans in aligned_tokens.uint8 coordinates and population weights."""
    bounds, titles_bounds, order = _load_validated_inputs(
        Path(bounds_path), Path(titles_bounds_path), Path(order_path)
    )
    n_articles = int(order.size)

    t_lens = titles_bounds[order + 1].astype(np.int64) - titles_bounds[order].astype(np.int64)
    b_lens = bounds[1:].astype(np.int64) - bounds[:-1].astype(np.int64)
    art_lens = t_lens + b_lens
    art_ends = np.cumsum(art_lens, dtype=np.int64)
    art_starts = art_ends - art_lens

    strata_arts: dict[str, list[tuple[int, int, int, float]]] = {name: [] for name in STRATA_NAMES}
    strata_body_toks: dict[str, int] = {name: 0 for name in STRATA_NAMES}
    total_body_tokens = 0
    seen_rows = 0

    with open(difficulty_tsv, "r", encoding="utf-8") as f:
        header = next(f, None)
        if header is None:
            raise ValueError(f"Empty difficulty TSV: {difficulty_tsv}")
        for a, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                raise ValueError(f"Malformed TSV line {a + 2}: {line!r}")
            order_idx = int(parts[0])
            orig_id = int(parts[1])
            n_tok = int(parts[2])
            bpt = float(parts[5])
            if order_idx != a:
                raise ValueError(f"Expected order_idx={a}, got {order_idx}")
            if a >= n_articles:
                raise ValueError(f"TSV has more rows than order ({n_articles})")
            if orig_id != int(order[a]):
                raise ValueError(f"orig_article_id mismatch at {a}: TSV={orig_id}, order={int(order[a])}")
            if n_tok != int(b_lens[a]):
                raise ValueError(f"n_tokens mismatch at {a}: TSV={n_tok}, bounds={int(b_lens[a])}")

            total_body_tokens += n_tok
            seen_rows += 1
            placed = False
            for name, lo, hi in STRATA:
                if lo <= bpt < hi:
                    strata_arts[name].append((order_idx, orig_id, n_tok, bpt))
                    strata_body_toks[name] += n_tok
                    placed = True
                    break
            if not placed:
                raise ValueError(f"Article {a} bpt={bpt} did not match any stratum")

    if seen_rows != n_articles:
        raise ValueError(f"TSV row count ({seen_rows}) != article count ({n_articles})")
    if total_body_tokens <= 0:
        raise ValueError("total_body_tokens must be > 0")

    strata_out: dict[str, Any] = {}
    dev_body_total = 0
    dev_aligned_total = 0

    for name in STRATA_NAMES:
        arts = strata_arts[name]
        n_s = strata_body_toks[name]
        w_s = float(n_s) / float(total_body_tokens)
        even_cands = arts[0::2]
        tgt = max(int(min_stratum_tokens), int(round(float(target_tokens) * w_s)))
        selected = _sample_uniform(even_cands, tgt)

        spans: list[dict[str, int]] = []
        s_body = 0
        s_aligned = 0
        for order_idx, orig_id, body_tok, _ in selected:
            a_start = int(art_starts[order_idx])
            a_end = int(art_ends[order_idx])
            t_tok = int(t_lens[order_idx])
            b_start = a_start + t_tok
            spans.append(
                {
                    "order_idx": order_idx,
                    "orig_article_id": orig_id,
                    "aligned_start": a_start,
                    "aligned_end": a_end,
                    "body_start": b_start,
                    "title_tokens": t_tok,
                    "body_tokens": body_tok,
                }
            )
            s_body += body_tok
            s_aligned += a_end - a_start

        dev_body_total += s_body
        dev_aligned_total += s_aligned
        strata_out[name] = {
            "weight": w_s,
            "full_body_tokens": n_s,
            "dev_body_tokens": s_body,
            "dev_aligned_tokens": s_aligned,
            "n_articles": len(spans),
            "spans": spans,
        }

    return {
        "version": 1,
        "total_aligned_tokens": int(art_ends[-1]),
        "total_body_tokens": total_body_tokens,
        "dev_body_tokens": dev_body_total,
        "dev_aligned_tokens": dev_aligned_total,
        "strata": strata_out,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build stratified Dev aligned_tokens span JSON")
    p.add_argument("--difficulty-tsv", type=str, default="data/tier_b_117k_ppmd_difficulty.tsv")
    p.add_argument("--bounds", type=str, default="data/tier_b_dict_boundaries.int32")
    p.add_argument("--titles-bounds", type=str, default="data/tier_b_titles_dict_boundaries.int32")
    p.add_argument("--order", type=str, default="data/tier_b_order.int32")
    p.add_argument("--out-json", type=str, default="mi300x_training/stratified_dev_spans.json")
    p.add_argument("--target-tokens", type=int, default=1_500_000)
    p.add_argument("--min-stratum-tokens", type=int, default=100_000)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = build_strata_eval_json(
        difficulty_tsv=args.difficulty_tsv,
        bounds_path=args.bounds,
        titles_bounds_path=args.titles_bounds,
        order_path=args.order,
        target_tokens=args.target_tokens,
        min_stratum_tokens=args.min_stratum_tokens,
    )
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_path}: dev_body_tokens={payload['dev_body_tokens']:,}, "
        f"dev_aligned_tokens={payload['dev_aligned_tokens']:,}, "
        f"total_aligned_tokens={payload['total_aligned_tokens']:,}"
    )
    for name in STRATA_NAMES:
        s = payload["strata"][name]
        print(
            f"  {name:12s} | w={s['weight']*100:5.2f}% | "
            f"arts={s['n_articles']:3d} | body_tok={s['dev_body_tokens']:,}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
