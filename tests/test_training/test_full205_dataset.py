"""TDD tests for mi300x_training/ufp8.h and mi300x_training/precompute_full205_ppmd.cpp."""

import ctypes
import json
import math
import os
import subprocess
import tempfile
import numpy as np
import pytest

REPO_ROOT = "/mnt/Library/hutter_prz"
MI300X_DIR = os.path.join(REPO_ROOT, "mi300x_training")
BIN_PATH = os.path.join(MI300X_DIR, "precompute_full205_ppmd")
T4_BIN_PATH = os.path.join(REPO_ROOT, "training", "precompute_topk_ppmd")
DATA_DIR = os.path.join(REPO_ROOT, "data")


def decode_ufp8_np(codes: np.ndarray) -> np.ndarray:
    """Exact Python reference for DecodeUFP8(code) = 2^(-18 * (255 - code) / 255)."""
    return np.exp2(-18.0 * (255.0 - codes.astype(np.float32)) / 255.0).astype(np.float32)


def test_makefile_builds_precompute_full205_ppmd():
    """Verify make -B -C mi300x_training compiles precompute_full205_ppmd cleanly."""
    res = subprocess.run(
        ["make", "-B", "-C", MI300X_DIR],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Build failed:\n{res.stderr}\n{res.stdout}"
    assert os.path.exists(BIN_PATH), f"Binary missing after build: {BIN_PATH}"


def test_makefile_cxxflags_override_keeps_std_and_includes():
    """Verify overriding CXXFLAGS on make CLI still preserves -std=c++20 and -I paths."""
    res = subprocess.run(
        ["make", "-B", "-C", MI300X_DIR, "CXXFLAGS=-O2 -Wall"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Build with overridden CXXFLAGS failed:\n{res.stderr}\n{res.stdout}"
    assert "-std=c++20" in res.stdout


def test_ufp8_cpp_header_edge_cases_and_monotonicity(tmp_path):
    """Compile a shared lib against mi300x_training/ufp8.h and verify EncodeUFP8/DecodeUFP8/BuildUFP8Table."""
    cpp_src = tmp_path / "test_ufp8_bridge.cpp"
    so_path = tmp_path / "libtest_ufp8.so"
    cpp_src.write_text(
        '#include "ufp8.h"\n'
        'extern "C" {\n'
        'uint8_t c_encode_ufp8(float p) { return apex::mi300x::EncodeUFP8(p); }\n'
        'float c_decode_ufp8(uint8_t c) { return apex::mi300x::DecodeUFP8(c); }\n'
        'void c_build_ufp8_table(float* out) { apex::mi300x::BuildUFP8Table(out); }\n'
        '}\n'
    )
    subprocess.run(
        ["g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC",
         f"-I{MI300X_DIR}", str(cpp_src), "-o", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.c_encode_ufp8.argtypes = [ctypes.c_float]
    lib.c_encode_ufp8.restype = ctypes.c_uint8
    lib.c_decode_ufp8.argtypes = [ctypes.c_uint8]
    lib.c_decode_ufp8.restype = ctypes.c_float
    lib.c_build_ufp8_table.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.c_build_ufp8_table.restype = None

    # Edge cases for EncodeUFP8
    assert lib.c_encode_ufp8(-1.0) == 0
    assert lib.c_encode_ufp8(0.0) == 0
    assert lib.c_encode_ufp8(2.0 ** -18) == 0
    assert lib.c_encode_ufp8(1.0) == 255
    assert lib.c_encode_ufp8(2.0) == 255
    assert lib.c_encode_ufp8(float("inf")) == 255
    assert lib.c_encode_ufp8(float("nan")) == 0

    # BuildUFP8Table & DecodeUFP8 parity + strict monotonicity
    table = (ctypes.c_float * 256)()
    lib.c_build_ufp8_table(table)
    cpp_lut = np.array([table[i] for i in range(256)], dtype=np.float32)
    for i in range(256):
        assert cpp_lut[i] == lib.c_decode_ufp8(i)

    assert cpp_lut[0] == np.float32(2.0 ** -18)
    assert cpp_lut[255] == np.float32(1.0)
    assert np.all(cpp_lut > 0.0)
    assert np.all(np.diff(cpp_lut) > 0.0), "uFP8 LUT must be strictly monotonic"

    py_lut = decode_ufp8_np(np.arange(256, dtype=np.uint8))
    assert np.max(np.abs(cpp_lut - py_lut)) <= 1e-6

    # Round-trip relative error check across [2^-18, 1.0]
    test_probs = np.geomspace(2.0 ** -18, 1.0, 500, dtype=np.float32)
    for p in test_probs:
        code = lib.c_encode_ufp8(float(p))
        dec = lib.c_decode_ufp8(code)
        rel_err = abs(dec - float(p)) / float(p)
        assert rel_err <= 0.026, f"p={p}, code={code}, dec={dec}, rel_err={rel_err}"


def test_full205_ufp8_output_and_topk_parity():
    """Verify full205_ufp8 output shape, uFP8 floor, row sums, diagnostic JSON, and topk parity."""
    assert os.path.exists(BIN_PATH), f"Binary missing: {BIN_PATH}"

    with tempfile.TemporaryDirectory() as td_full, tempfile.TemporaryDirectory() as td_topk:
        base_args = [
            BIN_PATH,
            os.path.join(DATA_DIR, "tier_b_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_titles_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_titles_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_order.int32"),
        ]
        subprocess.run(
            base_args + [
                td_full,
                "--format", "full205_ufp8",
                "--mem-mb", "256",
                "--cutoff", "1",
                "--limit-articles", "4",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            base_args + [
                td_topk,
                "--format", "topk",
                "--mem-mb", "256",
                "--cutoff", "1",
                "--top-k", "8",
                "--limit-articles", "4",
                "--min-mean-top8", "0.50",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        aligned_full = np.fromfile(os.path.join(td_full, "aligned_tokens.uint8"), dtype=np.uint8)
        mask_full = np.fromfile(os.path.join(td_full, "loss_mask.uint8"), dtype=np.uint8)
        aligned_topk = np.fromfile(os.path.join(td_topk, "aligned_tokens.uint8"), dtype=np.uint8)
        mask_topk = np.fromfile(os.path.join(td_topk, "loss_mask.uint8"), dtype=np.uint8)

        assert np.array_equal(aligned_full, aligned_topk)
        assert np.array_equal(mask_full, mask_topk)

        n_tokens = len(aligned_full)
        priors_path = os.path.join(td_full, "priors_full205.ufp8")
        assert os.path.exists(priors_path)
        assert os.path.getsize(priors_path) == n_tokens * 205

        priors_u8 = np.fromfile(priors_path, dtype=np.uint8).reshape(n_tokens, 205)
        decoded = decode_ufp8_np(priors_u8)

        # Non-zero floor: zero decoded values are 0.0; min >= 2^-18
        assert float(decoded.min()) >= 2.0 ** -18
        assert np.all(decoded > 0.0)
        assert float(decoded.max()) <= 1.0

        row_sums = decoded.sum(axis=1)
        assert float(row_sums.min()) >= 0.97
        assert float(row_sums.max()) <= 1.03

        # Top-k probability agreement between full205_ufp8 and topk outputs
        top_idx = np.fromfile(os.path.join(td_topk, "topK_idx.uint8"), dtype=np.uint8).reshape(n_tokens, 8)
        top_prob_q = np.fromfile(os.path.join(td_topk, "topK_prob.uint8"), dtype=np.uint8).reshape(n_tokens, 8)
        top_prob_f = top_prob_q.astype(np.float32) / 255.0
        gathered = np.take_along_axis(decoded, top_idx.astype(np.int64), axis=1)
        # uFP8 max relative error <= 2.6% and uint8 topk step <= 1/255 (~0.004)
        assert np.all(np.abs(gathered - top_prob_f) <= 0.03 * np.maximum(top_prob_f, 0.0) + 0.006)

        with open(os.path.join(td_full, "mass_diagnostic.json"), "r") as f:
            diag = json.load(f)
        assert diag["format"] == "full205_ufp8"
        assert diag["ppmd_mem_mb"] == 256
        assert diag["ppmd_cutoff"] == 1
        assert diag["n_tokens"] == n_tokens


def test_topk_parity_with_t4_binary():
    """Verify --format topk --mem-mb 64 --cutoff 0 matches training/precompute_topk_ppmd byte-for-byte."""
    if not os.path.exists(T4_BIN_PATH):
        pytest.skip("T4 precompute_topk_ppmd binary not built")
    with tempfile.TemporaryDirectory() as td_new, tempfile.TemporaryDirectory() as td_t4:
        common = [
            os.path.join(DATA_DIR, "tier_b_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_titles_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_titles_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_order.int32"),
        ]
        subprocess.run(
            [BIN_PATH] + common + [td_new, "--format", "topk", "--mem-mb", "64", "--cutoff", "0",
                                    "--top-k", "8", "--limit-articles", "4", "--min-mean-top8", "0.50"],
            check=True, capture_output=True, text=True,
        )
        subprocess.run(
            [T4_BIN_PATH] + common + [td_t4, "--top-k", "8", "--limit-articles", "4", "--min-mean-top8", "0.50"],
            check=True, capture_output=True, text=True,
        )
        for fname in ("aligned_tokens.uint8", "loss_mask.uint8", "topK_idx.uint8", "topK_prob.uint8"):
            assert np.array_equal(
                np.fromfile(os.path.join(td_new, fname), dtype=np.uint8),
                np.fromfile(os.path.join(td_t4, fname), dtype=np.uint8),
            ), f"Mismatch in {fname}"


def test_full205_no_write_fnv1a_parity():
    """Verify --no-write creates no files and matches FNV-1a digest."""
    assert os.path.exists(BIN_PATH), f"Binary missing: {BIN_PATH}"

    with tempfile.TemporaryDirectory() as td_write, tempfile.TemporaryDirectory() as td_nowrite:
        nowrite_subdir = os.path.join(td_nowrite, "nonexistent_out")
        base_args = [
            BIN_PATH,
            os.path.join(DATA_DIR, "tier_b_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_titles_dict.uint8"),
            os.path.join(DATA_DIR, "tier_b_titles_dict_boundaries.int32"),
            os.path.join(DATA_DIR, "tier_b_order.int32"),
        ]
        res_write = subprocess.run(
            base_args + [td_write, "--format", "full205_ufp8", "--limit-articles", "4"],
            capture_output=True, text=True, check=True,
        )
        res_nowrite = subprocess.run(
            base_args + [nowrite_subdir, "--format", "full205_ufp8", "--limit-articles", "4", "--no-write"],
            capture_output=True, text=True, check=True,
        )
        assert not os.path.exists(nowrite_subdir)
        assert "fnv1a=0x" in res_write.stdout
        assert res_write.stdout.strip() == res_nowrite.stdout.strip()


def _write_synthetic_fixture(
    d: str,
    tokens: list[int],
    bounds: list[int],
    titles: list[int],
    titles_bounds: list[int],
    order: list[int],
):
    np.array(tokens, dtype=np.uint8).tofile(os.path.join(d, "tokens.uint8"))
    np.array(bounds, dtype=np.int32).tofile(os.path.join(d, "bounds.int32"))
    np.array(titles, dtype=np.uint8).tofile(os.path.join(d, "titles.uint8"))
    np.array(titles_bounds, dtype=np.int32).tofile(os.path.join(d, "titles_bounds.int32"))
    np.array(order, dtype=np.int32).tofile(os.path.join(d, "order.int32"))


@pytest.mark.parametrize(
    "case_name,tokens,bounds,titles,titles_bounds,order",
    [
        ("empty_bounds", [97, 98], [], [97], [0, 1], [0]),
        ("negative_bounds", [97, 98, 99, 100], [-1, 2, 4], [97, 98], [0, 1, 2], [0, 1]),
        ("bounds_nonzero_start", [97, 98, 99, 100], [1, 2, 4], [97, 98], [0, 1, 2], [0, 1]),
        ("bounds_non_monotonic", [97, 98, 99, 100], [0, 3, 2, 4], [97, 98, 99], [0, 1, 2, 3], [0, 1, 2]),
        ("bounds_length_mismatch", [97, 98, 99, 100], [0, 2, 3], [97, 98], [0, 1, 2], [0, 1]),
        ("corrupted_titles_bounds", [97, 98, 99, 100], [0, 2, 4], [97, 98], [0, 2, 1], [0, 1]),
        ("titles_bounds_size_mismatch", [97, 98, 99, 100], [0, 2, 4], [97, 98, 99], [0, 1, 2, 3], [0, 1]),
        ("duplicate_order_ids", [97, 98, 99, 100], [0, 2, 4], [97, 98], [0, 1, 2], [0, 0]),
        ("order_out_of_range", [97, 98, 99, 100], [0, 2, 4], [97, 98], [0, 1, 2], [0, 2]),
        ("order_size_mismatch", [97, 98, 99, 100], [0, 2, 4], [97, 98], [0, 1, 2], [0]),
        ("oov_byte_in_tokens", [0, 98, 99, 100], [0, 2, 4], [97, 98], [0, 1, 2], [0, 1]),
        ("oov_byte_in_titles", [97, 98, 99, 100], [0, 2, 4], [0, 98], [0, 1, 2], [0, 1]),
    ],
)
def test_alignment_and_bounds_validation_fails_loudly(
    case_name, tokens, bounds, titles, titles_bounds, order
):
    """Verify corrupted or misaligned bounds/order/tokens fail loudly with non-zero exit."""
    assert os.path.exists(BIN_PATH), f"Binary missing: {BIN_PATH}"
    with tempfile.TemporaryDirectory() as td:
        in_dir = os.path.join(td, "in")
        out_dir = os.path.join(td, "out")
        os.makedirs(in_dir)
        _write_synthetic_fixture(in_dir, tokens, bounds, titles, titles_bounds, order)
        res = subprocess.run(
            [
                BIN_PATH,
                os.path.join(in_dir, "tokens.uint8"),
                os.path.join(in_dir, "bounds.int32"),
                os.path.join(in_dir, "titles.uint8"),
                os.path.join(in_dir, "titles_bounds.int32"),
                os.path.join(in_dir, "order.int32"),
                out_dir,
                "--no-write",
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Expected failure for {case_name}, got rc=0"


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--mem-mb", "0"],
        ["--cutoff", "2"],
        ["--limit-articles", "0"],
        ["--limit-articles", "-2"],
        ["--mem-mb", "abc"],
    ],
)
def test_invalid_cli_flags_fail_cleanly(bad_flags, tmp_path):
    """Verify invalid CLI flags exit non-zero cleanly without crashing."""
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _write_synthetic_fixture(str(in_dir), [97, 98], [0, 2], [97], [0, 1], [0])
    res = subprocess.run(
        [
            BIN_PATH,
            str(in_dir / "tokens.uint8"),
            str(in_dir / "bounds.int32"),
            str(in_dir / "titles.uint8"),
            str(in_dir / "titles_bounds.int32"),
            str(in_dir / "order.int32"),
            str(out_dir),
            "--no-write",
        ] + bad_flags,
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "terminate called" not in res.stderr


# ---------------------------------------------------------------------------
# Task 4: Full205VRAMDataset & build_ufp8_lut tests
# ---------------------------------------------------------------------------


def test_build_ufp8_lut_parity_and_monotonicity():
    """Verify build_ufp8_lut matches C++ DecodeUFP8 in fp32 and bf16, is strictly positive and monotonic."""
    import torch
    from mi300x_training.mi300x_dataset import build_ufp8_lut

    ref_np = decode_ufp8_np(np.arange(256, dtype=np.uint8))

    lut_fp32 = build_ufp8_lut(device="cpu", dtype=torch.float32)
    assert lut_fp32.shape == (256,)
    assert lut_fp32.dtype == torch.float32
    assert lut_fp32.device.type == "cpu"
    assert torch.all(lut_fp32 > 0.0)
    assert torch.all(torch.diff(lut_fp32) > 0.0)
    assert float(torch.max(torch.abs(lut_fp32 - torch.from_numpy(ref_np)))) <= 1e-6

    lut_bf16 = build_ufp8_lut(device="cpu", dtype=torch.bfloat16)
    assert lut_bf16.shape == (256,)
    assert lut_bf16.dtype == torch.bfloat16
    assert torch.all(lut_bf16 > 0.0)
    assert float(torch.max(torch.abs(lut_bf16.float() - torch.from_numpy(ref_np)))) <= 1e-2


def test_full205_vram_dataset_4_articles_causal_and_dev_split():
    """Verify Full205VRAMDataset loads 4-article full205_ufp8 output, causal shift, renorm, and dev split."""
    import torch
    from mi300x_training.mi300x_dataset import Full205VRAMDataset

    assert os.path.exists(BIN_PATH), f"Binary missing: {BIN_PATH}"
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [
                BIN_PATH,
                os.path.join(DATA_DIR, "tier_b_dict.uint8"),
                os.path.join(DATA_DIR, "tier_b_dict_boundaries.int32"),
                os.path.join(DATA_DIR, "tier_b_titles_dict.uint8"),
                os.path.join(DATA_DIR, "tier_b_titles_dict_boundaries.int32"),
                os.path.join(DATA_DIR, "tier_b_order.int32"),
                td,
                "--format", "full205_ufp8",
                "--mem-mb", "256",
                "--cutoff", "1",
                "--limit-articles", "4",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

        aligned = np.fromfile(os.path.join(td, "aligned_tokens.uint8"), dtype=np.uint8)
        loss_mask_np = np.fromfile(os.path.join(td, "loss_mask.uint8"), dtype=np.uint8)
        priors_u8 = np.fromfile(os.path.join(td, "priors_full205.ufp8"), dtype=np.uint8).reshape(-1, 205)
        n_total = len(aligned)
        seq_len = 64
        batch_size = 2
        dev_tokens = 256
        n_train = n_total - dev_tokens
        assert n_train >= seq_len + 1

        # Test both bf16 and fp32 prior_dtype
        for prior_dtype, tol in [(torch.bfloat16, 1e-2), (torch.float32, 1e-5)]:
            ds = Full205VRAMDataset(
                data_dir=td,
                seq_len=seq_len,
                batch_size=batch_size,
                device="cpu",
                prior_dtype=prior_dtype,
                seed=42,
                dev_tokens=dev_tokens,
            )

            batches = list(ds.iter_epoch(epoch=0))
            assert len(batches) > 0

            train_windows = (n_train - 1) // seq_len
            for inp, out, mask, priors in batches:
                assert inp.shape == (batch_size, seq_len)
                assert out.shape == (batch_size, seq_len)
                assert mask.shape == (batch_size, seq_len)
                assert priors.shape == (batch_size, seq_len, 205)
                assert priors.dtype == prior_dtype
                assert torch.all(priors > 0.0)

                # Causal shift: out[:, :-1] == inp[:, 1:]
                assert torch.equal(out[:, :-1], inp[:, 1:])

                # Row sums in float32 ~ 1.0
                row_sums = priors.float().sum(dim=-1)
                assert float(torch.max(torch.abs(row_sums - 1.0))) <= tol

                # Verify each row's priors[b, t] aligns with input_tokens[b, t] and predicts output_tokens[b, t]
                for b in range(batch_size):
                    matched = False
                    for w in range(train_windows):
                        s = w * seq_len
                        if torch.equal(inp[b].cpu(), torch.from_numpy(aligned[s : s + seq_len].astype(np.int64))):
                            assert torch.equal(
                                out[b].cpu(),
                                torch.from_numpy(aligned[s + 1 : s + 1 + seq_len].astype(np.int64)),
                            )
                            assert torch.equal(
                                mask[b].cpu(),
                                torch.from_numpy(loss_mask_np[s + 1 : s + 1 + seq_len].astype(bool)),
                            )
                            expected_f32 = decode_ufp8_np(priors_u8[s : s + seq_len])
                            expected_f32 = expected_f32 / expected_f32.sum(axis=-1, keepdims=True)
                            assert float(torch.max(torch.abs(priors[b].float() - torch.from_numpy(expected_f32)))) <= tol
                            matched = True
                            break
                    assert matched, "Batch row did not match any train window"

            # Verify iter_dev() is deterministic and strictly covers [n_train, n_total)
            dev1 = list(ds.iter_dev())
            dev2 = list(ds.iter_dev())
            assert len(dev1) > 0
            assert len(dev1) == len(dev2)
            dev_offset = 0
            for (i1, o1, m1, p1), (i2, o2, m2, p2) in zip(dev1, dev2):
                assert torch.equal(i1, i2)
                assert torch.equal(o1, o2)
                assert torch.equal(m1, m2)
                assert torch.equal(p1, p2)
                for b in range(i1.shape[0]):
                    s = n_train + dev_offset * seq_len
                    assert s + seq_len + 1 <= n_total
                    assert torch.equal(i1[b].cpu(), torch.from_numpy(aligned[s : s + seq_len].astype(np.int64)))
                    assert torch.equal(o1[b].cpu(), torch.from_numpy(aligned[s + 1 : s + 1 + seq_len].astype(np.int64)))
                    dev_offset += 1


def _write_valid_full205_dir(root: str, n_tokens: int = 40):
    rng = np.random.default_rng(7)
    tokens = rng.integers(0, 205, size=n_tokens, dtype=np.uint8)
    mask = np.ones(n_tokens, dtype=np.uint8)
    priors = np.full((n_tokens, 205), 100, dtype=np.uint8)
    tokens.tofile(os.path.join(root, "aligned_tokens.uint8"))
    mask.tofile(os.path.join(root, "loss_mask.uint8"))
    priors.tofile(os.path.join(root, "priors_full205.ufp8"))
    with open(os.path.join(root, "mass_diagnostic.json"), "w") as f:
        json.dump({"format": "full205_ufp8", "n_tokens": n_tokens}, f)


def test_full205_vram_dataset_validation_errors(tmp_path):
    """Verify Full205VRAMDataset fails loudly on truncated priors, OOV tokens, missing files, bad format, or bad split."""
    from mi300x_training.mi300x_dataset import Full205VRAMDataset

    # 1. Truncated priors_full205.ufp8
    d1 = tmp_path / "trunc"
    d1.mkdir()
    _write_valid_full205_dir(str(d1), n_tokens=40)
    (d1 / "priors_full205.ufp8").write_bytes(b"\x01" * (40 * 205 - 1))
    with pytest.raises(ValueError):
        Full205VRAMDataset(d1, seq_len=8, batch_size=2, device="cpu")

    # 2. OOV token (>= 205)
    d2 = tmp_path / "oov"
    d2.mkdir()
    _write_valid_full205_dir(str(d2), n_tokens=40)
    bad_tok = np.full(40, 205, dtype=np.uint8)
    bad_tok.tofile(str(d2 / "aligned_tokens.uint8"))
    with pytest.raises(ValueError):
        Full205VRAMDataset(d2, seq_len=8, batch_size=2, device="cpu")

    # 3. Missing aligned_tokens.uint8
    d3 = tmp_path / "missing_tok"
    d3.mkdir()
    _write_valid_full205_dir(str(d3), n_tokens=40)
    (d3 / "aligned_tokens.uint8").unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        Full205VRAMDataset(d3, seq_len=8, batch_size=2, device="cpu")

    # 4. Wrong format in mass_diagnostic.json
    d4 = tmp_path / "bad_fmt"
    d4.mkdir()
    _write_valid_full205_dir(str(d4), n_tokens=40)
    (d4 / "mass_diagnostic.json").write_text(json.dumps({"format": "topk", "n_tokens": 40}))
    with pytest.raises(ValueError):
        Full205VRAMDataset(d4, seq_len=8, batch_size=2, device="cpu")

    # 5. dev_tokens leaving fewer than seq_len + 1 train tokens
    d5 = tmp_path / "bad_dev"
    d5.mkdir()
    _write_valid_full205_dir(str(d5), n_tokens=40)
    with pytest.raises(ValueError):
        Full205VRAMDataset(d5, seq_len=8, batch_size=2, device="cpu", dev_tokens=32)

    # 6. n_tokens mismatch in mass_diagnostic.json
    d6 = tmp_path / "bad_ntok"
    d6.mkdir()
    _write_valid_full205_dir(str(d6), n_tokens=40)
    (d6 / "mass_diagnostic.json").write_text(json.dumps({"format": "full205_ufp8", "n_tokens": 99}))
    with pytest.raises(ValueError):
        Full205VRAMDataset(d6, seq_len=8, batch_size=2, device="cpu")

    # 7. batch_size > n_train_windows
    d7 = tmp_path / "bad_bs"
    d7.mkdir()
    _write_valid_full205_dir(str(d7), n_tokens=40)
    # n_train_windows = (40 - 1) // 8 = 4
    with pytest.raises(ValueError):
        Full205VRAMDataset(d7, seq_len=8, batch_size=5, device="cpu")


def test_full205_cuda_dma_double_buffer_parity(tmp_path, monkeypatch):
    """Exercise _load_priors_cuda_dma with non-205-aligned chunk_bytes=207 and verify byte-for-byte parity."""
    import contextlib
    import torch
    from mi300x_training.mi300x_dataset import Full205VRAMDataset

    n_tokens = 11
    d = tmp_path / "dma"
    d.mkdir()
    rng = np.random.default_rng(99)
    tokens = rng.integers(0, 205, size=n_tokens, dtype=np.uint8)
    mask = np.ones(n_tokens, dtype=np.uint8)
    priors = rng.integers(0, 256, size=(n_tokens, 205), dtype=np.uint8)
    tokens.tofile(str(d / "aligned_tokens.uint8"))
    mask.tofile(str(d / "loss_mask.uint8"))
    priors.tofile(str(d / "priors_full205.ufp8"))
    (d / "mass_diagnostic.json").write_text(json.dumps({"format": "full205_ufp8", "n_tokens": n_tokens}))

    ds = Full205VRAMDataset(d, seq_len=4, batch_size=1, device="cpu")

    class DummyEvent:
        def synchronize(self):
            pass

        def record(self, stream):
            pass

    class DummyStream:
        def __init__(self, device=None):
            pass

        def synchronize(self):
            pass

    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "Event", DummyEvent)
    monkeypatch.setattr(torch.cuda, "Stream", DummyStream)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch, "empty", fake_empty)

    loaded = ds._load_priors_cuda_dma(
        priors_path=d / "priors_full205.ufp8",
        total_bytes=n_tokens * 205,
        chunk_bytes=207,
    )
    assert loaded.shape == (n_tokens, 205)
    assert loaded.dtype == torch.uint8
    assert np.array_equal(loaded.numpy(), priors)


def test_full205_epoch_shuffle_and_small_dev_tokens(tmp_path):
    """Verify 0 < dev_tokens < seq_len + 1 yields 0 dev batches, and iter_epoch(0) vs iter_epoch(1) shuffles."""
    import torch
    from mi300x_training.mi300x_dataset import Full205VRAMDataset

    n_tokens = 80
    d = tmp_path / "shuffle"
    d.mkdir()
    _write_valid_full205_dir(str(d), n_tokens=n_tokens)
    # Deterministic ramp tokens so every window is distinct
    ramp = (np.arange(n_tokens, dtype=np.uint8) % 205)
    ramp.tofile(str(d / "aligned_tokens.uint8"))

    ds = Full205VRAMDataset(d, seq_len=8, batch_size=2, device="cpu", seed=123, dev_tokens=5)
    assert list(ds.iter_dev()) == []

    e0_a = [inp.clone() for inp, _, _, _ in ds.iter_epoch(0)]
    e0_b = [inp.clone() for inp, _, _, _ in ds.iter_epoch(0)]
    e1 = [inp.clone() for inp, _, _, _ in ds.iter_epoch(1)]

    assert len(e0_a) == len(ds)
    assert all(torch.equal(a, b) for a, b in zip(e0_a, e0_b))
    assert any(not torch.equal(a, b) for a, b in zip(e0_a, e1))


def test_mi300x_dataset_has_zero_t4_coupling():
    """Verify mi300x_dataset.py never imports training.vram_dataset or any training.*t4* module."""
    import ast

    ds_path = os.path.join(MI300X_DIR, "mi300x_dataset.py")
    assert os.path.exists(ds_path), f"Missing {ds_path}"
    with open(ds_path, "r") as f:
        tree = ast.parse(f.read(), filename=ds_path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("training."), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("training."), f"Forbidden import-from: {mod}"


def test_build_strata_eval_json_exact_aligned_spans_and_weights(tmp_path):
    """Verify build_strata_eval_json computes exact aligned spans (title+body) and population weights."""
    from mi300x_training.build_strata_eval_json import STRATA_NAMES, main as build_main

    # 10 articles: 2 per stratum, alternating order to verify order[a] title lookup
    order = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=np.int32)
    # Original title lengths for orig_id 0..9: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    orig_tlens = [2 + i for i in range(10)]
    titles_bounds = np.zeros(11, dtype=np.int32)
    titles_bounds[1:] = np.cumsum(orig_tlens, dtype=np.int32)
    # Body lengths in reordered order 0..9
    blens = [20, 25, 30, 35, 40, 45, 50, 55, 60, 65]
    bounds = np.zeros(11, dtype=np.int32)
    bounds[1:] = np.cumsum(blens, dtype=np.int32)

    bpts = [1.1, 1.4, 1.6, 1.9, 2.1, 2.4, 2.6, 2.9, 3.2, 3.8]
    tsv_path = tmp_path / "difficulty.tsv"
    lines = ["order_idx\torig_article_id\tn_tokens\tppmd_bits\tppmd_bytes\tppmd_bpt\tmean_top1"]
    for a in range(10):
        bits = blens[a] * bpts[a]
        lines.append(f"{a}\t{int(order[a])}\t{blens[a]}\t{bits:.4f}\t{bits/8:.2f}\t{bpts[a]:.6f}\t0.5")
    tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bounds_path = tmp_path / "bounds.int32"
    tbounds_path = tmp_path / "tbounds.int32"
    order_path = tmp_path / "order.int32"
    out_json = tmp_path / "stratified_dev_spans.json"
    bounds.tofile(str(bounds_path))
    titles_bounds.tofile(str(tbounds_path))
    order.tofile(str(order_path))

    rc = build_main([
        "--difficulty-tsv", str(tsv_path),
        "--bounds", str(bounds_path),
        "--titles-bounds", str(tbounds_path),
        "--order", str(order_path),
        "--out-json", str(out_json),
    ])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert list(payload["strata"].keys()) == list(STRATA_NAMES)

    # Expected aligned positions in aligned_tokens.uint8
    cursor = 0
    expected_spans = {}
    for a in range(10):
        t_len = orig_tlens[int(order[a])]
        b_len = blens[a]
        expected_spans[a] = (cursor, cursor + t_len + b_len, cursor + t_len, t_len, b_len)
        cursor += t_len + b_len

    total_body = sum(blens)
    assert payload["total_body_tokens"] == total_body
    assert payload["total_aligned_tokens"] == cursor

    # Each stratum has 2 articles -> even_arts picks index 0 of the stratum (order_idx 0, 2, 4, 6, 8)
    expected_strata_body = [20 + 25, 30 + 35, 40 + 45, 50 + 55, 60 + 65]
    expected_picked = [0, 2, 4, 6, 8]
    for s_idx, s_name in enumerate(STRATA_NAMES):
        s_info = payload["strata"][s_name]
        assert s_info["weight"] == pytest.approx(expected_strata_body[s_idx] / total_body, rel=1e-9)
        assert len(s_info["spans"]) == 1
        sp = s_info["spans"][0]
        a = expected_picked[s_idx]
        exp_start, exp_end, exp_bstart, exp_tlen, exp_blen = expected_spans[a]
        assert sp["order_idx"] == a
        assert sp["aligned_start"] == exp_start
        assert sp["aligned_end"] == exp_end
        assert sp["body_start"] == exp_bstart
        assert sp["title_tokens"] == exp_tlen
        assert sp["body_tokens"] == exp_blen


def test_full205_vram_dataset_strata_eval_masking_and_causal_alignment(tmp_path):
    """Verify strata_eval_json zeros loss_mask in iter_epoch() and yields causally aligned S0..S4 batches."""
    import torch
    from mi300x_training.mi300x_dataset import Full205VRAMDataset

    # Build a deterministic 240-token dataset: 120 title/body mixed tokens
    # Layout: 10 articles of 24 tokens each (4 title tokens mask=0 + 20 body tokens mask=1)
    # Dev spans: 5 strata using articles 0 (24 tok > seq_len+1), 2, 4, 6, and a short subspan [216, 224) (< seq_len+1=17)
    n_total = 240
    seq_len = 16
    batch_size = 2
    d = tmp_path / "full205"
    d.mkdir()

    tokens = (np.arange(n_total, dtype=np.int64) % 205).astype(np.uint8)
    loss_mask_np = np.ones(n_total, dtype=np.uint8)
    for art_start in range(0, n_total, 24):
        loss_mask_np[art_start : art_start + 4] = 0  # 4-token title
    rng = np.random.default_rng(77)
    priors_u8 = rng.integers(1, 255, size=(n_total, 205), dtype=np.uint8)

    tokens.tofile(str(d / "aligned_tokens.uint8"))
    loss_mask_np.tofile(str(d / "loss_mask.uint8"))
    priors_u8.tofile(str(d / "priors_full205.ufp8"))
    (d / "mass_diagnostic.json").write_text(
        json.dumps({"format": "full205_ufp8", "n_tokens": n_total}), encoding="utf-8"
    )

    strata_defs = [
        ("S0_very_easy", 0.05, [{"aligned_start": 0, "aligned_end": 24}]),       # > seq_len + 1
        ("S1_easy", 0.10, [{"aligned_start": 48, "aligned_end": 72}]),           # > seq_len + 1
        ("S2_medium", 0.25, [{"aligned_start": 96, "aligned_end": 120}]),        # > seq_len + 1
        ("S3_hard", 0.45, [{"aligned_start": 144, "aligned_end": 168}]),         # > seq_len + 1
        ("S4_extreme", 0.15, [{"aligned_start": 216, "aligned_end": 228}]),      # 12 tok < seq_len + 1 (short span!)
    ]
    strata_json = tmp_path / "strata.json"
    strata_json.write_text(
        json.dumps({
            "strata": {
                name: {"weight": w, "spans": spans}
                for name, w, spans in strata_defs
            }
        }),
        encoding="utf-8",
    )

    # Without strata_eval_json: iter_dev_strata() is empty
    ds_plain = Full205VRAMDataset(d, seq_len=seq_len, batch_size=batch_size, device="cpu")
    assert list(ds_plain.iter_dev_strata()) == []

    # With strata_eval_json
    ds = Full205VRAMDataset(
        d,
        seq_len=seq_len,
        batch_size=batch_size,
        device="cpu",
        prior_dtype=torch.float32,
        strata_eval_json=strata_json,
    )

    dev_token_set: set[int] = set()
    for _, _, spans in strata_defs:
        for sp in spans:
            for pos in range(sp["aligned_start"], sp["aligned_end"]):
                dev_token_set.add(pos)
                assert int(ds.loss_mask[pos].item()) == 0, f"Dev token {pos} not masked in ds.loss_mask"

    # Verify non-dev body tokens remain active in ds.loss_mask
    assert int(ds.loss_mask[28].item()) == 1  # article 1 body token

    # Verify iter_epoch() NEVER trains on Dev tokens (mask == False on every Dev target)
    active_train_tokens = 0
    for inp, out, msk, pri in ds.iter_epoch(0):
        for b in range(inp.shape[0]):
            for t in range(seq_len):
                # Since tokens = pos % 205, check matching positions or verify directly against window
                pass
        active_train_tokens += int(msk.sum().item())
    assert active_train_tokens > 0
    # More specifically: check every train window start s in [0, n_train_windows)
    for w in range(ds.n_train_windows):
        s = w * seq_len
        _, _, m_w, _ = ds._gather_batch([s])
        for t in range(seq_len):
            target_pos = s + 1 + t
            if target_pos in dev_token_set:
                assert not bool(m_w[0, t].item()), f"Leakage: train window target {target_pos} is unmasked!"

    # Verify iter_dev_strata() yields all 5 strata with non-empty causally aligned batches
    yielded = list(ds.iter_dev_strata())
    assert [name for name, _, _ in yielded] == [n for n, _, _ in strata_defs]

    for (name, weight, batches), (exp_name, exp_w, spans) in zip(yielded, strata_defs, strict=True):
        assert name == exp_name
        assert weight == pytest.approx(exp_w)
        assert len(batches) > 0, f"Stratum {name} yielded 0 batches"
        total_active_in_stratum = 0
        sp_start = spans[0]["aligned_start"]
        sp_end = spans[0]["aligned_end"]
        expected_body_positions = {p for p in range(sp_start + 4, sp_end)}  # 4 title tokens at start
        seen_active_positions: set[int] = set()

        for inp, out, msk, pri in batches:
            assert inp.ndim == 2 and inp.shape[1] == seq_len
            assert out.shape == inp.shape
            assert msk.shape == inp.shape
            assert pri.shape == (inp.shape[0], seq_len, 205)
            assert torch.equal(out[:, :-1], inp[:, 1:])
            assert torch.all(pri > 0.0)
            row_sums = pri.float().sum(dim=-1)
            assert float(torch.max(torch.abs(row_sums - 1.0))) <= 1e-5
            total_active_in_stratum += int(msk.sum().item())

            # Match each row against its exact start offset in aligned_tokens
            for b in range(inp.shape[0]):
                matched_s = None
                for cand_s in range(sp_start, sp_end):
                    if cand_s + seq_len + 1 <= n_total and torch.equal(
                        inp[b], torch.from_numpy(tokens[cand_s : cand_s + seq_len].astype(np.int64))
                    ):
                        matched_s = cand_s
                        break
                assert matched_s is not None, f"Could not align {name} row to aligned_tokens"
                assert torch.equal(
                    out[b], torch.from_numpy(tokens[matched_s + 1 : matched_s + 1 + seq_len].astype(np.int64))
                )
                expected_f32 = decode_ufp8_np(priors_u8[matched_s : matched_s + seq_len])
                expected_f32 = expected_f32 / expected_f32.sum(axis=-1, keepdims=True)
                assert float(torch.max(torch.abs(pri[b].float() - torch.from_numpy(expected_f32)))) <= 1e-5
                for t in range(seq_len):
                    if bool(msk[b, t].item()):
                        out_pos = matched_s + 1 + t
                        assert out_pos in expected_body_positions, (
                            f"Stratum {name} scored non-body or out-of-span pos {out_pos}"
                        )
                        seen_active_positions.add(out_pos)

        assert total_active_in_stratum == len(expected_body_positions)
        assert seen_active_positions == expected_body_positions

