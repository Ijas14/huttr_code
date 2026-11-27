#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/scratch/hutter_prz}"
CODE_ROOT="${CODE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[1/5] Environment roots:"
echo "  DATA_ROOT=$DATA_ROOT"
echo "  CODE_ROOT=$CODE_ROOT"

MISSING_PKGS=()
for cmd_pkg in zip:zip unzip:unzip tmux:tmux g++:g++ make:make; do
    cmd="${cmd_pkg%%:*}"
    pkg="${cmd_pkg##*:}"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        MISSING_PKGS+=("$pkg")
    fi
done
if [[ ${#MISSING_PKGS[@]} -gt 0 ]] && command -v apt-get >/dev/null 2>&1; then
    echo "  Installing missing system packages: ${MISSING_PKGS[*]}"
    SUDO_CMD=""
    if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
        SUDO_CMD="sudo"
    fi
    $SUDO_CMD apt-get update && $SUDO_CMD apt-get install -y "${MISSING_PKGS[@]}"
fi

cd "$CODE_ROOT"

if [[ ! -e "$CODE_ROOT/data" && -d "$DATA_ROOT/data" ]]; then
    ln -s "$DATA_ROOT/data" "$CODE_ROOT/data"
    echo "  Symlinked data -> $DATA_ROOT/data"
fi
if [[ ! -e "$CODE_ROOT/models" && -d "$DATA_ROOT/models" ]]; then
    ln -s "$DATA_ROOT/models" "$CODE_ROOT/models"
    echo "  Symlinked models -> $DATA_ROOT/models"
fi

echo "[2/5] Checking ROCm / GPU availability..."
if command -v rocminfo >/dev/null 2>&1; then
    rocminfo | grep -E "Name:|Marketing Name:" | head -n 6 || true
else
    echo "  rocminfo not found in PATH (continuing with PyTorch probe)"
fi

"$PYTHON_BIN" -c "import torch; print('torch:', torch.__version__, 'hip:', getattr(torch.version, 'hip', None), 'cuda_available:', torch.cuda.is_available(), 'device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"

echo "[3/5] Checking flash-linear-attention and jaxtyping..."
if ! "$PYTHON_BIN" -c "import fla, jaxtyping" >/dev/null 2>&1; then
    echo "  Installing flash-linear-attention[rocm] and jaxtyping..."
    "$PYTHON_BIN" -m pip install -U "flash-linear-attention[rocm]" jaxtyping
else
    echo "  fla and jaxtyping already installed."
fi

echo "[4/5] Building mi300x_training/precompute_full205_ppmd..."
make -B -C "$CODE_ROOT/mi300x_training"

echo "[5/5] Setup complete. Runbook:"
echo "  1. Benchmark & pick fastest MI300X config:"
echo "     $PYTHON_BIN -m mi300x_training.bench_mi300x --preset full --out-json $DATA_ROOT/bench_mi300x.json"
echo "  2. Precompute full-205 uFP8 PPMD priors:"
echo "     $CODE_ROOT/mi300x_training/precompute_full205_ppmd $DATA_ROOT/data/tier_b_dict.uint8 $DATA_ROOT/data/tier_b_dict_boundaries.int32 $DATA_ROOT/data/tier_b_titles_dict.uint8 $DATA_ROOT/data/tier_b_titles_dict_boundaries.int32 $DATA_ROOT/data/tier_b_order.int32 $DATA_ROOT/priors_205 --format full205_ufp8 --mem-mb 256 --cutoff 1"
echo "  3. Run Stage-1 BF16 -> QAT -> Cooldown Export:"
echo "     $PYTHON_BIN -m mi300x_training.train_mi300x --mode all --data-dir $DATA_ROOT/priors_205 --out-dir $DATA_ROOT/checkpoints --init-ckpt $DATA_ROOT/models/6m.tch --bench-json $DATA_ROOT/bench_mi300x.json --dev-tokens 1048576 --eval-every 200"
