#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/mnt/Library/venvs/rocm_gpu/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

MODE="all"
OUT_CODE_ZIP="$REPO_ROOT/mi300x_training/tier_b_mi300x_code.zip"
OUT_DATA_ZIP="$REPO_ROOT/mi300x_training/tier_b_mi300x_data.zip"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --code-only)
            MODE="code"
            shift
            ;;
        --all)
            MODE="all"
            shift
            ;;
        --out-code-zip)
            OUT_CODE_ZIP="$2"
            shift 2
            ;;
        --out-data-zip)
            OUT_DATA_ZIP="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

CODE_REQUIRED=(
    "mi300x_training/__init__.py"
    "mi300x_training/model_mi300x.py"
    "mi300x_training/mi300x_dataset.py"
    "mi300x_training/bench_mi300x.py"
    "mi300x_training/train_mi300x.py"
    "mi300x_training/build_strata_eval_json.py"
    "mi300x_training/precompute_full205_ppmd.cpp"
    "mi300x_training/ufp8.h"
    "mi300x_training/Makefile"
    "mi300x_training/setup_mi300x.sh"
    "mi300x_training/package_mi300x_bundle.sh"
    "mi300x_training/RUNBOOK.md"
    "mi300x_training/.gitignore"
    "tests/test_training/test_model_mi300x.py"
    "tests/test_training/test_full205_dataset.py"
    "src/neural_kda/common.h"
    "src/neural_kda/ppmd_adapter.h"
    "external/fx2-cmix-transformer/src/models/ppmd.cpp"
    "external/fx2-cmix-transformer/src/models/ppmd.h"
    "external/fx2-cmix-transformer/src/models/byte-model.cpp"
    "external/fx2-cmix-transformer/src/models/byte-model.h"
    "external/fx2-cmix-transformer/src/models/model.h"
    "external/fx2-cmix-transformer/research/trace.h"
)

if [[ -f "$REPO_ROOT/mi300x_training/mi300x_train.ipynb" ]]; then
    CODE_REQUIRED+=("mi300x_training/mi300x_train.ipynb")
fi
if [[ -f "$REPO_ROOT/mi300x_training/stratified_dev_spans.json" ]]; then
    CODE_REQUIRED+=("mi300x_training/stratified_dev_spans.json")
fi

for f in "${CODE_REQUIRED[@]}"; do
    if [[ ! -f "$REPO_ROOT/$f" ]]; then
        echo "ERROR: Missing required code file: $f" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "$OUT_CODE_ZIP")"
TMP_CODE_ZIP="${OUT_CODE_ZIP}.tmp"
rm -f "$TMP_CODE_ZIP"

"$PYTHON_BIN" - "$REPO_ROOT" "$TMP_CODE_ZIP" "${CODE_REQUIRED[@]}" <<'PY'
import glob
import os
import sys
import zipfile

repo_root = sys.argv[1]
out_zip = sys.argv[2]
req_files = list(sys.argv[3:])
pysrc_files = sorted(
    os.path.relpath(p, repo_root)
    for p in glob.glob(os.path.join(repo_root, "pysrc", "*.py"))
)
all_files = sorted(set(req_files + pysrc_files))
for rel in all_files:
    if "t4" in rel.lower() or rel.startswith("training/"):
        raise RuntimeError(f"Forbidden T4 file in MI300X code bundle: {rel}")

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for rel in all_files:
        zf.write(os.path.join(repo_root, rel), arcname=rel)

with zipfile.ZipFile(out_zip, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"Code zip integrity check failed on: {bad}")
    print(f"Packed {len(zf.namelist())} code files; testzip() == None")
PY

mv -f "$TMP_CODE_ZIP" "$OUT_CODE_ZIP"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
"$PYTHON_BIN" - "$OUT_CODE_ZIP" "$TMP_DIR" <<'PY'
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1], "r") as zf:
    assert zf.testzip() is None
    zf.extractall(sys.argv[2])
PY
test -f "$TMP_DIR/mi300x_training/train_mi300x.py"
test -f "$TMP_DIR/pysrc/model.py"

CODE_SIZE="$(stat -c%s "$OUT_CODE_ZIP")"
echo "SUCCESS (code): $OUT_CODE_ZIP ($CODE_SIZE bytes)"

if [[ "$MODE" == "code" ]]; then
    exit 0
fi

DATA_REQUIRED=(
    "data/tier_b_dict.uint8"
    "data/tier_b_dict_boundaries.int32"
    "data/tier_b_titles_dict.uint8"
    "data/tier_b_titles_dict_boundaries.int32"
    "data/tier_b_order.int32"
    "models/6m.tch"
)

for f in "${DATA_REQUIRED[@]}"; do
    if [[ ! -f "$REPO_ROOT/$f" ]]; then
        echo "ERROR: Missing required data/model file: $f" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "$OUT_DATA_ZIP")"
TMP_DATA_ZIP="${OUT_DATA_ZIP}.tmp"
rm -f "$TMP_DATA_ZIP"

"$PYTHON_BIN" - "$REPO_ROOT" "$TMP_DATA_ZIP" "${DATA_REQUIRED[@]}" <<'PY'
import os
import sys
import zipfile

repo_root = sys.argv[1]
out_zip = sys.argv[2]
req_files = sorted(set(sys.argv[3:]))

with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
    for rel in req_files:
        zf.write(os.path.join(repo_root, rel), arcname=rel)

with zipfile.ZipFile(out_zip, "r") as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"Data zip integrity check failed on: {bad}")
    print(f"Packed {len(zf.namelist())} data/model files; testzip() == None")
PY

mv -f "$TMP_DATA_ZIP" "$OUT_DATA_ZIP"
DATA_SIZE="$(stat -c%s "$OUT_DATA_ZIP")"
echo "SUCCESS (data): $OUT_DATA_ZIP ($DATA_SIZE bytes)"
