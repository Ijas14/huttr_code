# MI300X End-to-End Setup & Training Playbook (`mi300x_training`)

> **Billing Hygiene:** Pack `tier_b_mi300x_data.zip` and `tier_b_mi300x_code.zip` **locally FIRST** before starting the MI300X droplet. Remember on AMD Developer Cloud: **stopped droplets still burn credits** — download `static15_weights_tierb.bin` and **destroy/terminate** the droplet as soon as training finishes.

---

## Step 1: Local Machine — Pack Data & Code (Before Creating Droplet)

Run on your local laptop:
```bash
cd /mnt/Library/hutter_prz
bash mi300x_training/package_mi300x_bundle.sh
```
This creates two verified zips:
1. `mi300x_training/tier_b_mi300x_data.zip` (`~385 MB`, one-time upload: `data/tier_b_*`, `models/6m.tch`).
2. `mi300x_training/tier_b_mi300x_code.zip` (`< 300 KB`, standalone code + tests + C++ sources, zero T4 files).

*(Optional Git workflow: extract `tier_b_mi300x_code.zip` into a private GitHub repo so `git pull` updates code on the droplet in `< 1s` without re-uploading anything.)*

---

## Step 2: Spin Up MI300X Droplet & Upload Data Into Container (`scp` + `docker cp`)

1. Create `1× MI300X` (`192 GB` HBM3, `240 GB` RAM, `5 TB` NVMe `/scratch`, PyTorch 2.15.0 / ROCm 10.2 container) droplet.
2. **On your local laptop**, `scp` `tier_b_mi300x_data.zip` (`250 MB`) to the droplet host (or straight into `/scratch/` if SSH lands directly in the container):
   ```bash
   # On your local laptop:
   scp /mnt/Library/hutter_prz/mi300x_training/tier_b_mi300x_data.zip root@<DROPLET_IP>:/tmp/
   ```
3. **On the droplet host**, copy into the running Docker container (`<CONTAINER_ID>`, e.g. `788657876a83`) and enter the container:
   ```bash
   docker cp /tmp/tier_b_mi300x_data.zip <CONTAINER_ID>:/scratch/
   rm -f /tmp/tier_b_mi300x_data.zip
   docker exec -it <CONTAINER_ID> bash
   ```
4. **Inside the container (`root@<CONTAINER_ID>:/scratch`)**, unpack data and clone the code repo (`https://github.com/Ijas14/huttr_code.git`):
   ```bash
   mkdir -p /scratch/hutter_prz /scratch/hutter_prz/priors_205 /scratch/hutter_prz/checkpoints
   python3 -m zipfile -e /scratch/tier_b_mi300x_data.zip /scratch/hutter_prz/
   git clone https://github.com/Ijas14/huttr_code.git /scratch/hutter_prz/mi300x_train
   ```
   *(Later, whenever code is updated on GitHub, just run `cd /scratch/hutter_prz/mi300x_train && git pull` — zero data re-upload.)*

---

## Step 3: Environment Setup, Kernel Check & Local Unit Tests

```bash
cd /scratch/hutter_prz/mi300x_train
DATA_ROOT=/scratch/hutter_prz bash mi300x_training/setup_mi300x.sh
```
This automatically:
- Symlinks `data -> /scratch/hutter_prz/data` and `models -> /scratch/hutter_prz/models`
- Verifies `rocminfo` / `torch.cuda.is_available()` (`gfx942`)
- Installs `flash-linear-attention[rocm]` + `jaxtyping` if missing
- Compiles `mi300x_training/precompute_full205_ppmd`
- Run the fast MI300X test suite on the droplet to confirm everything works before spending GPU time:
  ```bash
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest tests/test_training/test_model_mi300x.py tests/test_training/test_full205_dataset.py -v
  ```

---

## Step 4: Launch `(256 MB, _CutOff=1)` Prior Precompute FIRST in Dedicated `tmux` (`~20–30 min`)

Start this right after `setup_mi300x.sh` in its **own `tmux` session** pinned to core `19` so it runs uninterrupted (`0%` GPU, `~350 MB` RAM) while you run `bench_mi300x` on the GPU:
```bash
tmux new -d -s precompute "cd /scratch/hutter_prz/mi300x_train && taskset -c 19 ./mi300x_training/precompute_full205_ppmd \
  data/tier_b_dict.uint8 \
  data/tier_b_dict_boundaries.int32 \
  data/tier_b_titles_dict.uint8 \
  data/tier_b_titles_dict_boundaries.int32 \
  data/tier_b_order.int32 \
  /scratch/hutter_prz/priors_205 \
  --format full205_ufp8 \
  --mem-mb 256 \
  --cutoff 1 \
  2>&1 | tee /scratch/hutter_prz/precompute.log"
```
- Watch anytime with: `tail -f /scratch/hutter_prz/precompute.log` (or `tmux attach -t precompute`, detach with `Ctrl+B` then `D`).
- **Rule:** Do NOT run `make -B` or launch `train_mi300x.py` until `/scratch/hutter_prz/priors_205/mass_diagnostic.json` exists and `tmux ls` shows `precompute` finished cleanly (`exit 0`).

---

## Step 5: Targeted `bench_mi300x` Sweep in Parallel *(Optional — Already Measured!)*

While `precompute` runs on core `19`, you can either skip straight to the pre-measured winning MI300X flags (`docs/mi300x_benchmark_results.md`) OR re-run the fast 60-config targeted sweep (~3–4 min) on cores `0-18`:
```bash
tmux kill-session -t bench 2>/dev/null || true
tmux new -s bench
cd /scratch/hutter_prz/mi300x_train
taskset -c 0-18 python3 -m mi300x_training.bench_mi300x \
  --preset quick \
  --batch-sizes 64 128 256 \
  --seq-lens 1024 \
  --compile-modes off default reduce-overhead \
  --sdpa-backends flash efficient \
  --out-json /scratch/hutter_prz/bench_mi300x.json \
  --log-file /scratch/hutter_prz/bench_mi300x.log
```
Measured `AMD Instinct MI300X VF` (`191.69 GB` HBM3) winners:
- **Stage 1 (`bf16`):** `B=256, T=1024, compile=default, sdpa=flash, ce_256, batched_muon` $\to$ **`1,497,985.8 tok/s` (`4.95 min/epoch`, `28.56 GB` VRAM)**
- **QAT (`bf16` w/ `fp32` scales):** `B=256, T=1024, compile=off, sdpa=efficient, ce_205, batched_muon` $\to$ **`446,059.3 tok/s` (`16.61 min/epoch`, `64.66 GB` VRAM)**
- Before Step 6, verify `precompute` finished cleanly:
  ```bash
  ls -lh /scratch/hutter_prz/priors_205/priors_full205.ufp8 /scratch/hutter_prz/priors_205/mass_diagnostic.json
  ```

---

## Step 6: Run Stage 1 (`bf16`) $\to$ QAT + Cooldown (`10 + 6 + 1` epochs)

Running Stage 1 (`10` epochs `bf16`, `~50 min`) and QAT+Cooldown (`6` QAT + `1` Cooldown epochs, `~1h 55m`) as two passes lets `bf16` converge first and gives INT4 QAT a healthy `~9.5e-5 -> 6.3e-6` LR budget to recover:

### 6A. Stage 1 (`10` epochs `bf16`, `~4.95 min/epoch`)
```bash
tmux new -s train
cd /scratch/hutter_prz/mi300x_train
python3 -m mi300x_training.train_mi300x \
  --data-dir /scratch/hutter_prz/priors_205 \
  --init-ckpt models/6m.tch \
  --out-dir /scratch/hutter_prz/checkpoints \
  --bench-json /scratch/hutter_prz/bench_mi300x.json \
  --mode stage1_bf16 \
  --stage1-epochs 10 \
  --strata-eval-json mi300x_training/stratified_dev_spans.json \
  --dev-tokens 0 \
  --lr 3e-5 \
  --log-every 50 \
  --eval-every 500 \
  --save-every 500
```

### 6B. QAT (`6` epochs) + Cooldown Export (`1` epoch) from `stage1_bf16_ep10.tch` (`~9.5e-5 -> 6.3e-6`)
```bash
python3 -m mi300x_training.train_mi300x \
  --data-dir /scratch/hutter_prz/priors_205 \
  --out-dir /scratch/hutter_prz/checkpoints \
  --bench-json /scratch/hutter_prz/bench_mi300x.json \
  --resume /scratch/hutter_prz/checkpoints/stage1_bf16_ep10.tch \
  --mode all \
  --stage1-epochs 0 \
  --qat-epochs 6 \
  --cooldown-epochs 1 \
  --total-steps 28713 \
  --lr 2.5e-4 \
  --strata-eval-json mi300x_training/stratified_dev_spans.json \
  --dev-tokens 0 \
  --log-every 50 \
  --eval-every 500 \
  --save-every 500
```
*(In a second SSH terminal, watch live progress anytime with: `tail -f /scratch/hutter_prz/checkpoints/train.log`)*
*(If running without `bench_mi300x.json`, pass `--batch-size 256 --seq-len 1024 --compile-mode default --sdpa flash --vocab-pad 256 --optimizer batched_muon`.)*

### If Interrupted / Resuming
Resume from the latest mid-epoch or epoch-end checkpoint without losing optimizer state (for QAT/Cooldown resume, keep `--stage1-epochs 0 --qat-epochs 6 --cooldown-epochs 1 --total-steps 28713 --lr 2.5e-4`):
```bash
python3 -m mi300x_training.train_mi300x \
  --data-dir /scratch/hutter_prz/priors_205 \
  --out-dir /scratch/hutter_prz/checkpoints \
  --bench-json /scratch/hutter_prz/bench_mi300x.json \
  --resume /scratch/hutter_prz/checkpoints/qat_latest_step.tch \
  --mode all \
  --stage1-epochs 0 \
  --qat-epochs 6 \
  --cooldown-epochs 1 \
  --total-steps 28713 \
  --lr 2.5e-4 \
  --strata-eval-json mi300x_training/stratified_dev_spans.json \
  --dev-tokens 0 \
  --log-every 50 \
  --eval-every 500 \
  --save-every 500
```

---

## Step 7: Download Exported Weights & Terminate Droplet

1. One-liner from your **laptop** (when SSH lands on the droplet host outside the Docker container):
   ```bash
   ssh root@<DROPLET_IP> "docker cp <CONTAINER_ID>:/scratch/hutter_prz/checkpoints/static15_weights_tierb.bin /tmp/static15_weights_tierb.bin" && scp root@<DROPLET_IP>:/tmp/static15_weights_tierb.bin /mnt/Library/hutter_prz/models/
   ```
   Or copy all artifacts (`static15_weights_tierb.bin`, `bench_mi300x.json`, `train.log`, `metrics.jsonl`) in one pass:
   ```bash
   ssh root@<DROPLET_IP> "docker cp <CONTAINER_ID>:/scratch/hutter_prz/checkpoints/static15_weights_tierb.bin /tmp/static15_weights_tierb.bin && docker cp <CONTAINER_ID>:/scratch/hutter_prz/bench_mi300x.json /tmp/bench_mi300x.json && docker cp <CONTAINER_ID>:/scratch/hutter_prz/checkpoints/train.log /tmp/mi300x_train.log && docker cp <CONTAINER_ID>:/scratch/hutter_prz/checkpoints/metrics.jsonl /tmp/mi300x_metrics.jsonl" && \
   scp root@<DROPLET_IP>:/tmp/static15_weights_tierb.bin /mnt/Library/hutter_prz/models/ && \
   scp root@<DROPLET_IP>:/tmp/bench_mi300x.json root@<DROPLET_IP>:/tmp/mi300x_train.log root@<DROPLET_IP>:/tmp/mi300x_metrics.jsonl /mnt/Library/hutter_prz/docs/
   ```
2. **Immediately destroy/terminate the MI300X droplet** on AMD Developer Cloud so billing stops.

---

## Step 8: Local `FastKDACodec` Truth Gate (`Dev` + `Holdout` + `15M` Warmup)

Run on your local laptop and log results in `docs/tier_b_benchmark_ledger.md`:
```bash
cd /mnt/Library/hutter_prz
/mnt/Library/ltc_snn_framework/snn_env/bin/python scratch/eval_stratified.py dev --weights models/static15_weights_tierb.bin
/mnt/Library/ltc_snn_framework/snn_env/bin/python scratch/eval_stratified.py holdout --weights models/static15_weights_tierb.bin
```
