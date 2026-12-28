# Agent Handoff & Execution Plan: Stage-2 `mean_mcpo_patched` on B200 (`OLMo-3-7B` DAPO + All 3 Models `GURU`)

This document is a **complete, self-contained Slurm B200 execution handoff** to finish the remaining **4 / 6 cells** of our `mean_mcpo_patched` cross-architecture campaign on branch **`exp/residual-mcpo`**.

Stage 1 (`SmolLM3-3B` DAPO & `Qwen3-4B` DAPO) is **already complete and archived on Hugging Face**:
- `SmolLM3-3B` DAPO `mean_mcpo_patched`: **45.61% (`+1.06 pp` vs Base `44.55%`, `+1.91 pp` over legacy `mean_mcpo` `43.70%`)**, #1 `Olympiad = 64.99%`, `0` errors.
- `Qwen3-4B` DAPO `mean_mcpo_patched`: **57.77% (`+1.78 pp` vs Base `55.99%`)**, **#1 `5-OOD pass@4 = 71.11%` (`+3.49 pp`)**, #1 `Olympiad @4 = 80.6%`, #1 `AIME '26 = 55.21%`, `AIME 3-Yr = 55.07% / @16 = 76.7%`, `0` errors.

Completing the 4 remaining Stage-2 cells (`OLMo-3-7B` DAPO, `OLMo-3-7B` GURU, `SmolLM3-3B` GURU, `Qwen3-4B` GURU) gives the complete **6 / 6 (`3 models × 2 datasets`)** row for `mean_mcpo_patched` directly comparable to Table 5 of [CROSS_MODEL_RESULTS.md](CROSS_MODEL_RESULTS.md).

---

## Quick-Start Prompt for the Executing B200 Agent

```text
Checkout branch `exp/residual-mcpo` (`git fetch origin && git checkout exp/residual-mcpo && git pull origin exp/residual-mcpo`) and execute the Stage-2 B200 Slurm runbook in `modal_exp/PATCHED_MCPO_B200_HANDOFF.md`:
- Single critic ONLY: `mean_mcpo_patched` (`--critic mean_mcpo_patched --critic-mlp-lr 3e-4`, 6 critic bug fixes isolated on the exact same L-layer MLP skeleton). Do NOT run `residual_mcpo` or `logit_sum_ridge`.
- Exact 4 remaining runs to complete the 6/6 matrix (existing B200 container `mlcppo-b200-vllm0171.sqsh` + existing `/scratch/pushkar/mlc-ppo` models/datasets work as-is — no container rebuild needed!):
  1. `olmo3_7b` × `DAPO-Math-17K` (`train_dapo_local.py` -> `mature_eval` + `greedy4` @ `tok_1M / tok_5M / final`)
  2. `olmo3_7b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
  3. `smollm3_3b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
  4. `qwen3_4b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
- Locked Recipe (exact Stage-1 & baseline parity): `10M` tokens, `critic_epochs=1`, `bs=32/mb=8`, `seed=42`, LoRA `r=32/alpha=64`, actor `lr=1e-5`, `--critic-mlp-lr 3e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`, thinking ON, `16,384` cap ONLY, unbiased combinatorial `pass@k`.
- Always submit via `swb backlog --requeue --signal=B:USR1@120 --time=06:00:00` using `modal_exp/slurm/run_gpu.sbatch`.
- Run Phase 0 (unit test + 1-step `olmo3_7b` smoke gate) first, delete `runs/smoke_*`, then launch all 4 Stage-2 training jobs in parallel, followed by their full evals.
- Verify `0` verifier errors across every `(checkpoint, benchmark)` pair, `generated_tokens >= 10.0M`, `sync_max < 0.005`, `bf16_sat == 0`, upload all 4 runs (excluding `**/train_state.pt`, `latest/**`, AND `**/README.md`) + evals to `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`, update `modal_exp/DAPO_RESULTS.md` and `modal_exp/CROSS_MODEL_RESULTS.md` (completing the full 6/6 row in Table 5 + Table 6!), commit & push to `exp/residual-mcpo` using git identity `thepushkarp <thepushkarp@gmail.com>`, and never touch upstream files outside `modal_exp/`.
```

---

## 1. Locked Protocol & What Changed in `mean_mcpo_patched`

- **Code:** Already implemented and verified in `modal_exp/slurm/critic_heads.py`, `train_dapo_local.py`, and `train_guru_local.py` on `exp/residual-mcpo`.
- **Container & Assets:** Uses the **exact existing** `/scratch/pushkar/mlc-ppo/images/mlcppo-b200-vllm0171.sqsh` container and existing pinned snapshots under `/scratch/pushkar/mlc-ppo/models/` (`qwen3_4b_1cfa9a720891`, `qwen3_4b_eagle3`, `smollm3_3b_a07cc9a04f16`, `olmo3_7b_b33130b7de49`) and datasets (`dapo_17k`, `guru`, `unified_16k`). **No image rebuild needed.**
- **6 Isolated Critic Fixes (`PatchedMeanMCPO`, same `L` × `d→256→SiLU→1` MLP structure):**
  1. Average logits across all `L` layers + shared scalar bias `b₀`, then apply one final sigmoid (`aux = 0.0`).
  2. Token-weighted `BCEWithLogits` with fixed divisor (`mb × max_completion_len`).
  3. Direct pre-norm block hooks on `model.layers[0..L-1]` (`output_hidden_states=False`).
  4. Parameter-free FP32 `RMSNorm₀` (backbone `rms_norm_eps`) instead of learnable `LayerNorm`.
  5. Step-1 `batch_loo` baseline + zero-init final linear weights + `b₀ = logit(clip(mean_R_step1, 0.05, 0.95))`.
  6. Critic AdamW: `--critic-mlp-lr 3e-4`, `betas=(0.9, 0.99)`, `weight_decay=0.01` on weights (`0.0` on biases).
- **Important Memory Note for `olmo3_7b`:** `mean_mcpo_patched` caches `32L × 4096d` BF16 pre-norm features on CPU host RAM (~40–60 GiB per 32-rollout batch). B200 nodes have ample host RAM (512 GiB–2 TiB) and 180 GB VRAM, so `--vllm-gpu-mem-util 0.45` fits comfortably; still verify in Phase 0 smoke gate!

---

## 2. Phase 0 — Sync Branch, Unit Test & 1-Step `olmo3_7b` Smoke Gate (~10 min)

```bash
cd /scratch/pushkar/code/MLC-PPO
git fetch origin && git checkout exp/residual-mcpo && git pull origin exp/residual-mcpo
git config user.name "thepushkarp"
git config user.email "thepushkarp@gmail.com"

# Verify all 3 pinned models & datasets exist on /scratch/pushkar/mlc-ppo (no-op if already prepped)
python modal_exp/slurm/prep_all.py --models qwen3_4b,smollm3_3b,olmo3_7b

# 1. Run PyTorch critic unit tests on 1 GPU (~1 min)
swb backlog --requeue --signal=B:USR1@120 --time=00:20:00 \
  -J test_critic_heads -o /scratch/pushkar/mlc-ppo/logs/test_critic_heads-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/test_critic_heads.py

# 2. 1-step smoke check on the largest model (olmo3_7b) for BOTH DAPO and GURU (~5 min)
swb backlog --requeue --signal=B:USR1@120 --time=00:45:00 \
  -J smoke_o3_dapo_mp -o /scratch/pushkar/mlc-ppo/logs/smoke_o3_dapo_mp-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_dapo_local.py \
    --model olmo3_7b --run-name smoke_olmo3_dapo_mp --critic mean_mcpo_patched \
    --critic-mlp-lr 3e-4 --batch-size 32 --mini-batch-size 8 --max-steps 1

swb backlog --requeue --signal=B:USR1@120 --time=00:45:00 \
  -J smoke_o3_guru_mp -o /scratch/pushkar/mlc-ppo/logs/smoke_o3_guru_mp-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_guru_local.py \
    --model olmo3_7b --run-name smoke_olmo3_guru_mp --critic mean_mcpo_patched \
    --critic-mlp-lr 3e-4 --batch-size 32 --mini-batch-size 8 --max-steps 1
```

**Gate G0 (Must pass before Phase 1):**
- `test_critic_heads.py` prints `ALL 5 UNIT TESTS PASSED`.
- Both smoke runs print `Step-1 batch_loo baseline + calibrated b0=...`, `sync < 0.005`, `err=0`, `bf16_sat == 0`, zero OOM.
- Clean up smoke directories immediately: `rm -rf /scratch/pushkar/mlc-ppo/runs/smoke_olmo3_*`.

---

## 3. Phase 1 — Launch All 4 Stage-2 `mean_mcpo_patched` Training Runs in Parallel (~2–3.5h wall-clock on B200)

Submit all 4 jobs concurrently on `swb backlog` (preemption-safe via `USR1@120` + automatic resume from `latest/`):

```bash
# 1. OLMo-3-7B on DAPO-Math-17K (highest priority — completes 3/3 model families on DAPO!)
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J od_mp_patched -o /scratch/pushkar/mlc-ppo/logs/od_mp_patched-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_dapo_local.py \
    --model olmo3_7b --run-name dapo_olmo3_7b_mean_mcpo_patched_bs32_s42 \
    --critic mean_mcpo_patched --critic-mlp-lr 3e-4 \
    --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42

# 2. OLMo-3-7B on GURU
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J og_mp_patched -o /scratch/pushkar/mlc-ppo/logs/og_mp_patched-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_guru_local.py \
    --model olmo3_7b --run-name guru_olmo3_7b_mean_mcpo_patched_bs32_s42 \
    --critic mean_mcpo_patched --critic-mlp-lr 3e-4 \
    --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42

# 3. SmolLM3-3B on GURU
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J sg_mp_patched -o /scratch/pushkar/mlc-ppo/logs/sg_mp_patched-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_guru_local.py \
    --model smollm3_3b --run-name guru_smollm3_3b_mean_mcpo_patched_bs32_s42 \
    --critic mean_mcpo_patched --critic-mlp-lr 3e-4 \
    --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42

# 4. Qwen3-4B on GURU (automatically uses EAGLE-3 drafter via spec_method="auto")
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J qg_mp_patched -o /scratch/pushkar/mlc-ppo/logs/qg_mp_patched-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_guru_local.py \
    --model qwen3_4b --run-name guru_qwen3_4b_mean_mcpo_patched_bs32_s42 \
    --critic mean_mcpo_patched --critic-mlp-lr 3e-4 \
    --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42
```

**Gate G1 (Verify on all 4 `metrics.jsonl` before / alongside eval):**
- `generated_tokens >= 10,000,000`
- `verify/error_rate == 0.0` (every step)
- `critic/bf16_sat_frac == 0.0`
- `sync_max < 0.005`
- `final/adapter_config.json` present.

---

## 4. Phase 2 — Locked `16k` Evaluations (Submit as Each Run Finishes)

### 2A. `OLMo-3-7B` DAPO (`mature_eval` + `greedy4` milestones)
```bash
RUN="dapo_olmo3_7b_mean_mcpo_patched_bs32_s42"

# Primary 6-bench mature_eval (can also parallelize splits with --benchmarks if desired)
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J ev_od_mp_mat -o /scratch/pushkar/mlc-ppo/logs/ev_od_mp_mat-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
    --model olmo3_7b --label ${RUN}_final --adapter-rel-path runs/${RUN}/final --suite mature_eval

# greedy4 trajectory (tok_1M, tok_5M, final)
for TAG in tok_1M tok_5M final; do
  swb backlog --requeue --signal=B:USR1@120 --time=04:00:00 \
    -J ev_od_mp_${TAG}_g4 -o /scratch/pushkar/mlc-ppo/logs/ev_od_mp_${TAG}_g4-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
      --model olmo3_7b --label ${RUN}_${TAG} --adapter-rel-path runs/${RUN}/${TAG} --suite greedy4
done
```

### 2B. All 3 GURU Runs (`unified_16k`, 7 benchmarks each)
```bash
for M in olmo3_7b smollm3_3b qwen3_4b; do
  RUN="guru_${M}_mean_mcpo_patched_bs32_s42"
  swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
    -J ev_${M}_g_mp -o /scratch/pushkar/mlc-ppo/logs/ev_${M}_g_mp-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_unified_16k_local.py \
      --model ${M} --method ${RUN}_final --adapter-rel-path runs/${RUN}/final --mode all
done
```
*(If any GURU eval approaches 5h, shard `olympiad_math`, `lcb_v6`, or `guru_193_s4` with `--mode gen --shard-idx 0..N-1` + `--mode score`, exactly as supported in `eval_unified_16k_local.py`.)*

---

## 5. Phase 3 — Canonical Hugging Face Archive & Final 6/6 Results Update

**CRITICAL HF UPLOAD RULE:** Always pass `--exclude "**/train_state.pt" --exclude "latest/**" --exclude "**/README.md"`! (PEFT writes `base_model: /scratch/...` into `README.md`, which Hugging Face Hub rejects with HTTP 400 unless excluded.)

```bash
export HF_TOKEN="<write_token_for_thepushkarp>"
DATA_ROOT="/scratch/pushkar/mlc-ppo"

# 1. OLMo-3-7B DAPO checkpoints + mature_eval
hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  "${DATA_ROOT}/runs/dapo_olmo3_7b_mean_mcpo_patched_bs32_s42" \
  "checkpoints/dapo-math-17k/olmo3-7b-thinking/mean_mcpo_patched_bs32_s42" \
  --repo-type model --exclude "**/train_state.pt" --exclude "latest/**" --exclude "**/README.md" \
  --commit-message "Add dapo-math-17k/olmo3-7b-thinking/mean_mcpo_patched_bs32_s42"

hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
  "${DATA_ROOT}/evals/dapo_17k/dapo_olmo3_7b_mean_mcpo_patched_bs32_s42_final/mature_eval" \
  "evals/dapo-math-17k/mature_16k_olmo3/dapo_olmo3_7b_mean_mcpo_patched_bs32_s42_final/mature_eval" \
  --repo-type model --commit-message "Add OLMo-3-7B DAPO mean_mcpo_patched mature_eval"

# 2. All 3 GURU checkpoints + unified_16k evals
for PAIR in "olmo3_7b:olmo3-7b-thinking:olmo3" "smollm3_3b:smollm3-3b-thinking:smollm3" "qwen3_4b:qwen3-4b-thinking:qwen3"; do
  IFS=":" read -r M VAR SHORT <<< "$PAIR"
  RUN="guru_${M}_mean_mcpo_patched_bs32_s42"
  hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
    "${DATA_ROOT}/runs/${RUN}" \
    "checkpoints/guru/${VAR}/mean_mcpo_patched_bs32_s42" \
    --repo-type model --exclude "**/train_state.pt" --exclude "latest/**" --exclude "**/README.md" \
    --commit-message "Add guru/${VAR}/mean_mcpo_patched_bs32_s42"

  hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
    "${DATA_ROOT}/evals/unified_16k/${RUN}_final" \
    "evals/guru/unified_16k_${SHORT}/${RUN}_final" \
    --repo-type model --exclude "**/shard_*.jsonl" \
    --commit-message "Add ${M} GURU mean_mcpo_patched unified_16k eval"
done
```

### Final Git Commit Checklist (`exp/residual-mcpo`)
1. Confirm **`0` verifier errors** across all 4 Stage-2 eval suites.
2. Update:
   - `modal_exp/DAPO_RESULTS.md`: add `mean_mcpo_patched` row to **Table A** (`Qwen3-4B` GURU `unified_16k`) + `C2` training diagnostics.
   - `modal_exp/CROSS_MODEL_RESULTS.md`: add `mean_mcpo_patched` rows to **Table 1** (`SmolLM3-3B` GURU), **Table 3** (`OLMo-3-7B` GURU), **Table 4** (`OLMo-3-7B` DAPO + `greedy4`), and **Table 5** (complete **6 / 6** cross-model synthesis row comparing `mean_mcpo_patched` directly against `poise`, `final_head`, `prompt_v0`, `dr_grpo`, legacy `mean_mcpo`, and `batch_loo`!).
3. Commit and push cleanly to `origin/exp/residual-mcpo` (touching ONLY `modal_exp/` files).
