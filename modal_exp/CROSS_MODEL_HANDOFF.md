# Agent Handoff & Execution Plan: Cross-Model `16k` Thinking-ON Suite (`SmolLM3-3B` + `OLMo-3-7B` × `GURU` + `DAPO-Math-17K`)

> **ACTIVE STAGE-2 FOLLOW-UP (`mean_mcpo_patched`, branch `exp/residual-mcpo`):**
> The core 24-run cross-model matrix below is **COMPLETE** (see `modal_exp/CROSS_MODEL_RESULTS.md`).
> Stage 1 of our `mean_mcpo_patched` critic bug-fix follow-up (`SmolLM3-3B` DAPO = **45.61% / `+1.06 pp`**, `Qwen3-4B` DAPO = **57.77% / `+1.78 pp`, #1 5-OOD `@4` = 71.11%**) is also **COMPLETE** and archived on HF.
> **Next task on B200:** Run the remaining **4 Stage-2 `mean_mcpo_patched` cells** (`olmo3_7b` DAPO & GURU, `smollm3_3b` GURU, `qwen3_4b` GURU) — full step-by-step Slurm commands are below and in [PATCHED_MCPO_B200_HANDOFF.md](PATCHED_MCPO_B200_HANDOFF.md).

## Active Quick-Start Prompt — Stage-2 `mean_mcpo_patched` (B200 Slurm)

```text
Checkout branch `exp/residual-mcpo` (`git fetch origin && git checkout exp/residual-mcpo && git pull origin exp/residual-mcpo`) and execute the Stage-2 B200 Slurm runbook in `modal_exp/PATCHED_MCPO_B200_HANDOFF.md`:
- Single critic ONLY: `mean_mcpo_patched` (`--critic mean_mcpo_patched --critic-mlp-lr 3e-4`). Do NOT run `residual_mcpo` or `logit_sum_ridge`.
- Exact 4 remaining runs to complete the 6/6 matrix (existing B200 container `mlcppo-b200-vllm0171.sqsh` + existing `/scratch/pushkar/mlc-ppo` models/datasets work as-is — no container rebuild needed!):
  1. `olmo3_7b` × `DAPO-Math-17K` (`train_dapo_local.py` -> `mature_eval` + `greedy4` @ `tok_1M / tok_5M / final`)
  2. `olmo3_7b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
  3. `smollm3_3b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
  4. `qwen3_4b` × `GURU` (`train_guru_local.py` -> 7-bench `unified_16k`)
- Locked Recipe: `10M` tokens, `critic_epochs=1`, `bs=32/mb=8`, `seed=42`, LoRA `r=32/alpha=64`, actor `lr=1e-5`, `--critic-mlp-lr 3e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`, thinking ON, `16,384` cap ONLY, unbiased combinatorial `pass@k`.
- Always submit via `swb backlog --requeue --signal=B:USR1@120 --time=06:00:00` using `modal_exp/slurm/run_gpu.sbatch`.
- Run Phase 0 (unit test + 1-step `olmo3_7b` smoke gate) first, delete `runs/smoke_*`, then launch all 4 Stage-2 training jobs in parallel, followed by their full evals.
- Verify `0` verifier errors across every `(checkpoint, benchmark)` pair, `generated_tokens >= 10.0M`, `sync_max < 0.005`, `bf16_sat == 0`, upload all 4 runs (excluding `**/train_state.pt`, `latest/**`, AND `**/README.md`) + evals to `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`, update `modal_exp/DAPO_RESULTS.md` and `modal_exp/CROSS_MODEL_RESULTS.md` (completing the full 6/6 row in Table 5 + Table 6!), commit & push to `exp/residual-mcpo` using git identity `thepushkarp <thepushkarp@gmail.com>`, and never touch upstream files outside `modal_exp/`.
```

---

## Archive: Completed Core 24-Run Cross-Model Handoff (`exp/cross-model-16k`)

This document is a **complete, self-contained Slurm B200 execution handoff** for replicating our locked `16k` thinking-ON `Qwen3-4B` protocol across **two independent non-Qwen model families** (`HuggingFaceTB/SmolLM3-3B` and `allenai/Olmo-3-7B-Instruct-DPO`) on **both** `GURU` and `DAPO-Math-17K` (`branch: exp/cross-model-16k`).

### Original Quick-Start Prompt (Completed)

```text
Checkout branch `exp/cross-model-16k` (`git fetch origin && git checkout exp/cross-model-16k`) and execute the complete cross-model Slurm B200 runbook in `modal_exp/CROSS_MODEL_HANDOFF.md`:
- Models (both non-Qwen families, exact pinned revisions in `modal_exp/slurm/models.py`):
  1. `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B@a07cc9a04f16`, 36L, POISE middle layer L19, top_k=-1, n-gram drafting)
  2. `olmo3_7b` (`allenai/Olmo-3-7B-Instruct-DPO@b33130b7de49`, 32L, POISE middle layer L16, top_k=-1, n-gram drafting)
- Datasets: BOTH `GURU` (7-bench `unified_16k`) AND `DAPO-Math-17K` (`greedy4` @ 1M/5M/10M + 6-bench `mature_eval`).
- Arms (Core 6 per model x dataset = 24 runs + 2 Base models): `mean_mcpo`, `prompt_v0`, `batch_loo`, `dr_grpo` (G=4), `final_head`, `poise`.
- Locked Recipe (exact Qwen3-4B parity): `10M` tokens, `critic_epochs=1`, `bs=32/mb=8`, `seed=42`, LoRA `r=32/alpha=64`, `lr=1e-5`, `critic_lr=1e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`, `weight_decay=0.0`, thinking ON, `16,384` cap ONLY (no 8k evals, no 32k cap), unbiased combinatorial `pass@k`.
- Run Phase 0 prep + 1-step smoke gates for both models first, then Phase 1 (`smollm3_3b` Base + 12 runs + evals), then Phase 2 (`olmo3_7b` Base + 12 runs + evals).
- Confirm 0 verifier errors across every `(checkpoint, benchmark)` pair, `sync_max < 0.005`, `bf16_sat == 0`, upload all adapters (excluding `train_state.pt` and `latest/`) + evals + SHA-256 manifests directly into the canonical paths on private HF repo `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`, commit `modal_exp/CROSS_MODEL_RESULTS.md` to `exp/cross-model-16k` using git/HF identity `thepushkarp` (`thepushkarp@gmail.com`), and never touch upstream files.
```

---

## 1. Scientific Goal & Locked-In Protocol

### Why We Are Running This
- Our `Qwen3-4B` `16k` results (`modal_exp/DAPO_RESULTS.md`, PR #2) established that 1-rollout critics beat fair `dr_grpo (G=4)` on both `GURU` and `DAPO-Math-17K`, with `mean_mcpo` #1 on `DAPO` and top-2 on `GURU`.
- However, `Qwen3-4B` starts very strong (`66%` GURU, `76%` DAPO Val), compressing effect sizes (`0.8–2.3 pp`) and leaving open two core reviewer questions:
  1. **Cross-family generalization:** Do these rankings hold on completely independent non-Qwen architectures?
  2. **Higher-headroom separation:** On models starting at `23–28%` GURU (`SmolLM3-3B` and `OLMo-3-7B`), do `mean_mcpo`, `prompt_v0`, `batch_loo`, `final_head`, `poise`, and `dr_grpo` separate cleanly?

### Locked-In Constraints (DO NOT Violate)
1. **Exact pinned models (`modal_exp/slurm/models.py`):**
   - `smollm3_3b`: `HuggingFaceTB/SmolLM3-3B` @ `a07cc9a04f16550a088caea529712d1d335b0ac1` (`36` layers, POISE L19 / `hidden_states[20]`, `eval_top_k=-1`, `eval_max_num_seqs=256`, `ngram` drafting, `strftime_now` date frozen deterministically to `"20 November 2026"`).
   - `olmo3_7b`: `allenai/Olmo-3-7B-Instruct-DPO` @ `b33130b7de49f0c2553b5c2b3bc8409ff3e627d1` (`32` layers, POISE L16 / `hidden_states[17]`, `eval_top_k=-1`, `eval_max_num_seqs=128`, `ngram` drafting).
2. **Exact `Qwen3-4B` recipe parity:** `10,000,000` generated tokens, `critic_epochs=1`, `bs=32 / mb=8`, `seed=42`, LoRA `r=32, α=64` (all 7 linear projections), `lr=1e-5`, `critic_lr=1e-4`, symmetric `clip=0.20`, `KL=0.0`, `ppo_epochs=2`, `weight_decay=0.0`, `max_prompt_length=4096`, **`max_completion_length=16384`** (`16k` ONLY — do NOT run `8k` or `32k` evals).
3. **Core 6 arms per `(model, dataset)` = `24` runs total (+ `2` Base models):**
   - `mean_mcpo` (all layers per-token: 36L on SmolLM3, 32L on OLMo3)
   - `prompt_v0` (all layers @ `t=0` prompt-only)
   - `batch_loo` (zero-parameter 1-rollout LOO)
   - `dr_grpo` (`G=4` group-mean, no `/std`)
   - `final_head` (final layer per-token: L36 on SmolLM3, L32 on OLMo3)
   - `poise` (official `holi-lab/POISE` `G=2` sibling-swap + middle-layer `last_n_mean(10)` + 3 entropy scalars)
4. **Zero upstream file edits:** Keep all code/results under `modal_exp/` on branch `exp/cross-model-16k`.
5. **Identity:** `git config user.name "thepushkarp"` and `git config user.email "thepushkarp@gmail.com"`.

---

## 2. Phase 0 — Prep Models & 1-Step Smoke Gates (Required Before Full Runs)

### Step 0.1: Download / Symlink Pinned Models (CPU worker, reuses existing GURU/DAPO/U16K data!)
```bash
git fetch origin && git checkout exp/cross-model-16k
git config user.name "thepushkarp"
git config user.email "thepushkarp@gmail.com"

# Downloads HuggingFaceTB/SmolLM3-3B@a07cc9a04f16 and allenai/Olmo-3-7B-Instruct-DPO@b33130b7de49
# (reuses /scratch/shared/hf_home/hub snapshots if present, and reuses existing GURU/DAPO/U16K splits!)
python modal_exp/slurm/prep_all.py --models smollm3_3b,olmo3_7b
```

### Step 0.2: 1-Step Smoke Verification (`poise` + `mean_mcpo` on both models)
Run a 1-step smoke check (`--max-steps 1 --token-budget 500000`) on `smollm3_3b` and `olmo3_7b` with `--critic poise` and `--critic mean_mcpo` via `run_gpu.sbatch` before launching the 24 full runs:
```bash
# Verify middle-layer hook, multi-EOS stop_token_ids, n-gram drafting, vLLM+PyTorch memory fit, and 0 verify errors!
for M in smollm3_3b olmo3_7b; do
  swb backlog --requeue --signal=B:USR1@120 --time=01:00:00 \
    -J smoke_${M}_poise -o /scratch/pushkar/mlc-ppo/logs/smoke_${M}_poise-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_dapo_local.py \
      --model ${M} --run-name smoke_${M}_dapo_poise --critic poise --max-steps 1
done
```
**Gate G0 (Must pass before launching Phase 1/2):**
- `[unit-test <model>] Verified hidden_states[idx] == model.layers[0idx] (max_err < 1e-4)` printed cleanly for both models.
- `verify/error_rate == 0.0`, `sync/vllm_median_abs_dev < 0.005`, `critic/bf16_sat_frac == 0.0`, no OOM on `olmo3_7b` (`max_num_seqs=32`, `gpu_memory_utilization=0.45`).
- Delete `runs/smoke_*` directories after Gate G0 passes so they are never uploaded.

---

## 3. Phase 1 — `SmolLM3-3B` (`smollm3_3b`, 12 Runs + Base)

### 1A. Base `SmolLM3-3B` Evaluations (Gate G1)
```bash
# Base GURU Unified 16k (all 7 benchmarks)
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J smol_base_u16k -o /scratch/pushkar/mlc-ppo/logs/smol_base_u16k-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_unified_16k_local.py \
    --model smollm3_3b --method smollm3_3b_base --mode all

# Base DAPO greedy4 + mature_eval (all 6 DAPO benchmarks with trl_math grader)
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J smol_base_dapo_g4 -o /scratch/pushkar/mlc-ppo/logs/smol_base_dapo_g4-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
    --model smollm3_3b --label smollm3_3b_dapo_base --suite greedy4

swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J smol_base_dapo_mat -o /scratch/pushkar/mlc-ppo/logs/smol_base_dapo_mat-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
    --model smollm3_3b --label smollm3_3b_dapo_base --suite mature_eval
```
**Gate G1:** Confirm `errors == 0` across all Base benchmarks and healthy thinking-ON baseline scores (expected ~27–35% GURU, ~80%+ MATH-500).

### 1B. `SmolLM3-3B` on `GURU` (6 Arms + 7-Bench `unified_16k` Evals)
```bash
for C in mean_mcpo prompt_v0 batch_loo dr_grpo final_head poise; do
  RUN="smollm3_3b_guru_${C}_10m_bs32_s42"
  swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
    -J sg_${C} -o /scratch/pushkar/mlc-ppo/logs/sg_${C}-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_guru_local.py \
      --model smollm3_3b --run-name ${RUN} --critic ${C} \
      --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42
done

# After each run completes (final/adapter_config.json present), run all 7 unified_16k benchmarks:
for C in mean_mcpo prompt_v0 batch_loo dr_grpo final_head poise; do
  RUN="smollm3_3b_guru_${C}_10m_bs32_s42"
  swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
    -J ev_sg_${C} -o /scratch/pushkar/mlc-ppo/logs/ev_sg_${C}-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_unified_16k_local.py \
      --model smollm3_3b --method smollm3_3b_guru_${C}_bs32_s42 \
      --adapter-rel-path runs/${RUN}/final --mode all
done
```

### 1C. `SmolLM3-3B` on `DAPO-Math-17K` (6 Arms + `greedy4` Milestones + `mature_eval`)
```bash
for C in mean_mcpo prompt_v0 batch_loo dr_grpo final_head poise; do
  RUN="smollm3_3b_dapo_${C}_10m_bs32_mb8_s42"
  swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
    -J sd_${C} -o /scratch/pushkar/mlc-ppo/logs/sd_${C}-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_dapo_local.py \
      --model smollm3_3b --run-name ${RUN} --critic ${C} \
      --token-budget 10000000 --batch-size 32 --mini-batch-size 8 --critic-epochs 1 --seed 42
done

# Evals: greedy4 on tok_1M (mean_mcpo) + tok_5M & final (all 6 arms), plus mature_eval on final (all 6 arms):
for C in mean_mcpo prompt_v0 batch_loo dr_grpo final_head poise; do
  RUN="smollm3_3b_dapo_${C}_10m_bs32_mb8_s42"
  for TAG in tok_5M final; do
    swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
      -J ev_sd_${C}_${TAG}_g4 -o /scratch/pushkar/mlc-ppo/logs/ev_sd_${C}_${TAG}_g4-%j.out \
      modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
        --model smollm3_3b --label ${RUN}_${TAG} --adapter-rel-path runs/${RUN}/${TAG} --suite greedy4
  done
  swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
    -J ev_sd_${C}_mat -o /scratch/pushkar/mlc-ppo/logs/ev_sd_${C}_mat-%j.out \
    modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
      --model smollm3_3b --label ${RUN}_final --adapter-rel-path runs/${RUN}/final --suite mature_eval
done
# Plus tok_1M greedy4 for mean_mcpo:
swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
  -J ev_sd_mcpo_1m_g4 -o /scratch/pushkar/mlc-ppo/logs/ev_sd_mcpo_1m_g4-%j.out \
  modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/eval_dapo_local.py \
    --model smollm3_3b --label smollm3_3b_dapo_mean_mcpo_10m_bs32_mb8_s42_tok_1M \
    --adapter-rel-path runs/smollm3_3b_dapo_mean_mcpo_10m_bs32_mb8_s42/tok_1M --suite greedy4
```

---

## 4. Phase 2 — `OLMo-3-7B` (`olmo3_7b`, 12 Runs + Base)

Identical commands as Phase 1, replacing `--model smollm3_3b` → `--model olmo3_7b` and prefix `smollm3_3b_` → `olmo3_7b_`:
- Base evals: `olmo3_7b_base` (`unified_16k`), `olmo3_7b_dapo_base` (`greedy4` + `mature_eval`)
- GURU 6 arms: `olmo3_7b_guru_{mean_mcpo,prompt_v0,batch_loo,dr_grpo,final_head,poise}_10m_bs32_s42` → `eval_unified_16k_local.py --model olmo3_7b --method olmo3_7b_guru_${C}_bs32_s42`
- DAPO 6 arms: `olmo3_7b_dapo_{mean_mcpo,prompt_v0,batch_loo,dr_grpo,final_head,poise}_10m_bs32_mb8_s42` → `eval_dapo_local.py --model olmo3_7b` (`tok_1M` for `mean_mcpo`, `tok_5M` & `final` `greedy4`, `final` `mature_eval`)

*(Note: If any `olmo3_7b` unified_16k benchmark takes >5h in a single job, shard `olympiad_math`, `lcb_v6`, and `guru_193_s4` using `--mode gen --shard-idx 0..N-1` followed by `--mode score`, exactly as supported in `eval_unified_16k_local.py`.)*

---

## 5. Canonical Hugging Face Upload & Final Reporting Checklist

Follow the exact canonical layout on private repo **[`thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`](https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints)** (**NEVER upload `train_state.pt` or `latest/`, and NEVER commit weights to GitHub**):

```bash
export HF_TOKEN="<write_token_for_thepushkarp>"

# 1. Checkpoints (for M_KEY/HF_VAR in smollm3_3b:smollm3-3b-thinking and olmo3_7b:olmo3-7b-thinking)
#    GURU:  checkpoints/guru/<hf_variant>/<method>_bs32_s42/{metrics.jsonl, tok_5M/, final/}
#    DAPO:  checkpoints/dapo-math-17k/<hf_variant>/<method>_bs32_s42/{metrics.jsonl, tok_1M/, tok_5M/, final/}
for PAIR in "smollm3_3b:smollm3-3b-thinking" "olmo3_7b:olmo3-7b-thinking"; do
  M="${PAIR%%:*}"; VAR="${PAIR##*:}"
  for C in mean_mcpo prompt_v0 batch_loo dr_grpo final_head poise; do
    hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
      "${MLC_PPO_DATA_ROOT}/runs/${M}_guru_${C}_10m_bs32_s42" \
      "checkpoints/guru/${VAR}/${C}_bs32_s42" \
      --type model --exclude "**/train_state.pt" --exclude "latest/**" \
      --commit-message "Add guru/${VAR}/${C}_bs32_s42"

    hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
      "${MLC_PPO_DATA_ROOT}/runs/${M}_dapo_${C}_10m_bs32_mb8_s42" \
      "checkpoints/dapo-math-17k/${VAR}/${C}_bs32_s42" \
      --type model --exclude "**/train_state.pt" --exclude "latest/**" \
      --commit-message "Add dapo-math-17k/${VAR}/${C}_bs32_s42"
  done
done

# 2. Eval outputs (summary.json + scored.jsonl; omit raw shard_*.jsonl if huge, keep scored.jsonl + summary.json)
#    GURU: evals/guru/unified_16k_<model_short>/<method>/
#    DAPO: evals/dapo-math-17k/mature_16k_<model_short>/<label>/
```

3. **Update HF `manifests/` & `README.md`:** Add `manifests/guru_smollm3-3b-thinking.json`, `manifests/dapo-math-17k_smollm3-3b-thinking.json`, `manifests/guru_olmo3-7b-thinking.json`, and `manifests/dapo-math-17k_olmo3-7b-thinking.json` with `adapter_model.safetensors` SHA-256 checksums.
4. **Publish `modal_exp/CROSS_MODEL_RESULTS.md` on branch `exp/cross-model-16k`:**
   - **Table 1 (`SmolLM3-3B` GURU `16k` `pass@k`):** Unified table (`GURU-193 @1/@2/@4`, `Len/Trunc/Loops`, `Olympiad`, `AIME '24/'25/'26`, `AIME 3-Yr @1/@4/@8/@16`, `LCB v6`, `GPQA-198`, `Ext. Avg @1/@4`).
   - **Table 2 (`SmolLM3-3B` DAPO `16k` `pass@k` + `greedy4` trajectory & diagnostics).**
   - **Table 3 (`OLMo-3-7B` GURU `16k` `pass@k`).**
   - **Table 4 (`OLMo-3-7B` DAPO `16k` `pass@k` + `greedy4` trajectory & diagnostics).**
   - **Table 5 (3-Family Cross-Model Synthesis: `Qwen3-4B` vs `SmolLM3-3B` vs `OLMo-3-7B` across `GURU` + `DAPO`):** Answer directly whether `mean_mcpo` beats `batch_loo`, `prompt_v0`, `final_head`, `poise`, and `dr_grpo` on higher-headroom non-Qwen families, and whether critic EV separates the methods!
