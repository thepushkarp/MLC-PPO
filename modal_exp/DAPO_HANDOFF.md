# Agent Handoff & Execution Plan: Mature 2-Dataset `16k` Thinking-ON Suite (`GURU` Add-On + `DAPO-Math-17K`)

This document is a **complete, self-contained execution handoff** for running our mature **`16k` thinking-ON** benchmark suite on a separate machine (`branch: exp/dapo-mlc-ppo`).

## Quick-Start Prompt for the Executing Agent

```text
Checkout branch `exp/dapo-mlc-ppo` (`git fetch origin && git checkout exp/dapo-mlc-ppo`) and execute the full runbook in `modal_exp/DAPO_HANDOFF.md`:
- Part A (GURU 16k add-on): Train `step5_dr_grpo_10m_bs32_s42` (`dr_grpo`, G=4, seed=42) and run all 7 Unified 16k benchmarks (no 8k evals).
- Part B (DAPO-Math-17K mature 6-arm 16k suite): Run Stage 0 (verify Gate G1), Stage 1 (`mean_mcpo`), and Stage 2 (`prompt_v0`, `batch_loo`, `dr_grpo`, `final_head`, `poise_l19`) — all required, strictly seed=42, thinking ON, symmetric clip=0.20, 16k evals only, unbiased pass@k.
- Always use `modal run --detach` (or local B200s if running bare-metal), verify Gate G1 after Stage 0 and Stage 1 health before launching Stage 2, confirm 0 verifier errors and 0 active Modal jobs at completion, upload trained LoRA adapters + eval summaries/scored.jsonl to private HF repo `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints` (`https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`), push code/tables to `thepushkarp/MLC-PPO` (`exp/dapo-mlc-ppo`) using git/HF identity `thepushkarp` (`thepushkarp@gmail.com`), and report the final pass@k tables + 1M/5M/10M trajectories + cross-dataset findings.
```

---

## 1. Scientific Goal & Locked-In Protocol

### What We Already Have vs. What This Suite Completes
- On branch `exp/modal-icml27` (Draft PR #2), we already have a **complete, 0-error GURU Table 2 (`16k`, thinking ON)** covering `Base`, `final_head`, `poise_l19`, `batch_loo`, `mean_mcpo`, and `prompt_v0` across all **7 benchmarks** (`GURU-193`, `Olympiad-674`, `GPQA Diamond-198`, `LCB v6-341`, `AIME '24/'25/'26`) with both `pass@1` (`avg@k`) and unbiased combinatorial **`pass@k`**.
- **Two gaps remain for a publication-ready ICML/NeurIPS table:**
  1. **Part A (`GURU` add-on):** Add fair **`dr_grpo (G=4)`** (our exact `bs=32/mb=8`, `10M` tokens, `seed=42`, no `/ std` bias) on `GURU`, evaluated on the **identical 7-benchmark `16k` Unified Suite** (zero `8k` evals!). *(Optional extra ablation: `l19_v0` to separate "multi-layer vs single-layer" from "per-token vs prompt-only".)*
  2. **Part B (`DAPO-Math-17K` 6-arm suite):** Run the **full matched 6-arm comparison** (`mean_mcpo`, `prompt_v0`, `batch_loo`, `dr_grpo (G=4)`, `final_head`, `poise_l19`) on hard math (`DAPO-Math-17K`) with **THINKING ON**, evaluated on our mature **`16k` 6-benchmark suite** (`DAPO Val@4`, `Olympiad-674@4`, `AIME '24/'25/'26@16`, `GPQA Diamond-198@4`) + `greedy4` (`1M/5M/10M`) trajectories, reporting **both `avg@k` (`pass@1`) and unbiased combinatorial `pass@k`**.

### Locked-In Constraints (DO NOT Violate)
1. **Thinking ON everywhere:** `Qwen/Qwen3-4B` (rev `1cfa9a720891`), `AngelSlim/Qwen3-4B_eagle3` speculative drafter, `enable_thinking=True`, `16,384` (16k) max completion cap.
2. **Strictly `16k` evals ONLY:** Do **NOT** run any `8k` evaluations. Every evaluation in Part A and Part B uses `max_tokens=16384`.
3. **Strictly single seed (`seed = 42`):** NO multi-seed runs.
4. **Exact GURU recipe parity:** `10M` generated tokens, `bs = 32 / mb = 8` (~52 rollout batches, ~416 Adam steps), LoRA `r=32, α=64`, `lr = 1e-5`, `critic_lr = 1e-4`, symmetric **`clip = 0.20`** (NO Clip-Higher), `KL = 0.0`, `ppo_epochs = 2`.
5. **All stages are REQUIRED** (Part A GURU `dr_grpo` + Part B DAPO Stage 0, Stage 1, and Stage 2).
6. **Never touch upstream files:** Keep all work under `modal_exp/` on branch `exp/dapo-mlc-ppo`. Do not touch branch `exp/modal-icml27`.
7. **Always use `modal run --detach`** so cloud orchestrators survive machine sleep/disconnect.

---

## 2. Prerequisites on the New Machine

```bash
git fetch origin
git checkout exp/dapo-mlc-ppo

# Set commit/push identity (GitHub & Hugging Face: thepushkarp / thepushkarp@gmail.com)
git config user.name "thepushkarp"
git config user.email "thepushkarp@gmail.com"

# Verify Modal CLI, secrets, and existing persistent volume `mlc-ppo-guru` (if running on Modal)
modal profile current
modal secret list      # must contain `huggingface-secret` (HF_TOKEN) and `wandb-secret` (WANDB_API_KEY)
modal volume list      # must contain `mlc-ppo-guru` (already caches Qwen3-4B, EAGLE-3, and /vol/unified_16k_data!)
```

### Key Scripts (Already Updated & Locally Tested)
- **`modal_exp/train_guru.py`:** Supports `--critic dr_grpo` (`G=4` group-mean baseline, no `/ std`), `--critic l19_v0` (L19 prompt-only critic), and `--mode guru_addon` (`bs=32/mb=8`, `seed=42`, `10M` tokens).
- **`modal_exp/eval_unified_16k.py`:** Registers `step5_dr_grpo_bs32_s42` and `step5_l19_v0_bs32_s42`, runs all 7 `16k` benchmarks (`GURU-193@4`, `Olympiad-674@4`, `AIME '24/'25/'26@16`, `LCB v6-341@4`, `GPQA Diamond-198@4`), and computes exact **unbiased combinatorial `pass@k`** (`k=1,2,4` and `k=1,2,4,8,16` on AIME) in `summary.json` and W&B.
- **`modal_exp/train_dapo.py`:**
  - Dataset: `BytedTsinghua-SIA/DAPO-Math-17k` @ `65877096c24ffa7abc4e4fa5edb95cf3413a5674`, deduped vs `MATH-500` / `AIME ’24` / `AIME ’25`, deterministic `split_seed=42` (`200` `dapo_val`, `200` `dapo_test`, remainder `train`).
  - Critics: `mean_mcpo` (36L per-token), `prompt_v0` (36L @ `t=0`), `batch_loo` (zero-param LOO), `dr_grpo` (`G=4` group-mean, no `/ std`), `final_head` (L36 single-layer), `poise_l19` (official `holi-lab/POISE` `G=2` sibling-swap + L19 `last_n_mean(10)` + 3 entropy scalars).
  - Verifiers: Exact `trl_math` (`math-verify==0.9.0`, `latex2sympy2-extended==1.11.0`, `antlr4-python3-runtime==4.13.2`) + deterministic `GPQA Diamond` A–D grader in network-blocked gVisor CPU containers, stripping `<think>...</think>` cleanly.
  - Fast `B200` Merged-LoRA Eval (`max_num_seqs=256`, `2 CPU / 32 GB RAM`, `~6,000 tok/s`):
    - `greedy4`: `dapo_val (200)`, `math500 (500)`, `aime24 (30)`, `aime25 (30)` at `16k` greedy (`~$1.50/ckpt`).
    - `dapo_val_s4`: `dapo_val (200, avg@4 + pass@k)` at `T=0.6, top_p=0.95, top_k=20, 16k` (`~$1.50/ckpt`) — used for `Base` in Stage 0 because `Base` `Olympiad` / `AIME '24–'26` / `GPQA` are **already cached at `/vol/evals/unified_16k/base/` and reused for `$0`**!
    - `mature_eval`: `dapo_val (200@4)` + `olympiad_math (674@4)` + `aime24/25/26 (30 each@16)` + `gpqa_diamond (198@4)` at `T=0.6, top_p=0.95, top_k=20, 16k` (`~$13/ckpt`), computing exact **unbiased `pass@k`** (`pass@1/2/4` and `pass@1/2/4/8/16` on AIME).
  - Diagnostics logged to W&B (`mlc-ppo-mcpo`): matched-denominator `train/reward_seq_mean` vs `train/baseline_seq_mean`, `train/reward_tok_mean` vs `train/baseline_tok_mean`, `critic/ev_early/mid/late`, `critic/bf16_sat_frac`, `actor/pre_clip_grad_norm`, `actor/grad_clip_hit_frac`, `train/clip_fraction`, `train/truncation_rate`, `train/loop_rate`, `sync/vllm_median_abs_dev`, `sync/tis_frac_gt2`, `dr_grpo/zero_group_frac`, `poise/used_est_frac`.

---

## 3. Master Cost & Schedule Summary (All Thinking ON, `16k` Only, `seed = 42`)

| Phase | What Runs (`Qwen/Qwen3-4B` thinking ON, `bs=32/mb=8`, `10M` tok, `s42`) | Est. All-In Modal Cost | Wall Time |
|---|---|---:|---:|
| **Part A — GURU Add-On** *(Required)* | Train `step5_dr_grpo_10m_bs32_s42` (`G=4`) + full 7-bench `16k` Unified Eval *(+ optional `l19_v0`: `+$40`)* | `~$40` | ~2.2 hrs |
| **Part B — DAPO Stage 0** *(Required)* | Prep `DAPO-Math-17K` + Base `greedy4` & `dapo_val_s4` (reuses cached Base OOD for `$0`) | `~$3` | ~8 min |
| **Part B — DAPO Stage 1** *(Required)* | **`mean_mcpo`** (36L per-token) + `1M/5M/10M greedy4` + `final mature_eval` | `~$37` | ~2.2 hrs |
| **Part B — DAPO Stage 2** *(Required)* | **`prompt_v0`**, **`batch_loo`**, **`dr_grpo (G=4)`**, **`final_head`**, **`poise_l19`** (5 parallel `B200`s) + `5M/10M greedy4` + `final mature_eval` | `~$180` | ~2.5 hrs |
| **Grand Total** | **GURU `dr_grpo` + Full 6-Arm DAPO Mature `16k` Suite** | **`~$260`** *(or `~$300` w/ `l19_v0`)* | **~7 hrs** *(or ~5 hrs if Part A runs alongside Stage 0/1)* |

---

## 4. Step-by-Step Commands

### Part A — GURU `16k` Add-On (`dr_grpo`, `seed = 42`, Zero `8k` Evals!)

#### Step A1: Train `step5_dr_grpo_10m_bs32_s42` on `B200 + EAGLE-3`
```bash
modal run --detach modal_exp/train_guru.py \
  --mode guru_addon \
  --critic dr_grpo \
  --gpu B200 \
  --spec-method eagle3 \
  --token-budget 10000000 \
  --seed 42
```
*(Optional ablation — only if you also want `l19_v0` on GURU for `+$40`: run the same command with `--critic l19_v0`.)*

#### Step A2: Evaluate on All 7 Unified `16k` Benchmarks (Same 7 Columns as Table 2!)
```bash
modal run --detach modal_exp/eval_unified_16k.py \
  --pairs step5_dr_grpo_bs32_s42:guru_193_s4,step5_dr_grpo_bs32_s42:olympiad_math,step5_dr_grpo_bs32_s42:aime_24,step5_dr_grpo_bs32_s42:aime_25,step5_dr_grpo_bs32_s42:aime_26,step5_dr_grpo_bs32_s42:lcb_v6,step5_dr_grpo_bs32_s42:gpqa_diamond
```
*(If `l19_v0` was also trained, evaluate `step5_l19_v0_bs32_s42` on the exact same 7 benchmarks.)*

---

### Part B — DAPO-Math-17K Mature 6-Arm Suite (`16k`, Thinking ON, `seed = 42`)

#### Step B1: Run Stage 0 (Prep + Base Parity Gate G1)
```bash
modal run --detach modal_exp/train_dapo.py --mode stage0
```
**Gate G1 (Check before launching Stage 1):**
- `errors == 0` across `greedy4` and `dapo_val_s4`.
- `cached_base_u16k_reused_free` confirms all 5 cached Base OOD benchmarks (`olympiad_math`, `aime_24`, `aime_25`, `aime_26`, `gpqa_diamond`) are present on `/vol/evals/unified_16k/base/`.
- Base `dapo_val` `greedy4` and `dapo_val_s4` look healthy (expected `~45–60%` with thinking ON at `16k`). If `errors > 0` or scores are near 0%, STOP and inspect chat-template / `<think>` stripping before launching training!

#### Step B2: Run Stage 1 (`Mean MLC-PPO` — Thinking ON, `bs=32/mb=8`, `seed=42`)
```bash
modal run --detach modal_exp/train_dapo.py --mode stage1
```
**Verify Stage 1 health before/while launching Stage 2:**
- `verify/error_rate == 0.0`
- `sync/vllm_median_abs_dev < 0.005` and `sync/tis_frac_gt2 < 0.01`
- `critic/bf16_sat_frac == 0.0`
- No length/loop collapse across `1M → 5M → 10M` `greedy4` checkpoints, and `final mature_eval` completes with `0` errors.

#### Step B3: Run Stage 2 (Required — All 5 Companion Arms in Parallel)
```bash
modal run --detach modal_exp/train_dapo.py --mode stage2
```
Launches all **5 companion arms** in parallel on `5× B200 + EAGLE-3` (`seed=42`, `bs=32/mb=8`, `10M` tokens each):
1. `dapo_think_prompt_v0_10m_bs32_mb8_s42` (36L @ `t=0` prompt-only critic)
2. `dapo_think_batch_loo_10m_bs32_mb8_s42` (zero-parameter 1-rollout LOO)
3. `dapo_think_dr_grpo_10m_bs32_mb8_s42` (fair `G=4` Dr. GRPO group baseline, no `/ std`)
4. `dapo_think_final_head_10m_bs32_mb8_s42` (L36 single-layer critic)
5. `dapo_think_poise_l19_10m_bs32_mb8_s42` (official `holi-lab/POISE` `G=2` sibling-swap + L19 + 3 entropy scalars)

Auto-evaluates `tok_5M` & `final` on `greedy4`, and `final` on `mature_eval` (`dapo_val@4`, `olympiad_math@4`, `aime24/25/26@16`, `gpqa_diamond@4`) with exact unbiased `pass@k`.

---

## 5. Final Verification & Reporting Checklist

1. Confirm **`0` active Modal tasks** (`modal app list`).
2. Download saved summaries & `scored.jsonl` files from Modal volume `mlc-ppo-guru`:
   ```bash
   # Part A (GURU dr_grpo)
   modal volume get mlc-ppo-guru evals/unified_16k/step5_dr_grpo_bs32_s42 ./guru_dr_grpo_u16k/

   # Part B (DAPO Stage 1 + Stage 2)
   modal volume get mlc-ppo-guru evals/dapo_17k/dapo_think_stage1_summary.json ./
   modal volume get mlc-ppo-guru evals/dapo_17k/dapo_think_stage2_summary.json ./
   ```
3. Confirm **`errors == 0`** across EVERY `(checkpoint, benchmark)` pair.
4. **Upload trained LoRA adapters + eval artifacts to our private Hugging Face Hub repo** (**do NOT commit weights to GitHub**), following the canonical directory convention in `modal_exp/README.md`:
   - **Private HF Repo:** [`thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`](https://huggingface.co/thepushkarp/MLC-PPO-DAPO-GURU-checkpoints) (`type: model`, `private: true`)
   - **Path Convention:**
     - Checkpoints: `checkpoints/<dataset>/<model-variant>/<method>_bs<B>_s<seed>/{metrics.jsonl, tok_1M/, tok_5M/, final/}` *(always exclude `train_state.pt` and `latest/`)*
     - Evals: `evals/<dataset>/<suite>/` (`evals/guru/unified_16k/` or `evals/dapo-math-17k/mature_16k/`)
   - Requires `HF_TOKEN` with write access to `thepushkarp`:
     ```bash
     # Part A — GURU dr_grpo adapter + evals
     hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
       ./runs/step5_dr_grpo_10m_bs32_s42 \
       checkpoints/guru/qwen3-4b-thinking/dr_grpo_bs32_s42 \
       --type model --exclude "**/train_state.pt" --exclude "latest/**" \
       --commit-message "Add guru/qwen3-4b-thinking/dr_grpo_bs32_s42"

     hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
       ./guru_dr_grpo_u16k \
       evals/guru/unified_16k/step5_dr_grpo_bs32_s42 \
       --type model --commit-message "Add guru unified_16k evals for dr_grpo_bs32_s42"

     # Part B — Each DAPO arm (mean_mcpo, prompt_v0, batch_loo, dr_grpo, final_head, poise_l19) + evals
     hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
       ./runs/dapo_think_<method>_10m_bs32_mb8_s42 \
       checkpoints/dapo-math-17k/qwen3-4b-thinking/<method>_bs32_s42 \
       --type model --exclude "**/train_state.pt" --exclude "latest/**" \
       --commit-message "Add dapo-math-17k/qwen3-4b-thinking/<method>_bs32_s42"

     hf upload thepushkarp/MLC-PPO-DAPO-GURU-checkpoints \
       ./evals/dapo_17k \
       evals/dapo-math-17k/mature_16k \
       --type model --commit-message "Add dapo-math-17k mature_16k evals"
     ```
5. Report three clean tables to the user (updating PR #2 / `exp/dapo-mlc-ppo` accordingly):
   - **Table A (GURU Table 2 + Table 2B update):** Append `dr_grpo (G=4, s42)` (and `l19_v0` if run) across all 7 `16k` benchmarks (`avg@k` = `pass@1`, plus `pass@2/4` and `AIME 3-Yr pass@1/2/4/8/16`, plus `Ext. Avg (6-bench)`).
   - **Table B (DAPO Mature `16k` Primary — `avg@k` & unbiased `pass@k`):** `Base`, `final_head`, `poise_l19`, `batch_loo`, `dr_grpo (G=4)`, `mean_mcpo`, `prompt_v0` across `DAPO Val (n=4: pass@1/2/4 + len/trunc/loop)`, `Olympiad-674 (n=4: pass@1/2/4)`, `GPQA-198 (n=4: pass@1/2/4)`, `AIME '24/'25/'26 & 3-Yr (n=16: pass@1/2/4/8/16)`, and `Ext. Avg (5-bench OOD)`.
   - **Table C (DAPO `greedy4` `16k` Trajectory + Training Diagnostics):** `Base / 1M / 5M / 10M` on `DAPO Val`, `MATH-500`, `AIME '24`, `AIME '25`, plus `EV early/mid/late`, matched-denominator `reward − baseline`, `pre_clip_grad_norm`, `dr_grpo/zero_group_frac`, and `poise/used_est_frac`.
6. Explicitly answer the core cross-dataset hypothesis:
   - Does our GURU finding (`prompt_v0 ≈ mean_mcpo ≈ batch_loo`, zero entropy collapse across `pass@k`, and outperforming `final_head` & `poise_l19`) replicate on pure hard math (`DAPO-Math-17K`), and how do all 1-rollout methods compare against fair `dr_grpo (G=4)` on **both** `GURU` and `DAPO-Math-17K`?
