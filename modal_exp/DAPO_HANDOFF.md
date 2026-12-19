# Agent Handoff & Execution Plan: `DAPO-Math-17K` (`Qwen/Qwen3-4B`, Thinking ON)

This document is a **complete, self-contained execution handoff** for running our full **`DAPO-Math-17K`** study on a separate machine (`branch: exp/dapo-mlc-ppo`).

---

## 1. Scientific Goal & Locked-In Protocol

### Why We Are Running This (and Why Thinking Is **ON** for Every Run)
- Tanmay’s earlier `DAPO_Qwen3_4B_Base` runs on `upstream/main` used **`Qwen3-4B-Base` (thinking OFF)** at `bs=8`, where `Mean MLC-PPO` collapsed (`38.0%@1M → 30.5%@5M → 21.5%@10M`) and `GRPO`/`RLOO` were starved by `bs=8` skips.
- **User Decision (Locked In):** To avoid those earlier mistakes and stay **100% apples-to-apples** with our completed GURU `Qwen3-4B` thinking study (`exp/modal-icml27` / PR #2), **ALL runs in this plan use `Qwen/Qwen3-4B` with THINKING ON (`enable_thinking=True`) + `B200 + EAGLE-3`**, and **Stage 0, Stage 1, and Stage 2 are ALL REQUIRED**.

### Locked-In Constraints (DO NOT Violate)
1. **Thinking ON everywhere (`--thinking`, default):** `Qwen/Qwen3-4B` (rev `1cfa9a720891`), `AngelSlim/Qwen3-4B_eagle3` speculative drafter, `enable_thinking=True`, `16,384` (16k) max completion cap.
2. **Exact GURU recipe parity:** `10M` generated tokens, `bs = 32 / mb = 8` (~52 rollout batches, ~416 Adam steps), LoRA `r=32, α=64`, `lr = 1e-5`, `critic_lr = 1e-4`, symmetric **`clip = 0.20`** (NO Clip-Higher), `KL = 0.0`, `ppo_epochs = 2`.
3. **No multi-seed runs:** Single seed **`seed = 42`** per arm.
4. **Never touch upstream files:** Keep all work under `modal_exp/` on branch `exp/dapo-mlc-ppo`.
5. **Always use `modal run --detach`** so cloud orchestrators survive machine sleep/disconnect.

---

## 2. Prerequisites on the New Machine

```bash
git fetch origin
git checkout exp/dapo-mlc-ppo

# Verify Modal CLI, secrets, and existing persistent volume `mlc-ppo-guru`
modal profile current
modal secret list      # must contain `huggingface-secret` (HF_TOKEN) and `wandb-secret` (WANDB_API_KEY)
modal volume list      # must contain `mlc-ppo-guru` (already caches Qwen3-4B & EAGLE-3!)
```

Everything is implemented in **`modal_exp/train_dapo.py`**:
- **Dataset:** `BytedTsinghua-SIA/DAPO-Math-17k` @ `65877096c24ffa7abc4e4fa5edb95cf3413a5674`, deduped vs `MATH-500` / `AIME ’24` / `AIME ’25`, deterministic `split_seed=42` (`200` `dapo_val`, `200` `dapo_test`, remainder `train`).
- **Verifier:** Exact `trl_math` (`math-verify==0.9.0`, `latex2sympy2-extended==1.11.0`, `antlr4-python3-runtime==4.13.2`) in network-blocked gVisor CPU containers, stripping `<think>...</think>` cleanly before extraction.
- **Diagnostics Logged to W&B (`mlc-ppo-mcpo`):**
  - Matched-denominator `train/reward_seq_mean` vs `train/baseline_seq_mean` AND `train/reward_tok_mean` vs `train/baseline_tok_mean`
  - `critic/ev_early`, `critic/ev_mid`, `critic/ev_late`, `critic/bf16_sat_frac`
  - `actor/pre_clip_grad_norm`, `actor/grad_clip_hit_frac`, `train/clip_fraction`, `train/truncation_rate`, `train/loop_rate`, `sync/vllm_median_abs_dev`, `sync/tis_frac_gt2`, `dr_grpo/zero_group_frac`
- **Fast `B200` Merged-LoRA Eval (`max_num_seqs=256`, `2 CPU / 32 GB RAM`, `~6,000 tok/s`):**
  - `greedy4`: `dapo_val (200)`, `math500 (500)`, `aime24 (30)`, `aime25 (30)` at `16k` greedy (`~$1.50/ckpt`)
  - `fast_math`: `dapo_val (200, avg@4)` + `aime24 / aime25 / aime26 (30 each, avg@16)` at `T=0.6, top_p=0.95, top_k=20, 16k` (`~$6.70/ckpt`)

---

## 3. Required 3-Stage Execution Plan (All Thinking ON, All Required)

| Stage | What Runs (`Qwen/Qwen3-4B` thinking ON, `bs=32/mb=8`, `10M` tok, `s42`) | Est. All-In Modal Cost | Wall Time |
|---|---|---:|---:|
| **Stage 0** *(Required)* | Prep `DAPO-Math-17K` + Base `Qwen3-4B` `greedy4` & `fast_math` parity gate | `~$8` | ~15 min |
| **Stage 1** *(Required)* | **`mean_mcpo`** (36L per-token) + `1M/5M/10M` `greedy4` + `10M` `fast_math` | `~$30` | ~2.0 hrs |
| **Stage 2** *(Required)* | **`prompt_v0`** + **`batch_loo`** + **`dr_grpo (G=4)`** + **`final_head`** (4 parallel `B200`s) + `5M/10M` `greedy4` + `10M` `fast_math` | `~$118` | ~2.2 hrs |
| **Total (5 trained arms + Base)** | Full 5-arm thinking-ON DAPO suite | **`~$150 – $160`** | **~4.5 hrs** |

*(Optional post-run add-on only if user asks later: `poise_l19` or `OlympiadBench-674` at `~$7/ckpt` — every final LoRA checkpoint remains cached on `/vol/runs/<run_name>/final`.)*

---

### Step 1: Run Stage 0 (Prep + Base Parity Gate G1)

```bash
modal run --detach modal_exp/train_dapo.py --mode stage0
```

**Gate G1 (Check before launching Stage 1):**
- `errors == 0` across all benchmarks.
- `fast_math` Base `AIME ’24 / ’25 / ’26` should match our already-verified Table 2 Base scores (`~59.8% / 49.4% / 52.9%` within `±3 pp`).
- If `errors > 0` or AIME scores are drastically off (>10 pp), STOP and inspect prompt chat template / `<think>` stripping before launching training!

---

### Step 2: Run Stage 1 (`Mean MLC-PPO` — Thinking ON, `bs=32/mb=8`)

```bash
modal run --detach modal_exp/train_dapo.py --mode stage1
```

**Verify Stage 1 health before/while moving to Stage 2:**
- `verify/error_rate == 0.0`
- `sync/vllm_median_abs_dev < 0.005` and `sync/tis_frac_gt2 < 0.01`
- `critic/bf16_sat_frac == 0.0`
- No length/loop collapse across `1M → 5M → 10M` checkpoints!
  *(If `mean_mcpo` unexpectedly shows instability, check W&B logs before proceeding; otherwise launch Stage 2 immediately!)*

---

### Step 3: Run Stage 2 (Required — All 4 Companion Arms in Parallel)

```bash
modal run --detach modal_exp/train_dapo.py --mode stage2
```

Runs all 4 companion arms in parallel on `4× B200 + EAGLE-3` (`seed=42`, `bs=32/mb=8`, `10M` tokens each):
1. `dapo_think_prompt_v0_10m_bs32_mb8_s42` (36L @ `t=0` prompt-only critic)
2. `dapo_think_batch_loo_10m_bs32_mb8_s42` (zero-parameter 1-rollout LOO)
3. `dapo_think_dr_grpo_10m_bs32_mb8_s42` (fair `G=4` Dr. GRPO group baseline, no `/ std`)
4. `dapo_think_final_head_10m_bs32_mb8_s42` (L36 single-layer critic)

Auto-evaluates `tok_5M` & `final` on `greedy4`, and `final` on `fast_math` (`dapo_val avg@4`, `aime24/25/26 avg@16`).

---

## 4. Final Verification & Reporting Checklist

1. Confirm **`0` active Modal tasks** (`modal app list`).
2. Download saved summaries & training logs from Modal volume:
   ```bash
   modal volume get mlc-ppo-guru evals/dapo_17k/dapo_think_stage1_summary.json ./
   modal volume get mlc-ppo-guru evals/dapo_17k/dapo_think_stage2_summary.json ./
   ```
3. Report two clean comparison tables to the user (with `0` verifier errors confirmed):
   - **Table A — `fast_math` `16k` (`T=0.6`, primary):** `Base`, `final_head`, `batch_loo`, `dr_grpo (G=4)`, `mean_mcpo`, `prompt_v0` across `DAPO Val (avg@4)` (with len/trunc/loop), `AIME ’24`, `AIME ’25`, `AIME ’26`, and `AIME 3-Yr`.
   - **Table B — `greedy4` `16k` trajectory (`Base / 1M / 5M / 10M`):** `DAPO Val`, `MATH-500`, `AIME ’24`, `AIME ’25` + training diagnostics (`EV early/mid/late`, matched-denominator `reward − baseline`, `pre_clip_grad_norm`, `dr_grpo/zero_group_frac`).
4. Note whether our GURU finding (`prompt_v0 ≈ mean_mcpo ≈ batch_loo` and how all 3 compare to fair `dr_grpo (G=4)`) replicates on pure hard math (`DAPO-Math-17K`) with thinking ON!
