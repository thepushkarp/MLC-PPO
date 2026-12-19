# Agent Handoff & Execution Plan: `DAPO-Math-17K` MLC-PPO Study (`exp/dapo-mlc-ppo`)

This document is a **complete, self-contained handoff** so another agent on a separate machine can pick up and run our `DAPO-Math-17K` experiments cleanly with zero missing context.

---

## 1. Scientific Context & Why We Are Running This

### What happened in Tanmay’s `DAPO_Qwen3_4B_Base` run (`upstream/main`)
In `TanmayAmbadkar/MLC-PPO:main` (`results/consolidated_2026-12-15`), Tanmay ran a 10M-token RLVR sweep on **`BytedTsinghua-SIA/DAPO-Math-17k`** starting from **`Qwen/Qwen3-4B-Base`** (thinking OFF, `16,384` response cap, `batch_size=8`, `lr=1e-5`, `seed=42`, greedy `16k` evals):

| Tanmay Method (`bs=8`, 10M tok) | Effective Actor Updates | Skipped Batches | DAPO Val (200) | MATH-500 (500) | AIME ’24 (30) | AIME ’25 (30) |
|---|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Base` | 0 | — | 33.5% | 58.4% | 16.7% | 0.0% |
| `RLOO` (`G=2`) | 492 | 36.2% | **46.5%** | **74.6%** | **20.0%** | **16.7%** |
| `GRPO` (`G=4`) | 645 | 39.1% | 42.5% | 71.6% | 10.0% | 10.0% |
| `POISE` (adapt., `G=2`) | 667 | 0.3% | 42.0% | 72.2% | 13.3% | 10.0% |
| `Final-head PPO` (`G=1`) | 1,116 | 0.0% | 37.0% | 67.6% | 13.3% | 10.0% |
| **`Mean MLC-PPO` (`G=1`)** | **1,146** | **0.0%** | **21.5%** *(collapsed)* | **58.4%** | **0.0%** | **6.7%** |

**Forensic trace of Tanmay’s `Mean MLC` collapse (`dapo_qwen3_4b_base/mean/seed-42`):**
- `Base (step 0)`: `33.5%` val
- **`1M tokens (step 117)`**: **`38.0%`** val *(learning cleanly!)*
- **`5M tokens (step 558)`**: `30.5%` val *(slipping)*
- **`10M tokens (step 1146)`**: **`21.5%`** val, `0.0%` AIME ’24 *(logged baseline crashed `0.48 → 0.15`, response length blew up `999 → 1,720` tok)*

**Key Hypothesis:** Because `Qwen3-4B-Base` writes short (~1k-token) math responses, 10M tokens at `bs=8` gave `Mean MLC` **1,146 rollout steps (~2,250 tiny noisy Adam updates)** under `100%` gradient-norm clipping (`actor_surrogate` is an unnormalized token sum clipped to `1.0`), whereas `RLOO` only took **492 effective updates** (skipping 36% of batches) and thrived (`46.5%`).

**Tanmay asked Pushkar:** *"Can you try DAPO training on your end? Only for MLC PPO?"*

### Locked-In User Constraints (DO NOT Violate)
1. **No multi-seed runs** — stick to **1 seed (`seed = 42`)** per experiment unless the user explicitly asks otherwise.
2. **Symmetric PPO clip (`clip_epsilon = 0.20`)** — do NOT add DAPO `Clip-Higher (0.28)` unless explicitly requested.
3. **Never touch upstream files** — keep all new code under `modal_exp/` on branch `exp/dapo-mlc-ppo` (do NOT merge into `exp/modal-icml27` / PR #2 unless asked).
4. **Strict Cost Honesty & Approval:** Always quote **all-in Modal costs** (`B200` all-in `~$6.60–$7.50/hr` incl. CPU/RAM + preemption buffer; `10M` DAPO tokens on `Qwen3-4B-Base` ≈ `~$13–$18/arm`). **NEVER launch Stage 2 without explicit user approval.**
5. **Always use `modal run --detach`** for training/eval runs so jobs survive machine disconnect/sleep.

---

## 2. Prerequisites on the New Machine

```bash
git fetch origin
git checkout exp/dapo-mlc-ppo

# Verify Modal CLI, secrets, and existing volume `mlc-ppo-guru`
modal profile current
modal secret list      # must contain `huggingface-secret` (HF_TOKEN) and `wandb-secret` (WANDB_API_KEY)
modal volume list      # must contain `mlc-ppo-guru`
```

Everything is already implemented in **`modal_exp/train_dapo.py`**:
- **Pinned Base Model:** `Qwen/Qwen3-4B-Base` @ `906bfd4b4dc7f14ee4320094d8b41684abff8539`
- **Pinned Dataset:** `BytedTsinghua-SIA/DAPO-Math-17k` @ `65877096c24ffa7abc4e4fa5edb95cf3413a5674` (exact `viability_prepare.py` prefix/suffix stripping, NFKC dedup vs `MATH-500` / `AIME ’24` / `AIME ’25`, conflicting-gold removal, `split_seed=42` → `200` `dapo_val`, `200` `dapo_test`, remainder `train`).
- **Exact Base Prompt Format:** `problem.rstrip() + "\n\nLet's think step by step and output the final answer within \\boxed{}.\n"` (matches Tanmay’s `base_experiment/prompt.py`).
- **Exact Verifier (`trl_math`):** `math-verify==0.9.0`, `latex2sympy2-extended==1.11.0`, `antlr4-python3-runtime==4.13.2` with exact `LatexExtractionConfig` from `experiment2/reward.py` inside network-blocked gVisor CPU containers (`block_network=True`).
- **Diagnostics Logged to W&B (`mlc-ppo-mcpo`):**
  - Matched-denominator `train/reward_seq_mean` vs `train/baseline_seq_mean` AND `train/reward_tok_mean` vs `train/baseline_tok_mean`
  - `critic/ev_early`, `critic/ev_mid`, `critic/ev_late`, `critic/bf16_sat_frac`
  - `actor/pre_clip_grad_norm`, `actor/grad_clip_hit_frac`, `train/clip_fraction`, `train/truncation_rate`, `train/loop_rate`, `sync/vllm_median_abs_dev`, `sync/tis_frac_gt2`
- **Checkpoints Saved on `/vol/runs/<run_name>/`:** `tok_1M`, `tok_5M`, `final`, and periodic `latest` (auto-resumes seamlessly if preempted!).

---

## 3. Staged Execution Plan (Exact Commands & Decision Gates)

### Stage 0 — Data Prep + Base Model Parity Gate (**`~$1–$2`**, ~5–8 min)
Run this FIRST before launching any training:

```bash
modal run --detach modal_exp/train_dapo.py --mode stage0
```

**What it does:**
1. Downloads & caches `Qwen/Qwen3-4B-Base@906bfd4b4dc7` and builds `/vol/dapo_17k_data/` (`train`, `dapo_val`, `dapo_test`, `math500`, `aime24`, `aime25`, `aime26`).
2. Evaluates `Base` on **`greedy4`** (`dapo_val-200`, `math500-500`, `aime24-30`, `aime25-30`, `16k` cap) AND **`sampled_aime`** (`aime24/25/26`, `avg@16`, `T=0.6`, `16k` cap).

**Gate G1 (MUST PASS before Stage 1):**
- `errors == 0` across all 4 benchmarks.
- `dapo_val` greedy ≈ `33.5% ± 3.5 pp` and `math500` greedy ≈ `58.4% ± 2.5 pp` (matching Tanmay’s `Base` parity).
- If `math500` is off by >4 pp, STOP and inspect prompt formatting / EOS token / verifier extraction before spending training dollars.

---

### Stage 1 — Core Tanmay Question: `Mean MLC-PPO` Only (**`~$30–$36` total**, ~1.5 hrs parallel)

```bash
modal run --detach modal_exp/train_dapo.py --mode stage1
```

**What it runs (2 parallel `B200` arms, `10M` tokens, `Qwen3-4B-Base`, `seed=42`, `16k` cap):**
1. **`dapo_base_mean_mcpo_10m_bs32_mb32_s42`** (`bs=32, mb=32`, ~560 clean Adam steps — 4× lower gradient variance & 4× fewer steps than Tanmay; directly tests whether fixing `bs=8` over-stepping fixes the collapse!).
2. **`dapo_base_mean_mcpo_10m_bs32_mb8_s42`** (`bs=32, mb=8`, ~2,250 Adam steps matching Tanmay’s exact step count & mini-batch size — tests whether the collapse reproduces cleanly on B200!).

**Auto-evaluations run automatically when training finishes:**
- `tok_1M`, `tok_5M`, and `final` checkpoints of BOTH arms on **`greedy4`** (`dapo_val`, `math500`, `aime24`, `aime25`, `16k` cap) → direct 1-to-1 comparison against Tanmay’s `33.5% → 38.0% → 30.5% → 21.5%` collapse curve!
- `final` checkpoints on **`sampled_aime`** (`AIME ’24/’25/’26`, `avg@16`, `T=0.6`, `16k`).

**How to interpret Stage 1 results & report back to the user:**
- **Case 1 (`bs32/mb32` thrives ~42–48% val / ~70–75% MATH-500, while `bs32/mb8` collapses):** Proves Tanmay’s collapse was caused by `mb=8` noisy over-stepping (`~2,250` clipped updates), NOT a fundamental flaw in MLC-PPO!
- **Case 2 (BOTH `mb=32` and `mb=8` collapse after 1M/5M):** Inspect `metrics.jsonl` (`actor/pre_clip_grad_norm`, `critic/ev_*`, `train/baseline_seq_mean`, `train/mean_length`). Next diagnostic single run (`~$15`): re-run `mean_mcpo` with **`--loss-norm 16384.0`** (fixes `100%` grad clipping!) via:
  ```bash
  modal run --detach modal_exp/train_dapo.py --mode single \
    --critic mean_mcpo --batch-size 32 --mini-batch-size 32 --loss-norm 16384.0 \
    --run-name dapo_base_mean_mcpo_10m_bs32_mb32_norm16k_s42
  ```
- **Case 3 (BOTH work cleanly without collapsing):** Tanmay’s `bs=8` single-run collapse was instability specific to `bs=8` / his PBS run; report the exact `1M → 5M → 10M` table to Tanmay!

---

### Stage 2A (Optional — ONLY After User Approves Stage 1): Critic Granularity Controls on `DAPO-Math-17K` (`Qwen3-4B-Base`, **`~$45–$55`**, ~1.5 hrs)

Tests whether our GURU finding (`prompt_v0 ≈ mean_mcpo ≈ batch_loo`) holds on pure math with ~9,000 trajectories (6× more critic labels than GURU!):

```bash
# Use the winning mini_batch_size from Stage 1 (32 or 8)
modal run --detach modal_exp/train_dapo.py --mode stage2_base --mini-batch-size 32
```

Runs 3 parallel `B200` arms (`prompt_v0`, `batch_loo`, `dr_grpo (G=4)`) + auto-evals at `1M / 5M / 10M` (`greedy4` + `sampled_aime`).

---

### Stage 2B (Optional — ONLY If User Wants Thinking-Mode `Qwen/Qwen3-4B` DAPO Suite)

To run `DAPO-Math-17K` with **thinking ON** (`Qwen/Qwen3-4B` + `EAGLE-3`, `bs=32/mb=8`, `~$20` train + `~$7` `fast_math` eval per arm):

```bash
# 1. Prep + Base check (reuses cached Qwen3-4B + EAGLE-3 on /vol)
modal run --detach modal_exp/train_dapo.py --mode stage0 --thinking

# 2. Launch individual arms (e.g. mean_mcpo, prompt_v0, batch_loo, dr_grpo, final_head)
modal run --detach modal_exp/train_dapo.py --mode single \
  --thinking --critic mean_mcpo --batch-size 32 --mini-batch-size 8
```

---

## 4. Verification & Hygiene Checklist for the Executing Agent

1. **Before spending:** Confirm Stage 0 `Base` parity (`Gate G1`) before launching Stage 1.
2. **During training:** Spot-check W&B (`mlc-ppo-mcpo`, group `dapo-4b-base-stage1`) or Modal logs for:
   - `verify/error_rate == 0.0`
   - `sync/vllm_median_abs_dev < 0.005` and `sync/tis_frac_gt2 < 0.01`
   - `critic/bf16_sat_frac == 0.0`
3. **After completion:**
   - Download `/vol/evals/dapo_17k/stage1_summary.json` and `/vol/runs/<run_name>/metrics.jsonl` via `modal volume get mlc-ppo-guru ...`.
   - Confirm **`0` active Modal tasks** (`modal app list`).
   - Report a side-by-side table comparing `Base`, Tanmay’s `RLOO / GRPO / POISE / Final / Mean (bs=8)`, and our `Mean MLC (bs=32/mb=32 & mb=8)` at `1M`, `5M`, and `10M` tokens (`Val`, `MATH-500`, `AIME ’24`, `AIME ’25`, mean length, truncation %, loop %, plus `sampled_aime` `avg@16`).
