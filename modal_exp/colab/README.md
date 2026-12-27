# Google Colab H100 Launcher for `residual_mcpo`

Run **Stage 0** (15-min offline critic tournament) and **Stages 1–2** (`residual_mcpo` + `mean_mcpo_patched` control runs + locked `16k` evals) directly on **Google Colab H100 (80 GB)** with **zero Modal cost**.

## Quick Start (2 Clicks)
1. Open the notebook directly in Google Colab:
   `https://colab.research.google.com/github/thepushkarp/MLC-PPO/blob/exp/residual-mcpo/modal_exp/colab/run_residual_mcpo.ipynb`
2. Select **Runtime → Change runtime type → H100 GPU + High-RAM**, enable **Background execution**, and run Cells 1–4 first (Stage 0, ~15 min), then Cell 5 for each RL run.

## Run Presets Built into the Notebook
| Preset | Stage | Model | Dataset | Critic | Purpose |
|---|---|---|---|---|---|
| `stage0` (Cell 4) | 0 | `smollm3_3b` | DAPO-Math-17K | All 7 candidates | 15-min pre-fit EV/Brier/Bias tie-breaker |
| `run1_smollm3_dapo_residual` | 1 | `smollm3_3b` | DAPO-Math-17K | `residual_mcpo` | Fix collapse #1 (`-0.85` → target `≥ +1.2`) |
| `run2_smollm3_dapo_patched` | 1 | `smollm3_3b` | DAPO-Math-17K | `mean_mcpo_patched` | Isolate Bug Fixes #1–#5 vs. new head |
| `run3_olmo3_dapo_residual` | 1 | `olmo3_7b` | DAPO-Math-17K | `residual_mcpo` | Fix collapse #2 (`+0.10` → target `≥ +2.9`) |
| `run4_olmo3_guru_residual` | 1 | `olmo3_7b` | GURU | `residual_mcpo` | Keep/grow GURU edge (`+0.98`, chase POISE `+2.75`) |
| `run5_qwen3_dapo_residual` | 2 | `qwen3_4b` | DAPO-Math-17K | `residual_mcpo` | Complete 6/6 matrix |
| `run6_qwen3_guru_residual` | 2 | `qwen3_4b` | GURU | `residual_mcpo` | Complete 6/6 matrix |
| `run7_smollm3_guru_residual` | 2 | `smollm3_3b` | GURU | `residual_mcpo` | Complete 6/6 matrix |

## Storage & Auto-Resume
- **Fast local NVMe (`/content/mlc-ppo`)**: holds base model weights and dataset files (fast, doesn't fill Google Drive).
- **Google Drive (`/content/drive/MyDrive/mlc-ppo/runs` & `evals`)**: holds checkpoints (auto-saved every `500K` tokens) and eval summaries, so disconnects resume seamlessly.
- **Private HF Backup (Cell 6)**: pushes clean LoRA adapters (`tok_1M`, `tok_5M`, `final`, excluding `train_state.pt`) to `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints` using your Colab Secret `HF_TOKEN`.
