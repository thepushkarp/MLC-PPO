"""Lean single-GPU H100/H200/B200 RLVR trainer on Modal for MLC-PPO / Mean MCPO.

Supports all Step 3 reproduction arms and Step 4 fixes through ONE code path:
  --critic {mean_mcpo, final_head, l19_mlp, prompt_v0, poise_l19, batch_loo}
  --critic-reduction {seq_mean, token_sum, vosb_sum}
  --tis-cap 0.0 (off) or >0 (e.g. 2.0)
  --mini-batch-size 0 (full batch) or >0 (e.g. 8 at batch_size=32)

Uses warm in-process vLLM 0.17.1 (with optional sleep mode + LoRA hot-swap per step),
isolated gVisor verifier workers via Modal .map(), checkpoint auto-resume on /vol,
and full W&B logging into project `mlc-ppo-mcpo`.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

from modal_exp.common import (
    POISE_REPO_REV,
    POISE_REPO_URL,
    QWEN3_4B_MODEL,
    QWEN3_4B_REV,
    VOLUME_NAME,
    WANDB_PROJECT,
    detect_repetition_loop,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN3_DRAFT_MODEL = "Qwen/Qwen3-0.6B"
QWEN3_EAGLE3_MODEL = "AngelSlim/Qwen3-4B_eagle3"
GPU_HOURLY_USD = {"H100": 4.29, "H200": 4.54, "B200": 6.25}

app = modal.App("mlc-ppo-train-guru")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb-secret")
hf_secret = modal.Secret.from_name("huggingface-secret")

# Unified H100/H200/B200 training image: CUDA 12.8 devel (provides nvcc for Blackwell FlashInfer)
# + vLLM 0.17.1 (torch 2.10 + transformers 4.57.6) + PEFT + W&B + POISE core/estimator.
train_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential")
    .run_commands(
        f"git clone {POISE_REPO_URL} /opt/poise && git -C /opt/poise checkout {POISE_REPO_REV}",
        "pip install --no-cache-dir vllm==0.17.1",
        "pip install --no-cache-dir peft>=0.14.0 accelerate>=1.2.0 wandb>=0.19.0 scikit-learn>=1.5.0 joblib>=1.4.0 huggingface-hub>=0.29.0",
        (
            "PYTHONPATH=/opt/poise/src python -c '"
            "import json, numpy as np, torch, vllm, peft, wandb, sklearn, joblib; "
            "from pathlib import Path; "
            "from poise.core import compute_group_targets_and_cross_baselines; "
            "from poise.estimator import FeatureBuilderConfig, EstimatorFitConfig, fit_estimator; "
            "from poise.domain_estimator_bank import domain_from_data_source; "
            "fc = FeatureBuilderConfig.from_dict(json.loads(Path(\"/opt/poise/src/poise/config/feature_builder_config_qwen3_4b.json\").read_text())); "
            "ec = EstimatorFitConfig.from_dict(json.loads(Path(\"/opt/poise/src/poise/config/estimator_fit_config_qwen3_4b.json\").read_text())); "
            "rng = np.random.default_rng(0); "
            "rows = [{\"prompt_hidden\": rng.standard_normal(64, dtype=np.float32), \"response_hidden\": rng.standard_normal(64, dtype=np.float32), \"response_features\": {\"output_mean_token_entropy\": 0.5, \"reasoning_mean_token_entropy\": 0.5, \"answer_mean_token_entropy\": 0.2}, \"target\": float(i % 2)} for i in range(20)]; "
            "est, _ = fit_estimator(rows=rows, feature_config=fc, fit_config=ec); "
            "p = est.predict_value(prompt_hidden=rows[0][\"prompt_hidden\"], response_hidden=rows[0][\"response_hidden\"], response_features=rows[0][\"response_features\"]); "
            "assert 0.0 <= p <= 1.0; "
            "print(\"Train image + POISE fit/predict OK: torch=\", torch.__version__, \"vllm=\", vllm.__version__, \"pred=\", round(p, 3))'"
        ),
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .add_local_file(str(REPO_ROOT / "mlcppo.py"), remote_path="/opt/repo/mlcppo.py", copy=True)
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "PYTHONPATH": "/opt/repo:/opt/poise/src",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
)

# Network-isolated gVisor verifier image (identical to Step 1: no volumes, no secrets, block_network=True).
verifier_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("util-linux")
    .pip_install(
        "numpy==2.3.5",
        "sympy>=1.13",
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "pydantic>=2.0",
        "requests>=2.31",
        "pytest>=8.0",
    )
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/guru", copy=True)
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .run_commands(
        "CONDA_BIN_PATH=/usr/local/bin CODER1_EXEC=unsafe_local PYTHONPATH=/opt/guru/vendor python -c '"
        "import json, subprocess; "
        "req = json.dumps({\"data_source\": \"math__math\", \"solution\": \"\\\\boxed{42}\", \"ground_truth\": \"42\", \"extra_info\": {}}); "
        "p = subprocess.run([\"prlimit\", \"--as=12884901888\", \"--cpu=40\", \"--\", \"/usr/local/bin/python3\", \"/opt/guru/verifier_worker.py\"], input=req, text=True, capture_output=True, check=True); "
        "s = float(json.loads(p.stdout.strip().splitlines()[-1])[\"score\"]); "
        "assert s == 1.0, p.stdout; "
        "print(\"Verifier image OK: score=\", s)'"
    )
    .env({"PYTHONPATH": "/opt/repo"})
)

# Lightweight cloud orchestrator image (survives laptop sleep when launched with --detach).
orchestrator_image = (
    modal.Image.debian_slim(python_version="3.11")
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .env({"PYTHONPATH": "/opt/repo"})
)


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable locally without GPU/Modal)
# ---------------------------------------------------------------------------

def critic_loss_variant(
    baseline,
    head_values,
    returns,
    mask,
    auxiliary_weight: float,
    reduction: str = "seq_mean",
    token_weights=None,
    global_denom: float | None = None,
):
    """Compute critic BCE loss with selectable reduction: seq_mean (Tanmay 1/T), token_sum, or vosb_sum."""
    import torch
    import torch.nn.functional as F

    eps = 1e-6
    with torch.autocast(device_type="cuda", enabled=False):
        baseline = baseline.float().clamp(eps, 1.0 - eps)
        head_values = head_values.float().clamp(eps, 1.0 - eps)
        returns = returns.float()
        if bool(((returns < -1e-5) | (returns > 1.0 + 1e-5)).any().item()):
            raise ValueError(f"Critic BCE requires returns in [0, 1], got {returns.tolist()}")
        returns = returns.clamp(0.0, 1.0)
        targets = returns.unsqueeze(-1).expand_as(baseline)
        head_targets = returns[:, None, None].expand_as(head_values)

        per_token = F.binary_cross_entropy(baseline, targets, reduction="none")
        head_loss = F.binary_cross_entropy(head_values, head_targets, reduction="none").mean(dim=-1)

        w = mask.to(per_token.dtype)
        if reduction == "seq_mean":
            denom = w.sum(dim=1).clamp_min(1.0)
            main = ((per_token * w).sum(dim=1) / denom).mean()
            aux = ((head_loss * w).sum(dim=1) / denom).mean()
        elif reduction == "token_sum":
            denom = max(float(global_denom), 1.0) if global_denom is not None else w.sum().clamp_min(1.0)
            main = (per_token * w).sum() / denom
            aux = (head_loss * w).sum() / denom
        elif reduction == "vosb_sum":
            assert token_weights is not None, "vosb_sum requires per-token score-norm weights"
            tw = token_weights.float() * w
            denom = max(float(global_denom), 1e-6) if global_denom is not None else tw.sum().clamp_min(1e-6)
            main = (per_token * tw).sum() / denom
            aux = (head_loss * tw).sum() / denom
        else:
            raise ValueError(f"Unknown critic_reduction: {reduction}")
        return main + auxiliary_weight * aux


def compute_batch_loo_baselines(rewards: list[float]) -> list[float]:
    """1-rollout-per-prompt leave-one-out batch baseline."""
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    total = sum(rewards)
    return [(total - r) / (n - 1) for r in rewards]


def compute_dr_grpo_baselines(rewards: list[float], group_size: int = 4) -> tuple[list[float], float]:
    """Group-relative mean baseline with NO / std division (exact Dr. GRPO)."""
    assert len(rewards) % group_size == 0
    baselines: list[float] = []
    zero_groups = 0
    n_groups = len(rewards) // group_size
    for g in range(n_groups):
        chunk = rewards[g * group_size : (g + 1) * group_size]
        mu = sum(chunk) / group_size
        if max(chunk) - min(chunk) < 1e-8:
            zero_groups += 1
        baselines.extend([mu] * group_size)
    return baselines, zero_groups / max(1, n_groups)


def compute_segment_explained_variance(rollouts: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Explained variance R^2 of V_t across early/mid/late thirds of each rollout in the batch."""
    if len(rollouts) < 2:
        return 0.0, 0.0, 0.0
    rets = [float(ro["reward"]) for ro in rollouts]
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
    if var_r < 1e-8:
        return 0.0, 0.0, 0.0
    seg_preds: list[list[float]] = [[], [], []]
    for ro in rollouts:
        b = ro["baseline"][0].detach().float()
        t_len = int(b.shape[0])
        c1 = max(1, t_len // 3)
        c2 = max(c1, (2 * t_len) // 3)
        seg_preds[0].append(float(b[:c1].mean().item()))
        seg_preds[1].append(float(b[c1:c2].mean().item()) if c2 > c1 else float(b[c1 - 1].item()))
        seg_preds[2].append(float(b[c2:].mean().item()) if t_len > c2 else float(b[-1].item()))
    evs: list[float] = []
    for preds in seg_preds:
        res = [r - p for r, p in zip(rets, preds)]
        mean_res = sum(res) / len(res)
        var_res = sum((x - mean_res) ** 2 for x in res) / len(res)
        evs.append(1.0 - (var_res / var_r))
    return evs[0], evs[1], evs[2]


def actor_surrogate_loss(ratio, advantages, mask, clip_eps: float, tis_weights=None):
    """Tanmay's unnormalized token-sum PPO surrogate (+ optional TIS correction)."""
    import torch

    loss = -torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages)
    if tis_weights is not None:
        loss = loss * tis_weights
    return (loss * mask).sum() / mask.shape[0]


def sequence_log_probs_and_stats(logits, tokens, temperature: float = 1.0, need_entropy: bool = False, need_vosb: bool = False):
    """Chunked fp32 log-probs (+ optional entropy / VOSB score-norm omega = 1 - 2*p(y) + sum(p^2))."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk_lp(chunk_logits, chunk_tokens):
        lp = torch.log_softmax(chunk_logits.float() / temperature, dim=-1)
        return lp.gather(-1, chunk_tokens.unsqueeze(-1)).squeeze(-1)

    lps = []
    entropies = [] if need_entropy else None
    vosb_ws = [] if need_vosb else None

    for start in range(0, logits.shape[1], 256):
        x = logits[:, start : start + 256]
        y = tokens[:, start : start + 256]
        if torch.is_grad_enabled() and x.requires_grad:
            assert not (need_entropy or need_vosb), "Entropy/VOSB only computed during no_grad rollout pass"
            lps.append(checkpoint(_chunk_lp, x, y, use_reentrant=False))
        else:
            log_p = torch.log_softmax(x.float() / temperature, dim=-1)
            tok_lp = log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            lps.append(tok_lp)
            if need_entropy or need_vosb:
                p = log_p.exp()
                if need_entropy:
                    entropies.append(-(p * log_p).sum(dim=-1))
                if need_vosb:
                    p_y = tok_lp.exp()
                    l2_sq = (p * p).sum(dim=-1)
                    vosb_ws.append((1.0 - 2.0 * p_y + l2_sq).clamp_min(0.0))

    lp_all = torch.cat(lps, dim=1)
    ent_all = torch.cat(entropies, dim=1) if entropies is not None else None
    vosb_all = torch.cat(vosb_ws, dim=1) if vosb_ws is not None else None
    return lp_all, ent_all, vosb_all


def position_ids_from_mask(attention_mask):
    return (attention_mask.long().cumsum(dim=-1) - 1).masked_fill(attention_mask == 0, 0)


def disable_dropout(model) -> None:
    import torch

    names = (
        "attention_dropout", "attention_dropout_prob", "attention_probs_dropout_prob",
        "attn_dropout", "attn_pdrop", "resid_pdrop", "embd_pdrop", "dropout_rate", "dropout",
    )
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.p = 0.0
        for name in names:
            val = getattr(module, name, None)
            if isinstance(val, float) and val != 0.0:
                setattr(module, name, 0.0)


def split_reasoning_answer_entropy(ent_1d, token_ids: list[int], think_end_id: int | None) -> tuple[float, float, float]:
    """Compute official POISE rollout_scalars: output, reasoning, and answer mean token entropy."""
    n = len(token_ids)
    if n == 0:
        return 0.0, 0.0, 0.0
    vals = ent_1d[:n].float().cpu().tolist()
    out_mean = sum(vals) / n
    split_idx = None
    if think_end_id is not None:
        for i, tid in enumerate(token_ids):
            if tid == think_end_id:
                split_idx = i
                break
    if split_idx is None:
        return out_mean, out_mean, 0.0
    reas = vals[: split_idx + 1]
    ans = vals[split_idx + 1 :]
    return out_mean, (sum(reas) / len(reas) if reas else 0.0), (sum(ans) / len(ans) if ans else 0.0)


def pool_last_n(hidden_2d, n: int = 10):
    """Pool mean of last n valid tokens (exact official POISE last_n_mean pooling)."""
    import numpy as np

    if hidden_2d.shape[0] == 0:
        return np.zeros((hidden_2d.shape[-1],), dtype=np.float32)
    k = max(1, min(int(n), int(hidden_2d.shape[0])))
    return hidden_2d[-k:].float().mean(dim=0).cpu().numpy().astype(np.float32)


class OnlineOfficialPOISE:
    """Wrapper around upstream holi-lab/POISE core + estimator for single-GPU LoRA training.

    Matches official POISE (Qwen3-4B):
      - Layer 19 (hidden_states[20]), last_n_mean(n=10) on prompt & response + 3 entropy scalars
      - Domain-routed estimators: math (4096), code (3072), other (3072)
      - PCA(32/64) + StandardScaler + Ridge(alpha=100.0), target_mode=other_rollout_correctness
      - Bootstrap from scratch (RLOO sibling swap for first 16 steps or until domain has >=16 rows),
        then refit every 8 steps.
    """

    def __init__(self, bootstrap_steps: int = 16, refit_every: int = 1, min_fit_rows: int = 16, seed: int = 42):
        from poise.estimator import EstimatorFitConfig, FeatureBuilderConfig

        poise_cfg_dir = Path("/opt/poise/src/poise/config")
        self.feature_config = FeatureBuilderConfig.from_dict(
            json.loads((poise_cfg_dir / "feature_builder_config_qwen3_4b.json").read_text())
        )
        self.fit_config = EstimatorFitConfig.from_dict(
            json.loads((poise_cfg_dir / "estimator_fit_config_qwen3_4b.json").read_text())
        )
        self.bootstrap_steps = bootstrap_steps
        self.refit_every = refit_every
        self.min_fit_rows = min_fit_rows
        self.seed = seed
        self.buffer_limits = {"math": 4096, "code": 3072, "other": 3072}
        self.buffers: dict[str, list[list[dict[str, Any]]]] = {"math": [], "code": [], "other": []}
        self.row_counts: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.estimators: dict[str, Any] = {"math": None, "code": None, "other": None}
        self.observed_steps: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.retrain_counts: dict[str, int] = {"math": 0, "code": 0, "other": 0}
        self.last_fit_info: dict[str, dict[str, Any]] = {}

    def compute_baselines_and_update(
        self,
        step: int,
        rows_meta: list[dict[str, Any]],
        rewards: list[float],
        prompt_vecs: list[Any],
        response_vecs: list[Any],
        scalar_dicts: list[dict[str, float]],
    ) -> tuple[list[float], dict[str, float]]:
        import torch
        from poise.core import compute_group_targets_and_cross_baselines
        from poise.domain_estimator_bank import domain_from_data_source
        from poise.estimator import fit_estimator

        n = len(rows_meta)
        assert n % 2 == 0, f"Official POISE requires group_size=2 (even batch size), got {n}"
        domains = [domain_from_data_source(r["data_source"]) for r in rows_meta]

        # Build feature dicts matching exact official POISE fit_estimator / predict_value schema
        feat_rows = []
        uid_to_indices: dict[str, list[int]] = {}
        for i in range(n):
            uid = f"step{step}_g{i // 2}"
            uid_to_indices.setdefault(uid, []).append(i)
            feat_rows.append({
                "uid": uid,
                "domain": domains[i],
                "prompt_hidden": prompt_vecs[i],
                "response_hidden": response_vecs[i],
                "response_features": scalar_dicts[i],
            })

        # Predict with current per-domain estimator if fitted & past bootstrap; otherwise RLOO sibling swap
        preds = [0.0] * n
        used_estimator = [False] * n
        for i in range(n):
            dom = domains[i]
            est = self.estimators[dom]
            if step > self.bootstrap_steps and est is not None:
                preds[i] = float(
                    est.predict_value(
                        prompt_hidden=feat_rows[i]["prompt_hidden"],
                        response_hidden=feat_rows[i]["response_hidden"],
                        response_features=feat_rows[i]["response_features"],
                    )
                )
                used_estimator[i] = True

        # Compute sibling cross-baselines (if both siblings have estimator -> official POISE cross-baseline; else RLOO)
        reward_t = torch.tensor(rewards, dtype=torch.float32)
        pred_t = torch.tensor(preds, dtype=torch.float32)
        targets_t, cross_b_t = compute_group_targets_and_cross_baselines(
            reward_sums=reward_t,
            value_predictions=pred_t,
            uid_to_indices=uid_to_indices,
            group_size=2,
            target_mode=self.fit_config.target_mode,
        )

        baselines = [0.0] * n
        used_est_count = 0
        for uid, idxs in uid_to_indices.items():
            i0, i1 = idxs
            if used_estimator[i0] and used_estimator[i1]:
                baselines[i0] = float(cross_b_t[i0].item())
                baselines[i1] = float(cross_b_t[i1].item())
                used_est_count += 2
            else:
                # Official POISE bootstrap fallback: RLOO sibling reward
                baselines[i0] = float(rewards[i1])
                baselines[i1] = float(rewards[i0])

        # Append labeled groups to per-domain buffers (target = sibling reward for other_rollout_correctness)
        by_dom_groups: dict[str, list[list[dict[str, Any]]]] = {"math": [], "code": [], "other": []}
        for uid, idxs in uid_to_indices.items():
            dom = domains[idxs[0]]
            grp = []
            for idx in idxs:
                row_copy = dict(feat_rows[idx])
                row_copy["target"] = float(targets_t[idx].item())
                row_copy["reward"] = float(rewards[idx])
                grp.append(row_copy)
            by_dom_groups[dom].append(grp)

        for dom, groups in by_dom_groups.items():
            if not groups:
                continue
            self.observed_steps[dom] += 1
            for grp in groups:
                self.buffers[dom].append(grp)
                self.row_counts[dom] += len(grp)
            while self.buffers[dom] and self.row_counts[dom] > self.buffer_limits[dom]:
                removed = self.buffers[dom].pop(0)
                self.row_counts[dom] -= len(removed)

            # Refit when hitting bootstrap end or every refit_every domain steps
            should_fit = (
                self.row_counts[dom] >= self.min_fit_rows
                and (
                    (self.estimators[dom] is None and step >= self.bootstrap_steps)
                    or (self.estimators[dom] is not None and self.observed_steps[dom] % self.refit_every == 0)
                )
            )
            if should_fit:
                flat_rows = [r for grp in self.buffers[dom] for r in grp]
                flat_targets = [r["target"] for r in flat_rows]
                if len(set(flat_targets)) >= 2:
                    est, fit_info = fit_estimator(
                        rows=flat_rows,
                        feature_config=self.feature_config,
                        fit_config=self.fit_config,
                    )
                    self.estimators[dom] = est
                    self.retrain_counts[dom] += 1
                    self.last_fit_info[dom] = fit_info or {}

        zero_adv = sum(1 for r, b in zip(rewards, baselines) if abs(r - b) < 1e-8)
        diag = {
            "poise/used_estimator_frac": used_est_count / max(1, n),
            "poise/zero_adv_frac": zero_adv / max(1, n),
            "poise/ready_math": float(self.estimators["math"] is not None),
            "poise/ready_code": float(self.estimators["code"] is not None),
            "poise/ready_other": float(self.estimators["other"] is not None),
            "poise/buf_math": float(self.row_counts["math"]),
            "poise/buf_code": float(self.row_counts["code"]),
            "poise/buf_other": float(self.row_counts["other"]),
            "poise/retrains_total": float(sum(self.retrain_counts.values())),
        }
        for dom, info in self.last_fit_info.items():
            for k, v in info.items():
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    diag[f"poise/fit_{dom}_{k}"] = float(v)
        return baselines, diag

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffers": self.buffers,
            "row_counts": self.row_counts,
            "estimators": self.estimators,
            "observed_steps": self.observed_steps,
            "retrain_counts": self.retrain_counts,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.buffers = state["buffers"]
        self.row_counts = state["row_counts"]
        self.estimators = state["estimators"]
        self.observed_steps = state["observed_steps"]
        self.retrain_counts = state["retrain_counts"]


# ---------------------------------------------------------------------------
# Isolated gVisor Verifier (parallel .map() off-GPU)
# ---------------------------------------------------------------------------

@app.function(
    image=verifier_image,
    cpu=2,
    memory=4096,
    timeout=60 * 5,
    block_network=True,
)
def score_guru_batch_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score GURU completions inside a network-isolated gVisor sandbox (identical to Step 1)."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": "/opt/guru/vendor",
        "CODER1_EXEC": "unsafe_local",
        "CONDA_BIN_PATH": "/usr/local/bin",
    }
    cmd = [
        "prlimit",
        "--as=12884901888",
        "--cpu=40",
        "--fsize=67108864",
        "--nofile=256",
        "--core=0",
        "--",
        "/usr/local/bin/python3",
        "/opt/guru/verifier_worker.py",
    ]
    results: list[dict[str, Any]] = []
    for item in items:
        req = {
            "data_source": item["data_source"],
            "solution": item["completion"],
            "ground_truth": item["ground_truth"],
            "extra_info": item.get("extra_info") or {},
        }
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(req),
                text=True,
                capture_output=True,
                timeout=45,
                check=False,
                env=env,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-400:]
                if "ModuleNotFoundError" in err or "ImportError" in err:
                    raise RuntimeError(f"Fatal verifier import error: {err}")
                results.append({"reward": 0.0, "error": err})
                continue
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            results.append({"reward": float(json.loads(lines[-1])["score"]), "error": None})
        except RuntimeError:
            raise
        except Exception as exc:
            results.append({"reward": 0.0, "error": repr(exc)})
    return results


# ---------------------------------------------------------------------------
# Step 2 Helper: Cache Qwen3-0.6B draft model & benchmark speculative decoding
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=60 * 25,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def benchmark_eagle3_b200(batch_size: int = 32) -> dict[str, Any]:
    """Benchmark B200 (no-spec vs. AngelSlim/Qwen3-4B_eagle3) at bs=32 & bs=8 with LoRA + logprobs=1."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    vol.reload()
    os.environ["HF_HOME"] = "/vol/hf_cache"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[bench-b200] Running on GPU: {gpu_name}", flush=True)

    model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
    eagle3_dir = "/vol/models/qwen3_4b_eagle3"
    if not Path(eagle3_dir).is_dir() or not list(Path(eagle3_dir).glob("*.safetensors")):
        print(f"[bench-b200] Caching EAGLE-3 draft head {QWEN3_EAGLE3_MODEL} -> {eagle3_dir}", flush=True)
        snapshot_download(QWEN3_EAGLE3_MODEL, local_dir=eagle3_dir)
        vol.commit()

    train_path = Path("/vol/work/runs/guru_4b/train_noscience.jsonl")
    all_rows = [json.loads(x) for x in train_path.open()]
    sample_rows = random.Random(42).sample(all_rows, k=batch_size)

    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    prompt_ids = [
        tok(
            tok.apply_chat_template(
                [{"role": "user", "content": r["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            ),
            add_special_tokens=False,
        )["input_ids"]
        for r in sample_rows
    ]
    max_model_len = max(len(x) for x in prompt_ids) + 16384

    # Create real r=32 LoRA adapter + verify PyTorch Blackwell forward pass & layer-19 hook
    lora_dir = Path("/tmp/bench_lora_b200")
    if lora_dir.exists():
        shutil.rmtree(lora_dir)
    base_m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    peft_m = get_peft_model(
        base_m,
        LoraConfig(
            r=32, lora_alpha=64, lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    peft_m.save_pretrained(lora_dir)
    peft_m.to("cuda").eval()

    # Verify hidden_states[20] == model.layers[19] on B200
    with torch.no_grad():
        hook_out = {}
        h = peft_m.base_model.model.model.layers[19].register_forward_hook(
            lambda _m, _inp, out: hook_out.__setitem__("l19", (out[0] if isinstance(out, tuple) else out).detach())
        )
        dummy = torch.tensor([[tok.eos_token_id, tok.eos_token_id]], device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            d_out = peft_m(input_ids=dummy, output_hidden_states=True, use_cache=False)
        h.remove()
        l19_err = float((d_out.hidden_states[20].float() - hook_out["l19"].float()).abs().max().item())
        assert l19_err < 1e-4, f"B200 layer-19 mismatch: {l19_err}"
        del d_out, hook_out, dummy
    print(f"[bench-b200] PyTorch Blackwell layer-19 unit test OK (err={l19_err:.2e})", flush=True)

    def _run_mode(use_eagle3: bool, bs_run: int) -> dict[str, Any]:
        chunk = prompt_ids[:bs_run]
        t_init = time.monotonic()
        kwargs: dict[str, Any] = dict(
            model=model_dir,
            dtype="bfloat16",
            enable_lora=True,
            max_lora_rank=32,
            max_loras=1,
            max_model_len=max_model_len,
            max_num_seqs=max(bs_run, 32),
            gpu_memory_utilization=0.50,
            enable_prefix_caching=False,
            skip_tokenizer_init=True,
            seed=42,
        )
        if use_eagle3:
            kwargs["speculative_config"] = {
                "method": "eagle3",
                "model": eagle3_dir,
                "num_speculative_tokens": 3,
            }
        try:
            llm = LLM(**kwargs)
        except Exception as exc:
            return {"ok": False, "use_eagle3": use_eagle3, "bs": bs_run, "error": f"init failed: {exc!r}"}
        init_s = time.monotonic() - t_init

        t_gen = time.monotonic()
        total_toks = 0
        truncs = 0
        sync_med = None
        try:
            lora_req = LoRARequest("bench", 1, str(lora_dir))
            params = [
                SamplingParams(
                    temperature=1.0, top_p=1.0, top_k=-1, max_tokens=16384,
                    logprobs=1, seed=42 + i, detokenize=False,
                    ignore_eos=True, stop_token_ids=[tok.eos_token_id],
                    include_stop_str_in_output=True,
                )
                for i in range(len(chunk))
            ]
            outs = llm.generate([{"prompt_token_ids": p} for p in chunk], params, lora_request=lora_req, use_tqdm=False)
            gen_s = time.monotonic() - t_gen
            for o in outs:
                c = o.outputs[0]
                total_toks += len(c.token_ids)
                if c.finish_reason == "length":
                    truncs += 1

            # Verify vLLM vs PyTorch sync on first 2 generated sequences
            devs = []
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                for p_ids, o in list(zip(chunk, outs))[:2]:
                    c = o.outputs[0]
                    t_ids = list(c.token_ids)
                    beh_lp = torch.tensor([float(d[t].logprob) for t, d in zip(t_ids, c.logprobs)], dtype=torch.float32, device="cuda")
                    inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device="cuda")
                    attn = torch.ones_like(inp)
                    out_m = peft_m(input_ids=inp, attention_mask=attn, position_ids=position_ids_from_mask(attn), use_cache=False)
                    logits = out_m.logits[:, len(p_ids) - 1 : len(p_ids) - 1 + len(t_ids)]
                    comp = torch.tensor([t_ids], dtype=torch.long, device="cuda")
                    old_lp, _, _ = sequence_log_probs_and_stats(logits, comp, temperature=1.0)
                    devs.append((old_lp[0] - beh_lp).exp().sub(1.0).abs().float().cpu())
                    del out_m, logits
            sync_med = float(torch.cat(devs).median().item())
        except Exception as exc:
            return {"ok": False, "use_eagle3": use_eagle3, "bs": bs_run, "init_s": round(init_s, 1), "error": f"generate failed: {exc!r}"}
        finally:
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del llm
            torch.cuda.empty_cache()

        tok_s = total_toks / max(gen_s, 1e-6)
        return {
            "ok": True,
            "use_eagle3": use_eagle3,
            "bs": bs_run,
            "init_s": round(init_s, 1),
            "gen_s": round(gen_s, 1),
            "total_tokens": total_toks,
            "tok_per_s": round(tok_s, 1),
            "truncations": truncs,
            "sync_median_dev": round(sync_med, 6) if sync_med is not None else None,
            "est_gen_only_10m_usd": round((10_000_000 / max(tok_s, 1.0)) / 3600.0 * GPU_HOURLY_USD["B200"], 2),
        }

    # Test bs=32 (no-spec vs EAGLE-3) and bs=8 (no-spec vs EAGLE-3)
    results = {}
    for bs_run in (32, 8):
        print(f"[bench-b200] Running bs={bs_run} NO-SPEC...", flush=True)
        r_base = _run_mode(use_eagle3=False, bs_run=bs_run)
        print(f"[bench-b200] bs={bs_run} NO-SPEC: {r_base}", flush=True)

        print(f"[bench-b200] Running bs={bs_run} EAGLE-3...", flush=True)
        r_e3 = _run_mode(use_eagle3=True, bs_run=bs_run)
        print(f"[bench-b200] bs={bs_run} EAGLE-3: {r_e3}", flush=True)

        speedup = None
        if r_base.get("ok") and r_e3.get("ok"):
            speedup = round(r_e3["tok_per_s"] / max(r_base["tok_per_s"], 1e-6), 3)
        results[f"bs{bs_run}"] = {"no_spec": r_base, "eagle3": r_e3, "tok_speedup": speedup}

    return {"gpu": gpu_name, "results": results}


# ---------------------------------------------------------------------------
# Main Single-Code-Path H100 Trainer
# ---------------------------------------------------------------------------

@app.function(
    image=train_image,
    gpu="H100",
    cpu=8,
    memory=98304,
    timeout=60 * 60 * 14,  # 14 hours max per invocation (auto-resumes cleanly if ever interrupted)
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def train_guru_arm(
    run_name: str,
    critic: str = "mean_mcpo",
    token_budget: int = 1_000_000,
    batch_size: int = 8,
    mini_batch_size: int = 0,
    micro_batch_size: int = 1,
    ppo_epochs: int = 2,
    critic_epochs: int = 1,
    learning_rate: float = 1e-5,
    critic_learning_rate: float = 1e-4,
    clip_epsilon: float = 0.2,
    critic_aux_weight: float = 0.25,
    critic_reduction: str = "seq_mean",
    tis_cap: float = 0.0,
    max_prompt_length: int = 4096,
    max_completion_length: int = 16384,
    seed: int = 42,
    save_every_tokens: int = 500_000,
    milestone_tokens: int = 5_000_000,
    max_steps: int = 0,
    poise_bootstrap_steps: int = 16,
    poise_min_fit_rows: int = 16,
    spec_method: str = "none",
    use_sleep_mode: bool = False,
    gpu_label: str = "H100",
    ratio_tolerance: float = 0.01,
    max_sync_median_dev: float = 0.05,
    wandb_group: str = "step2-pilot",
) -> dict[str, Any]:
    """Train one MLC-PPO / baseline arm on H100 with warm in-process vLLM + auto-resume."""
    import torch
    import wandb
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.utils import clip_grad_norm_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from mlcppo import MultiLayerCritic

    assert critic in {"mean_mcpo", "final_head", "l19_mlp", "l19_v0", "prompt_v0", "poise_l19", "batch_loo", "dr_grpo"}
    assert critic_reduction in {"seq_mean", "token_sum", "vosb_sum"}
    if critic == "poise_l19":
        assert batch_size % 2 == 0, "poise_l19 requires even batch_size (group_size=2)"
    if critic == "dr_grpo":
        assert batch_size % 4 == 0, "dr_grpo requires batch_size divisible by group_size=4"
    if mini_batch_size <= 0:
        mini_batch_size = batch_size
    assert batch_size % mini_batch_size == 0, f"batch_size={batch_size} must be divisible by mini_batch_size={mini_batch_size}"

    vol.reload()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.environ["HF_HUB_OFFLINE"] = "1"

    model_dir = f"/vol/models/qwen3_4b_{QWEN3_4B_REV[:12]}"
    train_path = Path("/vol/work/runs/guru_4b/train_noscience.jsonl")
    out_dir = Path(f"/vol/runs/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = out_dir / "latest"

    # Skip booting model/vLLM if this run already finished its full token_budget!
    if (out_dir / "final" / "adapter_config.json").is_file() and (latest_dir / "train_state.pt").is_file():
        st_done = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        if int(st_done.get("token_count", 0)) >= token_budget:
            print(f"[train {run_name}] Already completed ({st_done['token_count']:,} >= {token_budget:,}); skipping!", flush=True)
            return {
                "run_name": run_name,
                "critic": critic,
                "gpu": gpu_label,
                "steps": int(st_done.get("step", 0)),
                "generated_tokens": int(st_done["token_count"]),
                "final_adapter_rel_path": f"runs/{run_name}/final",
                "skipped_already_done": True,
            }

    # Match Tanmay's exact precision settings (bf16 autocast + no TF32 for tight logprob parity)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    rows = [json.loads(line) for line in train_path.open() if line.strip()]
    assert len(rows) == 1448, f"Expected 1448 GURU train rows, got {len(rows)}"

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_end_id = think_end_ids[-1] if think_end_ids else None

    # 1. Load PyTorch policy (with exact Tanmay LoRA r=32, alpha=64)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    resuming = (latest_dir / "train_state.pt").is_file() and (latest_dir / "adapter_config.json").is_file()
    if resuming:
        print(f"[train {run_name}] Resuming from {latest_dir}", flush=True)
        model = PeftModel.from_pretrained(base_model, str(latest_dir), is_trainable=True)
    else:
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.0,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    model.to(device)
    disable_dropout(model)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]

    cfg = getattr(model.config, "text_config", model.config)
    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    assert num_layers == 36, f"Expected Qwen3-4B 36 layers, got {num_layers}"

    # Unit-test layer-19 index ONCE at startup: hidden_states[20] MUST equal output of model.layers[19]!
    with torch.no_grad():
        hook_out = {}
        inner_layers = model.base_model.model.model.layers
        h = inner_layers[19].register_forward_hook(
            lambda _m, _inp, out: hook_out.__setitem__("l19", (out[0] if isinstance(out, tuple) else out).detach())
        )
        dummy = torch.tensor([[tokenizer.eos_token_id, tokenizer.eos_token_id]], device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            d_out = model(input_ids=dummy, output_hidden_states=True, use_cache=False)
        h.remove()
        l19_err = (d_out.hidden_states[20].float() - hook_out["l19"].float()).abs().max().item()
        assert l19_err < 1e-4, f"Layer-19 indexing mismatch: max_err={l19_err}"
        print(f"[unit-test] Verified hidden_states[20] == model.layers[19] (max_err={l19_err:.2e})", flush=True)
        del d_out, hook_out, dummy

    # 2. Build selected critic / baseline module (ONLY difference across arms!)
    critic_net = None
    critic_layers: list[int] = []
    poise_bank = None

    if critic == "mean_mcpo":
        critic_layers = list(range(1, num_layers + 1))  # 1..36
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "final_head":
        critic_layers = [num_layers]  # [36]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "l19_mlp":
        critic_layers = [20]  # hidden_states[20] == model.layers[19] (exact POISE layer!)
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "l19_v0":
        critic_layers = [20]  # hidden_states[20] == model.layers[19], evaluated ONLY at last prompt token
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "prompt_v0":
        critic_layers = list(range(1, num_layers + 1))  # 1..36, evaluated ONLY at last prompt token
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
    elif critic == "poise_l19":
        critic_layers = [20]  # hidden_states[20] == model.layers[19]
        poise_bank = OnlineOfficialPOISE(
            bootstrap_steps=poise_bootstrap_steps,
            refit_every=1,
            min_fit_rows=poise_min_fit_rows,
            seed=seed,
        )
    elif critic in {"batch_loo", "dr_grpo"}:
        critic_layers = []

    policy_optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.0)
    critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=critic_learning_rate) if critic_net is not None else None

    # Reset RNG after critic init (exact Tanmay convention so all arms draw identical initial prompts!)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    step = 0
    token_count = 0
    last_saved_tokens = 0
    saved_milestone = (out_dir / "tok_5M" / "adapter_config.json").is_file()
    wandb_run_id = None

    if resuming:
        st = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        step = int(st["step"])
        token_count = int(st["token_count"])
        last_saved_tokens = token_count
        wandb_run_id = st.get("wandb_run_id")
        policy_optimizer.load_state_dict(st["policy_optimizer"])
        if critic_net is not None and st.get("critic_state") is not None:
            critic_net.load_state_dict(st["critic_state"], strict=True)
            critic_optimizer.load_state_dict(st["critic_optimizer"])
        if poise_bank is not None and st.get("poise_state") is not None:
            poise_bank.load_state_dict(st["poise_state"])
        random.setstate(st["python_rng"])
        torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[train {run_name}] Resumed at step={step}, tokens={token_count:,}", flush=True)
        del st

    # 3. Initialize warm in-process vLLM on H100 (co-resident, optional sleep_mode to free KV cache during backward)
    vllm_kwargs: dict[str, Any] = dict(
        model=model_dir,
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=32,
        max_loras=1,
        max_model_len=max_prompt_length + max_completion_length,
        max_num_seqs=max(batch_size, 32),
        gpu_memory_utilization=0.50 if use_sleep_mode else 0.45,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        seed=seed,
    )
    if use_sleep_mode:
        vllm_kwargs["enable_sleep_mode"] = True
    if spec_method == "eagle3":
        eagle3_dir = "/vol/models/qwen3_4b_eagle3"
        assert Path(eagle3_dir).is_dir(), f"Missing cached EAGLE-3 head: {eagle3_dir}"
        vllm_kwargs["speculative_config"] = {
            "method": "eagle3",
            "model": eagle3_dir,
            "num_speculative_tokens": 3,
        }
    elif spec_method != "none":
        raise ValueError(f"Unknown spec_method: {spec_method}")

    gpu_device_name = torch.cuda.get_device_name(0)
    t_vllm = time.monotonic()
    llm = LLM(**vllm_kwargs)
    vllm_init_s = time.monotonic() - t_vllm
    print(f"[train {run_name}] Warm vLLM initialized on {gpu_device_name} in {vllm_init_s:.1f}s (sleep_mode={use_sleep_mode}, spec={spec_method})", flush=True)

    # 4. Initialize W&B run (resumable across Modal invocations)
    run = wandb.init(
        project=WANDB_PROJECT,
        name=run_name,
        id=wandb_run_id,
        resume="allow" if wandb_run_id else None,
        group=wandb_group,
        tags=[critic, critic_reduction, f"bs{batch_size}", f"seed{seed}"],
        config={
            "run_name": run_name,
            "critic": critic,
            "critic_layers": critic_layers,
            "critic_reduction": critic_reduction,
            "token_budget": token_budget,
            "batch_size": batch_size,
            "mini_batch_size": mini_batch_size,
            "micro_batch_size": micro_batch_size,
            "ppo_epochs": ppo_epochs,
            "critic_epochs": critic_epochs,
            "learning_rate": learning_rate,
            "critic_learning_rate": critic_learning_rate,
            "clip_epsilon": clip_epsilon,
            "critic_aux_weight": critic_aux_weight,
            "tis_cap": tis_cap,
            "max_prompt_length": max_prompt_length,
            "max_completion_length": max_completion_length,
            "seed": seed,
            "spec_method": spec_method,
            "use_sleep_mode": use_sleep_mode,
            "model": f"{QWEN3_4B_MODEL}@{QWEN3_4B_REV[:12]}",
            "gpu": gpu_label,
            "gpu_device_name": gpu_device_name,
        },
    )
    wandb_run_id = run.id
    wandb_url = run.url

    sync_root = Path(f"/tmp/lora_sync_{run_name}")
    sync_root.mkdir(parents=True, exist_ok=True)
    t_train_start = time.monotonic()
    start_tokens = token_count
    metrics_history: list[dict[str, Any]] = []

    def _save_checkpoint(tag: str) -> None:
        dest = out_dir / tag
        tmp_dest = out_dir / f".{tag}.tmp"
        if tmp_dest.exists():
            shutil.rmtree(tmp_dest)
        tmp_dest.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(tmp_dest)
        tokenizer.save_pretrained(tmp_dest)
        torch.save(
            {
                "step": step,
                "token_count": token_count,
                "wandb_run_id": wandb_run_id,
                "policy_optimizer": policy_optimizer.state_dict(),
                "critic_state": critic_net.state_dict() if critic_net is not None else None,
                "critic_optimizer": critic_optimizer.state_dict() if critic_optimizer is not None else None,
                "poise_state": poise_bank.state_dict() if poise_bank is not None else None,
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
            },
            tmp_dest / "train_state.pt",
        )
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(tmp_dest, dest)
        vol.commit()
        print(f"[ckpt {run_name}] Saved {dest} (step={step}, tokens={token_count:,})", flush=True)

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            while token_count < token_budget and (max_steps <= 0 or step < max_steps):
                step += 1
                t_step = time.monotonic()

                # Sample prompts (POISE uses batch_size//2 x 2; dr_grpo uses batch_size//4 x 4; all others 1 rollout/prompt)
                if critic == "poise_l19":
                    prompts = random.sample(rows, k=batch_size // 2)
                    batch_rows = [r for r in prompts for _ in range(2)]
                elif critic == "dr_grpo":
                    prompts = random.sample(rows, k=batch_size // 4)
                    batch_rows = [r for r in prompts for _ in range(4)]
                else:
                    batch_rows = random.sample(rows, k=batch_size)

                prompt_ids_list = [
                    tokenizer(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": r["prompt"]}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=True,
                        ),
                        add_special_tokens=False,
                    )["input_ids"]
                    for r in batch_rows
                ]
                assert max(len(p) for p in prompt_ids_list) <= max_prompt_length, "Prompt exceeded max_prompt_length"

                # A. Sync LoRA weights to local NVMe & wake warm vLLM
                t_sync = time.monotonic()
                step_lora_dir = sync_root / f"step_{step}"
                if step_lora_dir.exists():
                    shutil.rmtree(step_lora_dir)
                model.save_pretrained(step_lora_dir)
                # Clean previous step's temp dir to keep /tmp tiny
                prev_lora_dir = sync_root / f"step_{step - 2}"
                if prev_lora_dir.exists():
                    shutil.rmtree(prev_lora_dir, ignore_errors=True)
                sync_s = time.monotonic() - t_sync

                if use_sleep_mode and step > 1:
                    torch.cuda.empty_cache()
                    llm.wake_up()

                # B. Generate rollouts in warm vLLM (unique lora_int_id=step guarantees zero stale cache!)
                t_gen = time.monotonic()
                sampling_params = [
                    SamplingParams(
                        temperature=1.0,
                        top_p=1.0,
                        top_k=-1,
                        max_tokens=max_completion_length,
                        logprobs=1,
                        seed=seed + step * 1000 + i,
                        detokenize=False,
                        ignore_eos=True,
                        stop_token_ids=[tokenizer.eos_token_id],
                        include_stop_str_in_output=True,
                    )
                    for i in range(len(batch_rows))
                ]
                vllm_outputs = llm.generate(
                    [{"prompt_token_ids": p} for p in prompt_ids_list],
                    sampling_params,
                    lora_request=LoRARequest(f"step_{step}", step, str(step_lora_dir)),
                    use_tqdm=False,
                )
                gen_s = time.monotonic() - t_gen

                # Free vLLM KV cache immediately while PyTorch runs forward/backward
                if use_sleep_mode:
                    llm.sleep(level=1)
                    torch.cuda.empty_cache()

                # Parse exact vLLM token IDs & behavior logprobs (never re-tokenize!)
                gen_records = []
                for p_ids, out in zip(prompt_ids_list, vllm_outputs):
                    o = out.outputs[0]
                    tok_ids = list(o.token_ids)
                    assert list(out.prompt_token_ids) == p_ids and len(tok_ids) == len(o.logprobs) and len(tok_ids) > 0
                    if o.finish_reason == "stop" and tok_ids[-1] != tokenizer.eos_token_id:
                        raise RuntimeError("Missing terminal EOS on stop")
                    if tokenizer.eos_token_id in tok_ids[:-1]:
                        raise RuntimeError("Tokens generated after EOS")
                    gen_records.append({
                        "tokens": tok_ids,
                        "log_probs": [float(d[t].logprob) for t, d in zip(tok_ids, o.logprobs)],
                        "finish_reason": o.finish_reason,
                        "is_loop": detect_repetition_loop(tok_ids, finish_reason=o.finish_reason),
                        "text": tokenizer.decode(tok_ids, skip_special_tokens=True),
                    })

                # C. Score batch in parallel on isolated gVisor CPU workers (off-GPU!)
                t_ver = time.monotonic()
                verify_payloads = [
                    {
                        "data_source": row["data_source"],
                        "completion": rec["text"],
                        "ground_truth": row["ground_truth"],
                        "extra_info": row.get("extra_info") or {},
                    }
                    for row, rec in zip(batch_rows, gen_records)
                ]
                # Fan out across up to 8 isolated containers (1-4 items per container)
                n_chunks = min(len(verify_payloads), 8)
                chunks = [verify_payloads[i::n_chunks] for i in range(n_chunks)]
                chunk_results = list(score_guru_batch_items.map(chunks))
                rewards_list = [0.0] * len(verify_payloads)
                verify_errors: list[str] = []
                for c_idx, res_list in enumerate(chunk_results):
                    for k, item_res in enumerate(res_list):
                        rewards_list[c_idx + k * n_chunks] = float(item_res["reward"])
                        if item_res["error"] is not None:
                            verify_errors.append(str(item_res["error"]))
                verify_err_rate = len(verify_errors) / max(1, len(verify_payloads))
                if verify_err_rate > 0.5:
                    raise RuntimeError(
                        f"Verifier error rate {verify_err_rate:.0%} at step {step}; sample error: {verify_errors[0]}"
                    )
                verify_s = time.monotonic() - t_ver

                # D. Rollout-time PyTorch forward pass (micro_batch_size=1 -> zero padding waste!)
                t_fwd = time.monotonic()
                model.eval()
                if critic_net is not None:
                    critic_net.eval()

                need_hidden = critic in {"mean_mcpo", "final_head", "l19_mlp", "l19_v0", "prompt_v0", "poise_l19"}
                need_entropy = critic == "poise_l19"
                need_vosb = critic_reduction == "vosb_sum"

                rollouts = []
                all_ratio_devs = []
                all_abs_dlps = []
                poise_p_vecs, poise_r_vecs, poise_scalars = [], [], []

                with torch.no_grad():
                    for idx in range(len(batch_rows)):
                        p_ids = prompt_ids_list[idx]
                        rec = gen_records[idx]
                        t_ids = rec["tokens"]
                        width = len(p_ids)
                        length = len(t_ids)

                        inp = torch.tensor([p_ids + t_ids], dtype=torch.long, device=device)
                        attn = torch.ones_like(inp, dtype=torch.long)
                        comp = torch.tensor([t_ids], dtype=torch.long, device=device)
                        mask = torch.ones((1, length), dtype=torch.bool, device=device)
                        beh_lp = torch.tensor([rec["log_probs"]], dtype=torch.float32, device=device)

                        out = model(
                            input_ids=inp,
                            attention_mask=attn,
                            position_ids=position_ids_from_mask(attn),
                            output_hidden_states=need_hidden,
                            use_cache=False,
                        )
                        logits = out.logits[:, width - 1 : width - 1 + length]
                        old_lp, ent, vosb_w = sequence_log_probs_and_stats(
                            logits, comp, temperature=1.0, need_entropy=need_entropy, need_vosb=need_vosb
                        )

                        # Verify vLLM-vs-PyTorch logprob sync on exact sampled token IDs
                        dlp = (old_lp - beh_lp).float()
                        all_abs_dlps.append(dlp.abs().squeeze(0).cpu())
                        all_ratio_devs.append(dlp.exp().sub(1.0).abs().squeeze(0).cpu())

                        # Extract critic features & compute frozen rollout-time baseline
                        features_cpu = []
                        baseline = torch.zeros((1, length), dtype=torch.float32, device=device)
                        head_disagreement = 0.0

                        if critic in {"mean_mcpo", "final_head", "l19_mlp"}:
                            feats = [out.hidden_states[ly][:, width - 1 : width - 1 + length].detach() for ly in critic_layers]
                            baseline, head_vals, _ = critic_net(feats)
                            head_disagreement = float(head_vals.float().std(dim=-1, unbiased=False).mean().item())
                            features_cpu = [f.cpu() for f in feats]
                        elif critic in {"prompt_v0", "l19_v0"}:
                            # Evaluate critic head(s) ONLY at last prompt token (width - 1), broadcast to [1, length]
                            feats_0 = [out.hidden_states[ly][:, width - 1 : width].detach() for ly in critic_layers]
                            b0, hv0, _ = critic_net(feats_0)
                            baseline = b0.expand(1, length).contiguous()
                            head_disagreement = float(hv0.float().std(dim=-1, unbiased=False).mean().item())
                            features_cpu = [f.cpu() for f in feats_0]
                        elif critic == "poise_l19":
                            h19 = out.hidden_states[20][0].detach()  # exact model.layers[19] output!
                            poise_p_vecs.append(pool_last_n(h19[:width], n=10))
                            poise_r_vecs.append(pool_last_n(h19[width : width + length], n=10))
                            om, rm, am = split_reasoning_answer_entropy(ent[0], t_ids, think_end_id)
                            poise_scalars.append({
                                "output_mean_token_entropy": om,
                                "reasoning_mean_token_entropy": rm,
                                "answer_mean_token_entropy": am,
                            })

                        del out, logits
                        rollouts.append({
                            "input_ids": inp,
                            "attention_mask": attn,
                            "completions": comp,
                            "mask": mask,
                            "prompt_width": width,
                            "old_log_probs": old_lp.detach(),
                            "behavior_log_probs": beh_lp.detach(),
                            "vosb_weights": vosb_w.detach().cpu() if vosb_w is not None else None,
                            "baseline": baseline.detach(),
                            "critic_features": features_cpu,
                            "reward": rewards_list[idx],
                            "disagreement": head_disagreement,
                            "finish_reason": rec["finish_reason"],
                            "is_loop": rec["is_loop"],
                            "length": length,
                        })

                fwd_s = time.monotonic() - t_fwd

                # Strict sync guard: fail loudly if vLLM rollout weights drift from PyTorch
                all_dev_t = torch.cat(all_ratio_devs)
                all_dlp_t = torch.cat(all_abs_dlps)
                q_dev = torch.quantile(all_dev_t, torch.tensor([0.5, 0.95, 0.99, 1.0])).tolist()
                sync_median_dev = float(q_dev[0])
                sync_p95_dev = float(q_dev[1])
                sync_frac_above_clip = float((all_dev_t > clip_epsilon).float().mean().item())
                sync_mean_dlp = float(all_dlp_t.mean().item())
                sync_max_dlp = float(all_dlp_t.max().item())
                if not math.isfinite(sync_median_dev) or sync_median_dev > max_sync_median_dev:
                    raise RuntimeError(
                        f"vLLM-vs-PyTorch weight sync check FAILED at step {step}: "
                        f"median_ratio_dev={sync_median_dev:.4f} > {max_sync_median_dev}, "
                        f"mean_abs_dlp={sync_mean_dlp:.4f}, max_abs_dlp={sync_max_dlp:.4f}"
                    )

                # Fill non-neural baselines (Official POISE or batch_loo) & compute advantages
                extra_diag: dict[str, float] = {}
                if critic == "poise_l19":
                    poise_baselines, extra_diag = poise_bank.compute_baselines_and_update(
                        step=step,
                        rows_meta=batch_rows,
                        rewards=rewards_list,
                        prompt_vecs=poise_p_vecs,
                        response_vecs=poise_r_vecs,
                        scalar_dicts=poise_scalars,
                    )
                    for ro, bval in zip(rollouts, poise_baselines):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                elif critic == "batch_loo":
                    loo_b = compute_batch_loo_baselines(rewards_list)
                    for ro, bval in zip(rollouts, loo_b):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)
                elif critic == "dr_grpo":
                    dr_b, dr_zero_grp = compute_dr_grpo_baselines(rewards_list, group_size=4)
                    extra_diag["dr_grpo/zero_group_frac"] = float(dr_zero_grp)
                    for ro, bval in zip(rollouts, dr_b):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bval), dtype=torch.float32, device=device)

                tis_gt2_count = 0
                tis_tok_count = 0
                vosb_sum_w = 0.0
                vosb_sum_w2 = 0.0
                vosb_tok_count = 0
                for ro in rollouts:
                    r_t = torch.tensor([[ro["reward"]]], dtype=torch.float32, device=device)
                    ro["advantages"] = (r_t - ro["baseline"]).detach()
                    tis_raw = torch.exp(ro["old_log_probs"] - ro["behavior_log_probs"]).detach()
                    m_ro = ro["mask"]
                    tis_gt2_count += int((tis_raw[m_ro] > 2.0).sum().item())
                    tis_tok_count += int(m_ro.sum().item())
                    if ro["vosb_weights"] is not None:
                        vw_m = ro["vosb_weights"].float()[m_ro.cpu()]
                        vosb_sum_w += float(vw_m.sum().item())
                        vosb_sum_w2 += float((vw_m * vw_m).sum().item())
                        vosb_tok_count += int(vw_m.numel())
                    if tis_cap > 0.0:
                        ro["tis_weights"] = tis_raw.clamp(max=tis_cap)
                    else:
                        ro["tis_weights"] = None

                sync_tis_frac_gt2 = tis_gt2_count / max(1, tis_tok_count)
                vosb_ess_ratio = (
                    ((vosb_sum_w * vosb_sum_w) / max(vosb_sum_w2, 1e-12)) / max(1, vosb_tok_count)
                    if vosb_tok_count > 0
                    else 0.0
                )
                ev_early, ev_mid, ev_late = compute_segment_explained_variance(rollouts)

                # E. Critic update (detached rollout-time features; advantages stay frozen)
                t_upd = time.monotonic()
                critic_loss_sum = 0.0
                critic_mb_count = 0
                bf16_sat_count = 0
                bf16_total_count = 0
                if critic_net is not None:
                    critic_net.train()
                    for _ in range(critic_epochs):
                        for mb_start in range(0, len(rollouts), mini_batch_size):
                            mb = rollouts[mb_start : mb_start + mini_batch_size]
                            critic_optimizer.zero_grad(set_to_none=True)
                            mb_loss_acc = 0.0
                            if critic != "prompt_v0" and critic_reduction == "vosb_sum":
                                mb_total_w = sum(
                                    float((ro["vosb_weights"].float() * ro["mask"].cpu().float()).sum().item())
                                    for ro in mb
                                )
                            elif critic != "prompt_v0" and critic_reduction == "token_sum":
                                mb_total_w = sum(float(ro["mask"].sum().item()) for ro in mb)
                            else:
                                mb_total_w = float(len(mb))
                            for ro in mb:
                                feats = [f.to(device) for f in ro["critic_features"]]
                                b_pred, hv_pred, _ = critic_net(feats)
                                bf16_sat_count += int(((hv_pred <= 1e-4) | (hv_pred >= 1.0 - 1e-4)).sum().item())
                                bf16_total_count += int(hv_pred.numel())
                                ret_t = torch.tensor([ro["reward"]], dtype=torch.float32, device=device)
                                if critic in {"prompt_v0", "l19_v0"}:
                                    c_mask = torch.ones((1, 1), dtype=torch.bool, device=device)
                                    c_red = "seq_mean"
                                    c_w = 1.0 / len(mb)
                                    tw = None
                                    g_denom = None
                                else:
                                    c_mask = ro["mask"]
                                    c_red = critic_reduction
                                    tw = ro["vosb_weights"].to(device) if ro["vosb_weights"] is not None else None
                                    if c_red == "seq_mean":
                                        c_w = 1.0 / len(mb)
                                        g_denom = None
                                    else:
                                        c_w = 1.0
                                        g_denom = mb_total_w
                                loss_v = critic_loss_variant(
                                    b_pred,
                                    hv_pred,
                                    ret_t,
                                    c_mask,
                                    critic_aux_weight,
                                    reduction=c_red,
                                    token_weights=tw,
                                    global_denom=g_denom,
                                )
                                (c_w * loss_v).backward()
                                mb_loss_acc += c_w * float(loss_v.item())
                            clip_grad_norm_(critic_net.parameters(), 1.0, error_if_nonfinite=True)
                            critic_optimizer.step()
                            critic_loss_sum += mb_loss_acc
                            critic_mb_count += 1
                critic_loss_val = critic_loss_sum / max(1, critic_mb_count)
                critic_bf16_sat_frac = bf16_sat_count / max(1, bf16_total_count)

                # Free CPU critic features right after critic step
                for ro in rollouts:
                    ro["critic_features"] = []

                # F. Actor PPO update (mini-batch loop: 1 update/step at bs=8, 4 updates/step at bs=32/mb=8)
                model.train()
                actor_loss_sum = 0.0
                total_actions = sum(ro["length"] for ro in rollouts)
                clipped_tokens_total = 0
                init_ratio_max_err = 0.0
                pre_clip_gnorms: list[float] = []

                for epoch in range(ppo_epochs):
                    actor_loss_epoch = 0.0
                    for mb_start in range(0, len(rollouts), mini_batch_size):
                        mb = rollouts[mb_start : mb_start + mini_batch_size]
                        policy_optimizer.zero_grad(set_to_none=True)
                        for ro in mb:
                            w = 1.0 / len(mb)
                            out = model(
                                input_ids=ro["input_ids"],
                                attention_mask=ro["attention_mask"],
                                position_ids=position_ids_from_mask(ro["attention_mask"]),
                                use_cache=False,
                            )
                            start = ro["prompt_width"] - 1
                            logits = out.logits[:, start : start + ro["length"]]
                            new_lp, _, _ = sequence_log_probs_and_stats(logits, ro["completions"], temperature=1.0)
                            ratio = torch.exp(new_lp - ro["old_log_probs"])
                            clipped_tokens_total += int(((ratio[ro["mask"]] - 1.0).abs() > clip_epsilon).sum().item())
                            if epoch == 0 and mb_start == 0:
                                err = float((ratio[ro["mask"]] - 1.0).abs().max().item())
                                init_ratio_max_err = max(init_ratio_max_err, err)
                                if not torch.isfinite(ratio[ro["mask"]]).all() or err > ratio_tolerance:
                                    raise RuntimeError(f"Unchanged-policy ratio error too large: {err:.6g} > {ratio_tolerance}")
                            ppo_l = actor_surrogate_loss(ratio, ro["advantages"], ro["mask"], clip_epsilon, tis_weights=ro["tis_weights"])
                            (w * ppo_l).backward()
                            actor_loss_epoch += (w / (len(rollouts) / mini_batch_size)) * float(ppo_l.item())
                        gnorm = float(clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                        pre_clip_gnorms.append(gnorm)
                        policy_optimizer.step()
                    actor_loss_sum += actor_loss_epoch
                actor_loss_val = actor_loss_sum / max(1, ppo_epochs)
                actor_pre_clip_gnorm = sum(pre_clip_gnorms) / max(1, len(pre_clip_gnorms))
                actor_grad_clip_hit_frac = sum(1 for g in pre_clip_gnorms if g > 1.0) / max(1, len(pre_clip_gnorms))

                upd_s = time.monotonic() - t_upd
                step_s = time.monotonic() - t_step

                # G. Aggregate & log metrics
                token_count += total_actions
                mean_reward = sum(rewards_list) / len(rewards_list)
                mean_baseline = sum(float(ro["baseline"].sum().item()) for ro in rollouts) / max(1, total_actions)
                mean_disagreement = sum(ro["disagreement"] * ro["length"] for ro in rollouts) / max(1, total_actions)
                trunc_rate = sum(1 for ro in rollouts if ro["finish_reason"] == "length") / len(rollouts)
                loop_rate = sum(1 for ro in rollouts if ro["is_loop"]) / len(rollouts)
                clip_frac = clipped_tokens_total / max(1, total_actions * ppo_epochs)
                elapsed_total = time.monotonic() - t_train_start
                session_tokens = token_count - start_tokens
                tok_per_s = session_tokens / max(elapsed_total, 1e-6)
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

                row_metrics = {
                    "step": step,
                    "generated_tokens": token_count,
                    "batch_tokens": total_actions,
                    "train/reward": mean_reward,
                    "train/actor_loss": actor_loss_val,
                    "train/critic_loss": critic_loss_val,
                    "train/baseline_mean": mean_baseline,
                    "train/critic_disagreement": mean_disagreement,
                    "train/clip_fraction": clip_frac,
                    "train/truncation_rate": trunc_rate,
                    "train/loop_rate": loop_rate,
                    "train/mean_length": total_actions / len(rollouts),
                    "actor/pre_clip_grad_norm": actor_pre_clip_gnorm,
                    "actor/grad_clip_hit_frac": actor_grad_clip_hit_frac,
                    "critic/bf16_sat_frac": critic_bf16_sat_frac,
                    "critic/ev_early": ev_early,
                    "critic/ev_mid": ev_mid,
                    "critic/ev_late": ev_late,
                    "vosb/ess_ratio": vosb_ess_ratio,
                    "verify/error_rate": verify_err_rate,
                    "sync/init_ratio_max_err": init_ratio_max_err,
                    "sync/vllm_median_ratio_dev": sync_median_dev,
                    "sync/vllm_p95_ratio_dev": sync_p95_dev,
                    "sync/vllm_frac_above_clip": sync_frac_above_clip,
                    "sync/tis_frac_gt2": sync_tis_frac_gt2,
                    "sync/vllm_mean_abs_dlp": sync_mean_dlp,
                    "sync/vllm_max_abs_dlp": sync_max_dlp,
                    "perf/step_s": step_s,
                    "perf/sync_s": sync_s,
                    "perf/gen_s": gen_s,
                    "perf/verify_s": verify_s,
                    "perf/fwd_s": fwd_s,
                    "perf/upd_s": upd_s,
                    "perf/tok_per_s": tok_per_s,
                    "perf/peak_gpu_gb": peak_gb,
                    **extra_diag,
                }
                wandb.log(row_metrics, step=step)
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(row_metrics) + "\n")
                metrics_history.append(row_metrics)

                print(
                    f"[step {step:04d} | {token_count/1e6:.3f}M/{token_budget/1e6:.2f}M] "
                    f"rew={mean_reward:.3f} c_loss={critic_loss_val:.4f} base={mean_baseline:.3f} "
                    f"trunc={trunc_rate:.2f} len={total_actions/len(rollouts):.0f} "
                    f"sync_med={sync_median_dev:.4f} init_err={init_ratio_max_err:.2e} "
                    f"t={step_s:.1f}s (gen={gen_s:.1f} ver={verify_s:.1f} fwd={fwd_s:.1f} upd={upd_s:.1f}) "
                    f"tok/s={tok_per_s:.0f} peak={peak_gb:.1f}GB",
                    flush=True,
                )

                # Save resumable checkpoint periodically, one-time 5M milestone, and at budget end
                if milestone_tokens > 0 and not saved_milestone and token_count >= milestone_tokens:
                    _save_checkpoint("tok_5M")
                    saved_milestone = True
                if token_count - last_saved_tokens >= save_every_tokens or token_count >= token_budget or (max_steps > 0 and step >= max_steps):
                    _save_checkpoint("latest")
                    last_saved_tokens = token_count

                # Release step tensors explicitly
                rollouts = None
                policy_optimizer.zero_grad(set_to_none=True)
                if critic_optimizer is not None:
                    critic_optimizer.zero_grad(set_to_none=True)

        # Save final named checkpoint cleanly
        _save_checkpoint("final")
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        run.finish()

    elapsed_total = time.monotonic() - t_train_start
    session_tokens = token_count - start_tokens
    avg_tok_s = session_tokens / max(elapsed_total, 1e-6)
    hourly_usd = GPU_HOURLY_USD.get(gpu_label, 4.29)
    est_cost_10m = (10_000_000 / max(avg_tok_s, 1.0)) / 3600.0 * hourly_usd
    return {
        "run_name": run_name,
        "critic": critic,
        "gpu": gpu_label,
        "gpu_device_name": gpu_device_name,
        "steps": step,
        "generated_tokens": token_count,
        "elapsed_s": round(elapsed_total, 1),
        "avg_tok_per_s": round(avg_tok_s, 1),
        "projected_10m_hours": round((10_000_000 / max(avg_tok_s, 1.0)) / 3600.0, 2),
        "projected_10m_usd": round(est_cost_10m, 2),
        "wandb_url": wandb_url,
        "final_adapter_rel_path": f"runs/{run_name}/final",
        "first_critic_loss": metrics_history[0]["train/critic_loss"] if metrics_history else None,
        "last_critic_loss": metrics_history[-1]["train/critic_loss"] if metrics_history else None,
        "mean_reward_first5": statistics.mean(m["train/reward"] for m in metrics_history[:5]) if metrics_history else None,
        "mean_reward_last5": statistics.mean(m["train/reward"] for m in metrics_history[-5:]) if metrics_history else None,
        "max_sync_median_dev": max((m["sync/vllm_median_ratio_dev"] for m in metrics_history), default=0.0),
    }


@app.function(
    image=orchestrator_image,
    cpu=2,
    memory=4096,
    timeout=60 * 60 * 8,
    volumes={"/vol": vol},
)
def run_step4_remote(
    token_budget: int = 10_000_000,
    gpu: str = "B200",
    spec_method: str = "eagle3",
    run_evals: bool = True,
    eval_gpu: str = "H200",
) -> dict[str, Any]:
    """Remote cloud orchestrator for Step 4: fans out all 5 B200 training arms AND chains H200 evals (laptop-close safe!)."""
    t0 = time.monotonic()
    fn_gpu = train_guru_arm.with_options(gpu=gpu)
    # (run_name, eval_method_name, critic, critic_reduction, seed)
    arms = [
        ("step4_mean_mcpo_10m_bs32_s43", "step4_mean_mcpo_bs32_s43", "mean_mcpo", "seq_mean", 43),
        ("step4_prompt_v0_10m_bs32_s43", "step4_prompt_v0_bs32_s43", "prompt_v0", "seq_mean", 43),
        ("step4_batch_loo_10m_bs32_s42", "step4_batch_loo_bs32_s42", "batch_loo", "seq_mean", 42),
        ("step4_mean_mcpo_tokensum_10m_bs32_s42", "step4_mean_mcpo_tokensum_bs32_s42", "mean_mcpo", "token_sum", 42),
        ("step4_mean_mcpo_vosb_10m_bs32_s42", "step4_mean_mcpo_vosb_bs32_s42", "mean_mcpo", "vosb_sum", 42),
    ]
    print(f"=== [Step 4 Cloud Orchestrator] Launching {len(arms)} arms in parallel on {gpu} (spec={spec_method}) ===", flush=True)
    handles: dict[str, Any] = {}
    for rname, _, c_arm, c_red, arm_seed in arms:
        print(f"  -> {rname} (critic={c_arm}, red={c_red}, seed={arm_seed}, bs=32/mb=8, budget={token_budget:,})", flush=True)
        handles[rname] = fn_gpu.spawn(
            run_name=rname,
            critic=c_arm,
            token_budget=token_budget,
            batch_size=32,
            mini_batch_size=8,
            critic_reduction=c_red,
            tis_cap=0.0,
            seed=arm_seed,
            save_every_tokens=1_000_000,
            milestone_tokens=5_000_000,
            spec_method=spec_method,
            gpu_label=gpu,
            wandb_group="step4-main",
        )

    train_results: dict[str, Any] = {}
    for rname, h in handles.items():
        train_results[rname] = h.get()
        print(f"\n=== FINISHED TRAIN [{rname}] ({time.monotonic() - t0:.0f}s) ===", flush=True)
        print(json.dumps(train_results[rname], indent=2), flush=True)

    vol.reload()
    train_summary_path = Path("/vol/runs/step4_train_summary.json")
    train_summary_path.parent.mkdir(parents=True, exist_ok=True)
    train_summary_path.write_text(json.dumps(train_results, indent=2))
    vol.commit()
    print(f"\nSaved Step 4 training summary to {train_summary_path}", flush=True)

    eval_results: dict[str, Any] = {}
    if run_evals:
        print(f"\n=== [Step 4 Cloud Orchestrator] Chaining parallel {eval_gpu} evals (GURU-193 + 6 POISE external) ===", flush=True)
        eval_fn = modal.Function.from_name("mlc-ppo-step1-verify", "run_eval_suite_remote")
        specs_by_seed: dict[int, list[str]] = {}
        for rname, ename, _, _, arm_seed in arms:
            specs_by_seed.setdefault(arm_seed, []).append(f"{ename}=runs/{rname}/final")
        eval_handles = {
            s: eval_fn.spawn(
                eval_specs=",".join(spec_list),
                num_guru_shards=4,
                skip_poise=False,
                guru_gpu=eval_gpu,
                temperature=0.0,
                step=token_budget,
                seed=s,
            )
            for s, spec_list in specs_by_seed.items()
        }
        for s, eh in eval_handles.items():
            sub_res = eh.get()
            eval_results.update(sub_res)
            print(f"\n=== FINISHED EVAL SUITE (seed={s}) ===", flush=True)

        vol.reload()
        eval_summary_path = Path("/vol/evals/step4_eval_summary.json")
        eval_summary_path.parent.mkdir(parents=True, exist_ok=True)
        eval_summary_path.write_text(json.dumps(eval_results, indent=2))
        vol.commit()
        print(f"\nSaved Step 4 combined eval summary to {eval_summary_path}", flush=True)

    return {"train": train_results, "eval": eval_results, "elapsed_s": round(time.monotonic() - t0, 1)}


@app.local_entrypoint()
def main(
    mode: str = "pilot",
    run_name: str = "step2_pilot_mean_mcpo_1m_s42",
    critic: str = "mean_mcpo",
    token_budget: int = 1_000_000,
    batch_size: int = 8,
    mini_batch_size: int = 0,
    critic_reduction: str = "seq_mean",
    tis_cap: float = 0.0,
    seed: int = 42,
    max_completion_length: int = 16384,
    max_steps: int = 0,
    poise_bootstrap_steps: int = 16,
    poise_min_fit_rows: int = 16,
    spec_method: str = "none",
    use_sleep_mode: bool = False,
    gpu: str = "H100",
    wandb_group: str = "step2-pilot",
) -> None:
    if mode == "bench_b200_eagle3":
        bench_res = benchmark_eagle3_b200.remote(batch_size=32)
        print("\n=== B200 + EAGLE-3 BENCHMARK ===", json.dumps(bench_res, indent=2), flush=True)
        return

    if mode == "guru_addon":
        fn_gpu = train_guru_arm.with_options(gpu=gpu)
        if critic == "all":
            addon_arms = [
                (f"step5_dr_grpo_10m_bs32_s{seed}", "dr_grpo"),
                (f"step5_l19_v0_10m_bs32_s{seed}", "l19_v0"),
            ]
        elif critic == "l19_v0":
            addon_arms = [(f"step5_l19_v0_10m_bs32_s{seed}", "l19_v0")]
        else:
            addon_arms = [(f"step5_dr_grpo_10m_bs32_s{seed}", "dr_grpo")]
        print(f"=== Launching {len(addon_arms)} GURU add-on arm(s) on {gpu} (seed={seed}, spec={spec_method}) ===", flush=True)
        handles = {
            rname: fn_gpu.spawn(
                run_name=rname,
                critic=c_arm,
                token_budget=token_budget,
                batch_size=32,
                mini_batch_size=8,
                critic_reduction="seq_mean",
                tis_cap=0.0,
                seed=seed,
                save_every_tokens=1_000_000,
                milestone_tokens=5_000_000,
                spec_method=spec_method,
                gpu_label=gpu,
                wandb_group="step5-guru-addon",
            )
            for rname, c_arm in addon_arms
        }
        out = {rname: h.get() for rname, h in handles.items()}
        print("\n=== GURU ADD-ON COMPLETE ===", json.dumps(out, indent=2), flush=True)
        return

    if mode == "step4":
        out = run_step4_remote.remote(
            token_budget=token_budget,
            gpu=gpu,
            spec_method=spec_method,
            run_evals=True,
            eval_gpu="H200",
        )
        print("\n=== ALL STEP 4 TRAINING + EVALS COMPLETE ===", json.dumps(out, indent=2), flush=True)
        return

    if mode == "step3":
        # Launch all 5 Step 3 arms at bs=32/mb=8 (+ optional bs=8 Mean MCPO anchor) in parallel on B200 + EAGLE-3
        fn_gpu = train_guru_arm.with_options(gpu=gpu)
        arms = [
            ("step3_mean_mcpo_10m_bs32_s42", "mean_mcpo", 32, 8),
            ("step3_final_head_10m_bs32_s42", "final_head", 32, 8),
            ("step3_poise_l19_10m_bs32_s42", "poise_l19", 32, 8),
            ("step3_l19_mlp_10m_bs32_s42", "l19_mlp", 32, 8),
            ("step3_prompt_v0_10m_bs32_s42", "prompt_v0", 32, 8),
        ]
        if batch_size == 8:
            # Include exact Tanmay bs=8 anchor alongside the 5 bs=32/mb=8 arms
            arms.append(("step3_mean_mcpo_10m_bs8_anchor_s42", "mean_mcpo", 8, 8))
        print(f"=== Launching {len(arms)} Step 3 arms in parallel on {gpu} (spec={spec_method}) ===", flush=True)
        handles = {}
        for rname, c_arm, bs, mb in arms:
            print(f"  -> {rname} (critic={c_arm}, bs={bs}, mb={mb}, budget={token_budget:,})", flush=True)
            handles[rname] = fn_gpu.spawn(
                run_name=rname,
                critic=c_arm,
                token_budget=token_budget,
                batch_size=bs,
                mini_batch_size=mb,
                critic_reduction="seq_mean",
                tis_cap=0.0,
                seed=seed,
                save_every_tokens=1_000_000 if bs >= 32 else 500_000,
                milestone_tokens=5_000_000,
                poise_bootstrap_steps=16,
                poise_min_fit_rows=16,
                spec_method=spec_method,
                gpu_label=gpu,
                wandb_group="step3-repro",
            )
        results = {}
        for rname, h in handles.items():
            results[rname] = h.get()
            print(f"\n=== FINISHED {rname} ===", json.dumps(results[rname], indent=2), flush=True)
        print("\n=== ALL STEP 3 ARMS COMPLETE ===", json.dumps(results, indent=2), flush=True)
        return

    if mode == "bench_eagle3_and_smoke":
        print("=== Launching B200 EAGLE-3 benchmark + 3 arm smoke tests in parallel ===", flush=True)
        bench_h = benchmark_eagle3_b200.spawn(batch_size=32)
        fn_gpu = train_guru_arm.with_options(gpu=gpu)
        poise_h = fn_gpu.spawn(
            run_name="smoke_poise_l19_s42",
            critic="poise_l19",
            token_budget=500_000,
            batch_size=8,
            max_completion_length=2048,
            max_steps=4,
            save_every_tokens=1,
            milestone_tokens=0,
            poise_bootstrap_steps=2,
            poise_min_fit_rows=4,
            seed=42,
            gpu_label=gpu,
            wandb_group="step2-smoke",
        )
        v0_h = fn_gpu.spawn(
            run_name="smoke_prompt_v0_s42",
            critic="prompt_v0",
            token_budget=500_000,
            batch_size=8,
            max_completion_length=2048,
            max_steps=2,
            save_every_tokens=500_000,
            milestone_tokens=0,
            seed=42,
            gpu_label=gpu,
            wandb_group="step2-smoke",
        )
        l19_h = fn_gpu.spawn(
            run_name="smoke_l19_mlp_s42",
            critic="l19_mlp",
            token_budget=500_000,
            batch_size=8,
            max_completion_length=2048,
            max_steps=2,
            save_every_tokens=500_000,
            milestone_tokens=0,
            seed=42,
            gpu_label=gpu,
            wandb_group="step2-smoke",
        )

        poise_part1 = poise_h.get()
        print("\n=== POISE SMOKE PART 1 (steps 1-4) ===", json.dumps(poise_part1, indent=2), flush=True)
        # Exercise full checkpoint reload + resume of fitted sklearn POISE estimators on GPU!
        print("=== Resuming POISE smoke test to step 5 (verifying sklearn estimator reload) ===", flush=True)
        poise_part2 = fn_gpu.remote(
            run_name="smoke_poise_l19_s42",
            critic="poise_l19",
            token_budget=500_000,
            batch_size=8,
            max_completion_length=2048,
            max_steps=5,
            save_every_tokens=1,
            milestone_tokens=0,
            poise_bootstrap_steps=2,
            poise_min_fit_rows=4,
            seed=42,
            gpu_label=gpu,
            wandb_group="step2-smoke",
        )
        v0_res = v0_h.get()
        l19_res = l19_h.get()
        bench_res = bench_h.get()

        print("\n=== B200 + EAGLE-3 BENCHMARK ===", json.dumps(bench_res, indent=2), flush=True)
        print("\n=== SMOKE TEST: POISE (resumed step 5) ===", json.dumps(poise_part2, indent=2), flush=True)
        print("\n=== SMOKE TEST: PROMPT_V0 ===", json.dumps(v0_res, indent=2), flush=True)
        print("\n=== SMOKE TEST: L19_MLP ===", json.dumps(l19_res, indent=2), flush=True)
        return

    fn_gpu = train_guru_arm.with_options(gpu=gpu)
    res = fn_gpu.remote(
        run_name=run_name,
        critic=critic,
        token_budget=token_budget,
        batch_size=batch_size,
        mini_batch_size=mini_batch_size,
        critic_reduction=critic_reduction,
        tis_cap=tis_cap,
        max_completion_length=max_completion_length,
        max_steps=max_steps,
        poise_bootstrap_steps=poise_bootstrap_steps,
        poise_min_fit_rows=poise_min_fit_rows,
        seed=seed,
        spec_method=spec_method,
        use_sleep_mode=use_sleep_mode,
        gpu_label=gpu,
        wandb_group=wandb_group,
    )
    print("\n=== TRAINING SUMMARY ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
