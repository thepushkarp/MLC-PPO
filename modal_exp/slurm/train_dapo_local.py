"""Slurm-native single-GPU B200 RLVR trainer for DAPO-Math-17K (exact Modal parity, zero Modal/W&B)."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.common import detect_repetition_loop
from modal_exp.slurm.critic_heads import (
    LogitSumLinearRidge,
    NEW_CRITIC_NAMES,
    StreamingLayerTap,
    StreamingRidgeTap,
    build_new_critic,
    compute_rich_critic_diagnostics,
    critic_tap_mode,
    forward_new_critic,
    token_weighted_bce_with_logits,
)
from modal_exp.slurm.models import (
    MODEL_SPECS,
    build_vllm_speculative_config,
    get_model_spec,
    load_model_tokenizer,
    render_thinking_prompt,
    resolve_stop_token_ids,
)
from modal_exp.slurm.paths import (
    DAPO_DATA_DIR,
    POISE_OPT_DIR,
    RUNS_DIR,
    PreemptionMonitor,
    atomic_write_json,
)
from modal_exp.slurm.verifiers import score_dapo_math_items


def format_thinking_math_messages(problem: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": problem.strip() + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
        }
    ]


def compute_batch_loo_baselines(rewards: list[float]) -> list[float]:
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    tot = sum(rewards)
    return [(tot - r) / (n - 1) for r in rewards]


def compute_dr_grpo_baselines(rewards: list[float], group_size: int) -> tuple[list[float], float]:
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


def critic_loss_bce(baseline, head_values, returns, mask, auxiliary_weight: float):
    import torch
    import torch.nn.functional as F

    eps = 1e-6
    with torch.autocast(device_type="cuda", enabled=False):
        b = baseline.float().clamp(eps, 1.0 - eps)
        hv = head_values.float().clamp(eps, 1.0 - eps)
        r = returns.float().clamp(0.0, 1.0)
        targets = r.unsqueeze(-1).expand_as(b)
        head_targets = r[:, None, None].expand_as(hv)
        per_tok = F.binary_cross_entropy(b, targets, reduction="none")
        head_tok = F.binary_cross_entropy(hv, head_targets, reduction="none").mean(dim=-1)
        w = mask.to(per_tok.dtype)
        denom = w.sum(dim=1).clamp_min(1.0)
        main = ((per_tok * w).sum(dim=1) / denom).mean()
        aux = ((head_tok * w).sum(dim=1) / denom).mean()
        return main + auxiliary_weight * aux


def actor_surrogate_loss(ratio, advantages, mask, clip_eps: float, loss_norm: float = 0.0):
    import torch

    loss = -torch.minimum(ratio * advantages, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages)
    raw = (loss * mask).sum() / mask.shape[0]
    if loss_norm > 0.0:
        return raw / loss_norm
    return raw


def compute_segment_ev(rollouts: list[dict[str, Any]]) -> tuple[float, float, float]:
    if len(rollouts) < 2:
        return 0.0, 0.0, 0.0
    rets = [float(ro["reward"]) for ro in rollouts]
    mean_r = sum(rets) / len(rets)
    var_r = sum((r - mean_r) ** 2 for r in rets) / len(rets)
    if var_r < 1e-8:
        return 0.0, 0.0, 0.0
    segs: list[list[float]] = [[], [], []]
    for ro in rollouts:
        b = ro["baseline"][0].detach().float()
        t_len = int(b.shape[0])
        c1 = max(1, t_len // 3)
        c2 = max(c1, (2 * t_len) // 3)
        segs[0].append(float(b[:c1].mean().item()))
        segs[1].append(float(b[c1:c2].mean().item()) if c2 > c1 else float(b[c1 - 1].item()))
        segs[2].append(float(b[c2:].mean().item()) if t_len > c2 else float(b[-1].item()))
    evs: list[float] = []
    for preds in segs:
        res = [r - p for r, p in zip(rets, preds)]
        m_res = sum(res) / len(res)
        v_res = sum((x - m_res) ** 2 for x in res) / len(res)
        evs.append(1.0 - v_res / var_r)
    return evs[0], evs[1], evs[2]


def split_entropy_by_think(ent_1d, token_ids: list[int], think_end_id: int | None) -> tuple[float, float, float]:
    vals = [float(x) for x in ent_1d.detach().float().cpu().tolist()]
    if not vals:
        return 0.0, 0.0, 0.0
    out_mean = sum(vals) / len(vals)
    if think_end_id is None or think_end_id not in token_ids:
        return out_mean, out_mean, 0.0
    split_idx = len(token_ids) - 1 - token_ids[::-1].index(think_end_id)
    reas = vals[: split_idx + 1]
    ans = vals[split_idx + 1 :]
    return out_mean, (sum(reas) / len(reas) if reas else 0.0), (sum(ans) / len(ans) if ans else 0.0)


def pool_last_n(hidden_2d, n: int = 10):
    import numpy as np

    if hidden_2d.shape[0] == 0:
        return np.zeros((hidden_2d.shape[-1],), dtype=np.float32)
    k = max(1, min(int(n), int(hidden_2d.shape[0])))
    return hidden_2d[-k:].float().mean(dim=0).cpu().numpy().astype(np.float32)


class OnlineOfficialPOISEMath:
    def __init__(self, bootstrap_steps: int = 16, refit_every: int = 1, min_fit_rows: int = 16, seed: int = 42):
        from poise.estimator import EstimatorFitConfig, FeatureBuilderConfig

        poise_cfg_dir = POISE_OPT_DIR / "src/poise/config"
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
        self.buffer_limit = 4096
        self.buffer: list[list[dict[str, Any]]] = []
        self.row_count = 0
        self.estimator: Any = None
        self.observed_steps = 0
        self.retrain_count = 0

    def compute_baselines_and_update(
        self,
        step: int,
        rewards: list[float],
        prompt_vecs: list[Any],
        response_vecs: list[Any],
        scalar_dicts: list[dict[str, float]],
    ) -> tuple[list[float], dict[str, float]]:
        import torch
        from poise.core import compute_group_targets_and_cross_baselines
        from poise.estimator import fit_estimator

        n = len(rewards)
        assert n % 2 == 0
        feat_rows = []
        uid_to_indices: dict[str, list[int]] = {}
        for i in range(n):
            uid = f"step{step}_g{i // 2}"
            uid_to_indices.setdefault(uid, []).append(i)
            feat_rows.append({
                "uid": uid,
                "domain": "math",
                "prompt_hidden": prompt_vecs[i],
                "response_hidden": response_vecs[i],
                "response_features": scalar_dicts[i],
            })

        preds = [0.0] * n
        used_est = [False] * n
        if step > self.bootstrap_steps and self.estimator is not None:
            for i in range(n):
                preds[i] = float(
                    self.estimator.predict_value(
                        prompt_hidden=feat_rows[i]["prompt_hidden"],
                        response_hidden=feat_rows[i]["response_hidden"],
                        response_features=feat_rows[i]["response_features"],
                    )
                )
                used_est[i] = True

        targets_t, cross_b_t = compute_group_targets_and_cross_baselines(
            reward_sums=torch.tensor(rewards, dtype=torch.float32),
            value_predictions=torch.tensor(preds, dtype=torch.float32),
            uid_to_indices=uid_to_indices,
            group_size=2,
            target_mode=self.fit_config.target_mode,
        )

        baselines = [0.0] * n
        used_cnt = 0
        for uid, idxs in uid_to_indices.items():
            i0, i1 = idxs
            if used_est[i0] and used_est[i1]:
                baselines[i0] = float(cross_b_t[i0].item())
                baselines[i1] = float(cross_b_t[i1].item())
                used_cnt += 2
            else:
                baselines[i0] = float(rewards[i1])
                baselines[i1] = float(rewards[i0])

        self.observed_steps += 1
        for uid, idxs in uid_to_indices.items():
            grp = []
            for idx in idxs:
                rc = dict(feat_rows[idx])
                rc["target"] = float(targets_t[idx].item())
                rc["reward"] = float(rewards[idx])
                grp.append(rc)
            self.buffer.append(grp)
            self.row_count += len(grp)
        while self.buffer and self.row_count > self.buffer_limit:
            self.row_count -= len(self.buffer.pop(0))

        should_fit = self.row_count >= self.min_fit_rows and (
            (self.estimator is None and step >= self.bootstrap_steps)
            or (self.estimator is not None and self.observed_steps % self.refit_every == 0)
        )
        if should_fit:
            flat_rows = [r for grp in self.buffer for r in grp]
            if len({r["target"] for r in flat_rows}) >= 2:
                est, _ = fit_estimator(rows=flat_rows, feature_config=self.feature_config, fit_config=self.fit_config)
                self.estimator = est
                self.retrain_count += 1

        zero_adv = sum(1 for r, b in zip(rewards, baselines) if abs(r - b) < 1e-8)
        return baselines, {
            "poise/used_estimator_frac": used_cnt / max(1, n),
            "poise/zero_adv_frac": zero_adv / max(1, n),
            "poise/ready_math": float(self.estimator is not None),
            "poise/buf_math": float(self.row_count),
            "poise/retrains_total": float(self.retrain_count),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "buffer": self.buffer,
            "row_count": self.row_count,
            "estimator": self.estimator,
            "observed_steps": self.observed_steps,
            "retrain_count": self.retrain_count,
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.buffer = st["buffer"]
        self.row_count = int(st["row_count"])
        self.estimator = st["estimator"]
        self.observed_steps = int(st["observed_steps"])
        self.retrain_count = int(st["retrain_count"])


def sequence_log_probs(logits, tokens, temperature: float = 1.0, need_entropy: bool = False):
    import torch
    from torch.utils.checkpoint import checkpoint

    def _chunk_lp(chunk_logits, chunk_tokens):
        lp = torch.log_softmax(chunk_logits.float() / temperature, dim=-1)
        return lp.gather(-1, chunk_tokens.unsqueeze(-1)).squeeze(-1)

    lps = []
    ents = [] if need_entropy else None
    for start in range(0, logits.shape[1], 256):
        x = logits[:, start : start + 256]
        y = tokens[:, start : start + 256]
        if torch.is_grad_enabled() and x.requires_grad:
            assert not need_entropy
            lps.append(checkpoint(_chunk_lp, x, y, use_reentrant=False))
        else:
            log_p = torch.log_softmax(x.float() / temperature, dim=-1)
            lps.append(log_p.gather(-1, y.unsqueeze(-1)).squeeze(-1))
            if need_entropy:
                p = log_p.exp()
                ents.append(-(p * log_p).sum(dim=-1))
    lp_all = torch.cat(lps, dim=1)
    if need_entropy:
        return lp_all, torch.cat(ents, dim=1)
    return lp_all


def position_ids_from_mask(attention_mask):
    return (attention_mask.long().cumsum(dim=-1) - 1).masked_fill(attention_mask == 0, 0)


def disable_dropout(model) -> None:
    for m in model.modules():
        if m.__class__.__name__.startswith("Dropout"):
            m.p = 0.0


def train_dapo(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.utils import clip_grad_norm_
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from mlcppo import MultiLayerCritic

    critic = "poise_l19" if args.critic == "poise" else args.critic
    spec = get_model_spec(args.model)
    batch_size = args.batch_size
    mini_batch_size = args.mini_batch_size if args.mini_batch_size > 0 else batch_size
    valid_critics = {"mean_mcpo", "prompt_v0", "final_head", "l19_mlp", "l19_v0", "poise_l19", "batch_loo", "dr_grpo", "logit_sum_ridge"} | set(NEW_CRITIC_NAMES)
    assert critic in valid_critics
    is_new_critic = critic in NEW_CRITIC_NAMES
    is_ridge_critic = critic == "logit_sum_ridge"
    assert batch_size % mini_batch_size == 0
    if critic == "dr_grpo":
        assert batch_size % args.group_size == 0
    if critic == "poise_l19":
        assert batch_size % 2 == 0

    preempt = PreemptionMonitor()
    model_dir = str(spec.local_dir)
    train_path = DAPO_DATA_DIR / "train.jsonl"
    assert (Path(model_dir) / "config.json").is_file(), f"Missing model snapshot {model_dir}; run prep_all.py --models {spec.key}"
    assert train_path.is_file(), f"Missing {train_path}"

    out_dir = RUNS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    latest_dir = out_dir / "latest"

    if (out_dir / "final" / "adapter_config.json").is_file() and (latest_dir / "train_state.pt").is_file():
        st_done = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        if int(st_done.get("token_count", 0)) >= args.token_budget:
            print(f"[dapo-train {args.run_name}] Already completed ({st_done['token_count']:,} >= {args.token_budget:,}); skipping!", flush=True)
            return 0

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda", 0)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    rows = [json.loads(line) for line in train_path.open("r", encoding="utf-8") if line.strip()]
    tokenizer = load_model_tokenizer(spec)
    tokenizer.padding_side = "left"
    stop_token_ids = resolve_stop_token_ids(spec, tokenizer)
    think_end_ids = tokenizer.encode("</think>", add_special_tokens=False)
    think_end_id = think_end_ids[-1] if think_end_ids else None

    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    resuming = (latest_dir / "train_state.pt").is_file() and (latest_dir / "adapter_config.json").is_file()
    if resuming:
        print(f"[dapo-train {args.run_name}] Resuming from {latest_dir}", flush=True)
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
    assert num_layers == spec.num_layers, f"Expected {spec.num_layers} layers for {spec.key}, got {num_layers}"

    poise_layer_0idx = spec.poise_layer_0idx
    poise_hs_idx = spec.poise_hidden_state_idx
    with torch.no_grad():
        hook_out = {}
        h = model.base_model.model.model.layers[poise_layer_0idx].register_forward_hook(
            lambda _m, _inp, out: hook_out.__setitem__("mid", (out[0] if isinstance(out, tuple) else out).detach())
        )
        dummy = torch.tensor([[stop_token_ids[0], stop_token_ids[0]]], device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
            d_out = model(input_ids=dummy, output_hidden_states=True, use_cache=False)
        h.remove()
        mid_err = (d_out.hidden_states[poise_hs_idx].float() - hook_out["mid"].float()).abs().max().item()
        assert mid_err < 1e-4, f"Middle-layer indexing mismatch for {spec.key}: {mid_err}"
        print(
            f"[unit-test {spec.key}] Verified hidden_states[{poise_hs_idx}] == model.layers[{poise_layer_0idx}] "
            f"(max_err={mid_err:.2e}, stop_ids={stop_token_ids})",
            flush=True,
        )
        del d_out, hook_out, dummy

    critic_net = None
    critic_layers: list[int] = []
    poise_bank = None
    ridge_probe = None
    policy_optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    critic_optimizer = None
    if is_ridge_critic:
        ridge_probe = LogitSumLinearRidge(
            num_layers=num_layers,
            hidden_size=hidden_size,
            lambdas=(1e-3, 1e-2, 1e-1),
            replay_steps=8,
            lbfgs_iters=30,
            device=device,
        )
    elif is_new_critic:
        critic_net, critic_optimizer = build_new_critic(
            critic,
            hidden_size=hidden_size,
            num_layers=num_layers,
            head_size=256,
            mlp_lr=args.critic_mlp_lr,
            depth_lr=args.critic_depth_lr,
            weight_decay=0.01,
            device=device,
        )
    elif critic in {"mean_mcpo", "prompt_v0"}:
        critic_layers = list(range(1, num_layers + 1))
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic == "final_head":
        critic_layers = [num_layers]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic in {"l19_mlp", "l19_v0"}:
        critic_layers = [poise_hs_idx]
        critic_net = MultiLayerCritic(hidden_size, critic_layers, head_size=256, aggregation="mean").to(device=device, dtype=torch.float32)
        critic_optimizer = torch.optim.AdamW(critic_net.parameters(), lr=args.critic_learning_rate)
    elif critic == "poise_l19":
        critic_layers = [poise_hs_idx]
        poise_bank = OnlineOfficialPOISEMath(bootstrap_steps=16, refit_every=1, min_fit_rows=16, seed=args.seed)

    step = 0
    token_count = 0
    next_save_tokens = args.save_every_tokens
    saved_1m = (out_dir / "tok_1M" / "adapter_config.json").is_file()
    saved_5m = (out_dir / "tok_5M" / "adapter_config.json").is_file()
    order = list(range(len(rows)))
    data_rng = random.Random(args.seed)
    data_rng.shuffle(order)
    cursor = 0

    if resuming:
        st = torch.load(latest_dir / "train_state.pt", map_location="cpu", weights_only=False)
        step = int(st["step"])
        token_count = int(st["token_count"])
        next_save_tokens = int(st.get("next_save_tokens", token_count + args.save_every_tokens))
        saved_1m = bool(st.get("saved_1m", saved_1m))
        saved_5m = bool(st.get("saved_5m", saved_5m))
        cursor = int(st["cursor"])
        order = list(st["order"])
        data_rng.setstate(st["data_rng_state"])
        policy_optimizer.load_state_dict(st["policy_opt"])
        if critic_net is not None and st.get("critic_state") is not None:
            critic_net.load_state_dict(st["critic_state"])
            critic_optimizer.load_state_dict(st["critic_opt"])
            if is_new_critic:
                critic_net.bias_calibrated = bool(st.get("critic_bias_calibrated", True))
        if poise_bank is not None and st.get("poise_state") is not None:
            poise_bank.load_state_dict(st["poise_state"])
        if ridge_probe is not None and st.get("ridge_state") is not None:
            ridge_probe.load_state_dict(st["ridge_state"])
        if st.get("torch_rng") is not None:
            torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        print(f"[dapo-train {args.run_name}] Resumed at step={step}, tokens={token_count:,}", flush=True)
        del st

    vllm_kwargs: dict[str, Any] = {
        "model": model_dir,
        "dtype": "bfloat16",
        "max_model_len": args.max_prompt_length + args.max_completion_length,
        "gpu_memory_utilization": float(args.vllm_gpu_mem_util),
        "enable_lora": True,
        "max_lora_rank": 32,
        "max_loras": 1,
        "max_num_seqs": int(args.vllm_max_num_seqs) if args.vllm_max_num_seqs > 0 else batch_size,
        "enable_prefix_caching": True,
        "disable_log_stats": True,
    }
    spec_cfg = build_vllm_speculative_config(spec, args.spec_method)
    if spec_cfg is not None:
        vllm_kwargs["speculative_config"] = dict(spec_cfg)

    t_vllm = time.monotonic()
    llm = LLM(**vllm_kwargs)
    print(f"[dapo-train {args.run_name}] Warm vLLM ({spec.key}, spec={spec_cfg}) initialized on {torch.cuda.get_device_name(0)} in {time.monotonic()-t_vllm:.1f}s", flush=True)

    atomic_write_json(
        out_dir / "run_config.json",
        {
            "run_name": args.run_name,
            "model_key": spec.key,
            "model_id": f"{spec.hf_repo}@{spec.revision[:12]}",
            "hf_variant_name": spec.hf_variant_name,
            "num_layers": num_layers,
            "poise_layer_0idx": poise_layer_0idx,
            "stop_token_ids": stop_token_ids,
            "spec_config": spec_cfg,
            "thinking": True,
            "critic": critic,
            "token_budget": args.token_budget,
            "batch_size": batch_size,
            "mini_batch_size": mini_batch_size,
            "group_size": args.group_size if critic == "dr_grpo" else (2 if critic == "poise_l19" else 1),
            "ppo_epochs": args.ppo_epochs,
            "critic_epochs": args.critic_epochs,
            "learning_rate": args.learning_rate,
            "critic_learning_rate": args.critic_learning_rate,
            "critic_mlp_lr": args.critic_mlp_lr,
            "critic_depth_lr": args.critic_depth_lr,
            "vllm_gpu_mem_util": args.vllm_gpu_mem_util,
            "vllm_max_num_seqs": args.vllm_max_num_seqs,
            "clip_epsilon": args.clip_epsilon,
            "loss_norm": args.loss_norm,
            "max_completion_length": args.max_completion_length,
            "seed": args.seed,
        },
    )

    sync_root = Path(f"/tmp/dapo_sync_lora_{args.run_name}_{os.getpid()}")
    sync_root.mkdir(parents=True, exist_ok=True)

    def _save_ckpt(tag: str) -> None:
        dst = out_dir / tag
        tmp_dst = out_dir / f".{tag}.{os.getpid()}.tmp"
        if tmp_dst.exists():
            shutil.rmtree(tmp_dst)
        tmp_dst.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(tmp_dst))
        state = {
            "step": step,
            "token_count": token_count,
            "next_save_tokens": next_save_tokens,
            "saved_1m": saved_1m,
            "saved_5m": saved_5m,
            "cursor": cursor,
            "order": order,
            "data_rng_state": data_rng.getstate(),
            "policy_opt": policy_optimizer.state_dict(),
            "critic_state": critic_net.state_dict() if critic_net is not None else None,
            "critic_opt": critic_optimizer.state_dict() if critic_optimizer is not None else None,
            "critic_bias_calibrated": bool(getattr(critic_net, "bias_calibrated", False)) if is_new_critic else False,
            "poise_state": poise_bank.state_dict() if poise_bank is not None else None,
            "ridge_state": ridge_probe.state_dict() if ridge_probe is not None else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }
        torch.save(state, tmp_dst / "train_state.pt")
        if dst.exists():
            shutil.rmtree(dst)
        os.replace(tmp_dst, dst)
        print(f"[dapo-train {args.run_name}] Saved checkpoint '{tag}' at step={step}, tokens={token_count:,}", flush=True)

    def _next_prompts(n_needed: int) -> list[dict[str, Any]]:
        nonlocal cursor
        chosen = []
        while len(chosen) < n_needed:
            if cursor >= len(order):
                data_rng.shuffle(order)
                cursor = 0
            chosen.append(rows[order[cursor]])
            cursor += 1
        return chosen

    metrics_file = out_dir / "metrics.jsonl"
    t_train_start = time.monotonic()
    preempted = False

    try:
        while token_count < args.token_budget:
            if args.max_steps > 0 and step >= args.max_steps:
                break
            step += 1
            t_step = time.monotonic()

            t_sync = time.monotonic()
            step_lora_dir = sync_root / f"step_{step}"
            if step_lora_dir.exists():
                shutil.rmtree(step_lora_dir)
            model.save_pretrained(str(step_lora_dir))
            prev_lora_dir = sync_root / f"step_{step - 2}"
            if prev_lora_dir.exists():
                shutil.rmtree(prev_lora_dir, ignore_errors=True)
            lora_req = LoRARequest(f"step_{step}", step, str(step_lora_dir))
            sync_s = time.monotonic() - t_sync

            t_gen = time.monotonic()
            if critic == "dr_grpo":
                n_prompts = batch_size // args.group_size
                batch_prompts = _next_prompts(n_prompts)
                n_per_prompt = args.group_size
            elif critic == "poise_l19":
                n_prompts = batch_size // 2
                batch_prompts = _next_prompts(n_prompts)
                n_per_prompt = 2
            else:
                batch_prompts = _next_prompts(batch_size)
                n_per_prompt = 1

            prompt_ids_list: list[list[int]] = []
            for r in batch_prompts:
                p_txt = render_thinking_prompt(tokenizer, format_thinking_math_messages(r["problem"]))
                p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
                if len(p_ids) > args.max_prompt_length:
                    p_ids = p_ids[: args.max_prompt_length]
                prompt_ids_list.append(p_ids)

            sp = SamplingParams(
                n=n_per_prompt,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=args.max_completion_length,
                seed=args.seed * 10000 + step,
                detokenize=False,
                ignore_eos=True,
                stop_token_ids=stop_token_ids,
                include_stop_str_in_output=True,
                logprobs=1,
            )
            vllm_outs = llm.generate(
                [{"prompt_token_ids": p} for p in prompt_ids_list],
                sampling_params=sp,
                lora_request=lora_req,
                use_tqdm=False,
            )
            torch.cuda.empty_cache()
            gen_s = time.monotonic() - t_gen

            t_ver = time.monotonic()
            flat_items: list[dict[str, Any]] = []
            verify_payloads: list[dict[str, Any]] = []
            for row, p_ids, req_out in zip(batch_prompts, prompt_ids_list, vllm_outs):
                for o in req_out.outputs:
                    comp_ids = list(o.token_ids)
                    if not comp_ids:
                        comp_ids = [stop_token_ids[0]]
                    if o.logprobs:
                        vllm_lps = [float(lp_dict[tid].logprob) if (lp_dict and tid in lp_dict) else 0.0 for tid, lp_dict in zip(comp_ids, o.logprobs)]
                    else:
                        vllm_lps = [0.0] * len(comp_ids)
                    comp_txt = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    idx_flat = len(flat_items)
                    flat_items.append({
                        "prompt_ids": p_ids,
                        "comp_ids": comp_ids,
                        "vllm_lps": vllm_lps,
                        "completion": comp_txt,
                        "finish_reason": o.finish_reason,
                        "is_loop": detect_repetition_loop(comp_ids, finish_reason=o.finish_reason),
                        "gold": row["gold"],
                    })
                    verify_payloads.append({"index": idx_flat, "sample_idx": 0, "completion": comp_txt, "gold": row["gold"]})

            v_outs = score_dapo_math_items(verify_payloads, strip_think=True, max_workers=args.verify_workers)
            reward_map = {res["index"]: (float(res["score"]), res["error"]) for res in v_outs}
            verify_errors = sum(1 for _, (_, err) in reward_map.items() if err is not None)
            rewards_list = [reward_map[i][0] for i in range(len(flat_items))]
            ver_s = time.monotonic() - t_ver

            t_fwd = time.monotonic()
            model.eval()
            rollouts: list[dict[str, Any]] = []
            sync_devs: list[float] = []
            tis_gt2_count = 0
            tis_total_count = 0
            need_hs = ((critic_net is not None) and (not is_new_critic)) or (poise_bank is not None)
            is_prompt_only = critic in {"prompt_v0", "l19_v0"}
            poise_p_vecs: list[Any] = []
            poise_r_vecs: list[Any] = []
            poise_scalars: list[dict[str, float]] = []

            from contextlib import nullcontext
            if is_ridge_critic:
                tap_ctx = StreamingRidgeTap(model, ridge_probe, subsample_k=32)
            elif is_new_critic:
                tap_ctx = StreamingLayerTap(model, mode=critic_tap_mode(critic))
            else:
                tap_ctx = nullcontext()
            ridge_sub_list: list[Any] = []
            ridge_base_list: list[Any] = []
            with torch.no_grad(), tap_ctx as tap:
                for idx_f, item in enumerate(flat_items):
                    p_ids = item["prompt_ids"]
                    c_ids = item["comp_ids"]
                    full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
                    attn_mask = torch.ones_like(full_ids)
                    pos_ids = position_ids_from_mask(attn_mask)
                    start = len(p_ids) - 1
                    if tap is not None:
                        tap.prepare(start, len(c_ids))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                        out = model(input_ids=full_ids, attention_mask=attn_mask, position_ids=pos_ids, output_hidden_states=need_hs, use_cache=False)
                    logits = out.logits[:, start : start + len(c_ids)]
                    comp_t = torch.tensor([c_ids], dtype=torch.long, device=device)
                    if poise_bank is not None:
                        old_lp, ent_t = sequence_log_probs(logits, comp_t, temperature=1.0, need_entropy=True)
                        h_mid = out.hidden_states[poise_hs_idx][0]
                        poise_p_vecs.append(pool_last_n(h_mid[: len(p_ids)], n=10))
                        poise_r_vecs.append(pool_last_n(h_mid[len(p_ids) : len(p_ids) + len(c_ids)], n=10))
                        out_e, reas_e, ans_e = split_entropy_by_think(ent_t[0], c_ids, think_end_id)
                        poise_scalars.append({
                            "output_mean_token_entropy": out_e,
                            "reasoning_mean_token_entropy": reas_e,
                            "answer_mean_token_entropy": ans_e,
                        })
                    else:
                        old_lp = sequence_log_probs(logits, comp_t, temperature=1.0)
                    v_lp = torch.tensor([item["vllm_lps"]], dtype=torch.float32, device=device)
                    diff = (old_lp - v_lp).abs()
                    sync_devs.append(float(diff.median().item()))
                    tis_r = torch.exp((old_lp - v_lp).clamp(-10.0, 10.0))
                    tis_gt2_count += int((tis_r > 2.0).sum().item())
                    tis_total_count += len(c_ids)

                    c_feats: Any = []
                    if is_ridge_critic and tap is not None:
                        r_base, r_sub = tap.pop_result()
                        ridge_base_list.append(r_base)
                        ridge_sub_list.append(r_sub)
                    elif tap is not None:
                        c_feats = tap.pop_features()
                    elif critic_net is not None:
                        if is_prompt_only:
                            c_feats = [out.hidden_states[li][:, start : start + 1, :].detach().to("cpu", dtype=torch.bfloat16) for li in critic_layers]
                        else:
                            c_feats = [out.hidden_states[li][:, start : start + len(c_ids), :].detach().to("cpu", dtype=torch.bfloat16) for li in critic_layers]
                    del out, logits

                    rollouts.append({
                        "input_ids": full_ids.cpu(),
                        "attention_mask": attn_mask.cpu(),
                        "completions": comp_t.cpu(),
                        "old_log_probs": old_lp.detach().cpu(),
                        "mask": torch.ones((1, len(c_ids)), dtype=torch.bool),
                        "prompt_width": len(p_ids),
                        "length": len(c_ids),
                        "reward": rewards_list[idx_f],
                        "finish_reason": item["finish_reason"],
                        "is_loop": item["is_loop"],
                        "critic_features": c_feats,
                    })

            sync_med = statistics.median(sync_devs) if sync_devs else 0.0
            if sync_med > args.max_sync_median_dev:
                raise RuntimeError(f"vLLM/PyTorch sync_median_dev={sync_med:.5f} exceeded {args.max_sync_median_dev}")

            zero_group_frac = 0.0
            poise_diag: dict[str, float] = {}
            if critic == "batch_loo":
                b_vals = compute_batch_loo_baselines(rewards_list)
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), bv, dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), ro["reward"] - bv, dtype=torch.float32)
            elif critic == "dr_grpo":
                b_vals, zero_group_frac = compute_dr_grpo_baselines(rewards_list, args.group_size)
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), bv, dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), ro["reward"] - bv, dtype=torch.float32)
            elif critic == "poise_l19":
                b_vals, poise_diag = poise_bank.compute_baselines_and_update(
                    step=step,
                    rewards=rewards_list,
                    prompt_vecs=poise_p_vecs,
                    response_vecs=poise_r_vecs,
                    scalar_dicts=poise_scalars,
                )
                for ro, bv in zip(rollouts, b_vals):
                    ro["baseline"] = torch.full((1, ro["length"]), float(bv), dtype=torch.float32)
                    ro["advantages"] = torch.full((1, ro["length"]), float(ro["reward"] - bv), dtype=torch.float32)
            elif is_ridge_critic:
                if not ridge_probe.fitted or any(rb is None for rb in ridge_base_list):
                    b_vals = compute_batch_loo_baselines(rewards_list)
                    for ro, bv in zip(rollouts, b_vals):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bv), dtype=torch.float32)
                        ro["advantages"] = torch.full((1, ro["length"]), float(ro["reward"] - bv), dtype=torch.float32)
                else:
                    for ro, r_base in zip(rollouts, ridge_base_list):
                        ro["baseline"] = r_base.float()
                        ro["advantages"] = float(ro["reward"]) - r_base.float()
                k_min = min(s.shape[1] for s in ridge_sub_list)
                sub_stack = torch.stack([s[:, :k_min, :] for s in ridge_sub_list], dim=0)
                poise_diag = ridge_probe.observe_and_fit(sub_stack, rewards_list, [ro["length"] for ro in rollouts])
                ridge_sub_list.clear()
                ridge_base_list.clear()
            elif is_new_critic:
                if step == 1 and not critic_net.bias_calibrated:
                    b_vals = compute_batch_loo_baselines(rewards_list)
                    for ro, bv in zip(rollouts, b_vals):
                        ro["baseline"] = torch.full((1, ro["length"]), float(bv), dtype=torch.float32)
                        ro["advantages"] = torch.full((1, ro["length"]), float(ro["reward"] - bv), dtype=torch.float32)
                else:
                    critic_net.eval()
                    with torch.no_grad():
                        for ro in rollouts:
                            c_out = forward_new_critic(critic, critic_net, ro["critic_features"], device)
                            b_pred = c_out.baseline.float().cpu()
                            ro["baseline"] = b_pred
                            ro["z_final"] = c_out.final_logit.float().cpu()
                            ro["z_depth"] = c_out.depth_logit.float().cpu()
                            ro["advantages"] = float(ro["reward"]) - b_pred
            else:
                critic_net.eval()
                with torch.no_grad():
                    for ro in rollouts:
                        feats_gpu = [f.to(device=device, dtype=torch.float32) for f in ro["critic_features"]]
                        b_pred, _, _ = critic_net(feats_gpu)
                        b_pred = b_pred.float().cpu()
                        if is_prompt_only:
                            b_pred = b_pred.expand(1, ro["length"]).clone()
                        ro["baseline"] = b_pred
                        ro["advantages"] = float(ro["reward"]) - b_pred
            fwd_s = time.monotonic() - t_fwd

            total_actions = sum(ro["length"] for ro in rollouts)
            reward_seq_mean = sum(ro["reward"] for ro in rollouts) / len(rollouts)
            baseline_seq_mean = sum(float(ro["baseline"].mean().item()) for ro in rollouts) / len(rollouts)
            reward_tok_mean = sum(ro["reward"] * ro["length"] for ro in rollouts) / max(1, total_actions)
            baseline_tok_mean = sum(float(ro["baseline"].sum().item()) for ro in rollouts) / max(1, total_actions)
            ev_early, ev_mid, ev_late = compute_segment_ev(rollouts)
            rich_critic_diag = compute_rich_critic_diagnostics(rollouts)
            for ro in rollouts:
                ro.pop("z_final", None)
                ro.pop("z_depth", None)

            t_upd = time.monotonic()
            critic_loss_val = 0.0
            bf16_sat_frac = 0.0
            if critic_net is not None:
                if is_new_critic and not critic_net.bias_calibrated:
                    b0_val = critic_net.init_bias_from_rate(reward_seq_mean)
                    print(f"[dapo-train {args.run_name}] Step-1 batch_loo baseline + calibrated b0={b0_val:.3f} (rew={reward_seq_mean:.3f})", flush=True)
                critic_net.train()
                c_loss_sum = 0.0
                c_steps = 0
                sat_num = 0
                sat_den = 0
                for _ce in range(args.critic_epochs):
                    for mb_start in range(0, len(rollouts), mini_batch_size):
                        mb = rollouts[mb_start : mb_start + mini_batch_size]
                        critic_optimizer.zero_grad(set_to_none=True)
                        mb_loss = 0.0
                        if is_new_critic:
                            divisor = float(len(mb) * args.max_completion_length)
                            for ro in mb:
                                c_out = forward_new_critic(critic, critic_net, ro["critic_features"], device)
                                sat_num += int(((c_out.baseline < 1e-4) | (c_out.baseline > 1.0 - 1e-4)).sum().item())
                                sat_den += int(c_out.baseline.numel())
                                lv = token_weighted_bce_with_logits(c_out.total_logit, ro["reward"], divisor=divisor)
                                lv.backward()
                                mb_loss += float(lv.item())
                        else:
                            for ro in mb:
                                feats_gpu = [f.to(device=device, dtype=torch.float32) for f in ro["critic_features"]]
                                b_p, hv_p, _ = critic_net(feats_gpu)
                                sat_num += int(((b_p < 1e-4) | (b_p > 1.0 - 1e-4)).sum().item())
                                sat_den += int(b_p.numel())
                                ret_t = torch.tensor([ro["reward"]], dtype=torch.float32, device=device)
                                c_mask = torch.ones((1, 1), dtype=torch.bool, device=device) if is_prompt_only else ro["mask"].to(device)
                                lv = critic_loss_bce(b_p, hv_p, ret_t, c_mask, args.critic_aux_weight)
                                w = 1.0 / len(mb)
                                (w * lv).backward()
                                mb_loss += w * float(lv.item())
                        clip_grad_norm_(critic_net.parameters(), 1.0, error_if_nonfinite=True)
                        critic_optimizer.step()
                        c_loss_sum += mb_loss
                        c_steps += 1
                critic_loss_val = c_loss_sum / max(1, c_steps)
                bf16_sat_frac = sat_num / max(1, sat_den)
            for ro in rollouts:
                ro["critic_features"] = None

            model.train()
            actor_loss_sum = 0.0
            clipped_tokens_total = 0
            pre_clip_gnorms: list[float] = []
            skip_actor = all(float(ro["advantages"].abs().max().item()) < 1e-8 for ro in rollouts)

            if not skip_actor:
                for epoch in range(args.ppo_epochs):
                    ep_loss = 0.0
                    for mb_start in range(0, len(rollouts), mini_batch_size):
                        mb = rollouts[mb_start : mb_start + mini_batch_size]
                        policy_optimizer.zero_grad(set_to_none=True)
                        for ro in mb:
                            w = 1.0 / len(mb)
                            in_ids = ro["input_ids"].to(device)
                            a_mask = ro["attention_mask"].to(device)
                            p_ids = position_ids_from_mask(a_mask)
                            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, cache_enabled=False):
                                out = model(input_ids=in_ids, attention_mask=a_mask, position_ids=p_ids, use_cache=False)
                                start = ro["prompt_width"] - 1
                                logits = out.logits[:, start : start + ro["length"]]
                                new_lp = sequence_log_probs(logits, ro["completions"].to(device), temperature=1.0)
                            old_lp = ro["old_log_probs"].to(device)
                            ratio = torch.exp(new_lp - old_lp)
                            m_gpu = ro["mask"].to(device)
                            clipped_tokens_total += int(((ratio[m_gpu] - 1.0).abs() > args.clip_epsilon).sum().item())
                            if epoch == 0 and mb_start == 0:
                                err = float((ratio[m_gpu] - 1.0).abs().max().item())
                                if not torch.isfinite(ratio[m_gpu]).all() or err > args.ratio_tolerance:
                                    raise RuntimeError(f"Unchanged-policy ratio error too large: {err:.6g}")
                            ppo_l = actor_surrogate_loss(ratio, ro["advantages"].to(device), m_gpu, args.clip_epsilon, loss_norm=args.loss_norm)
                            (w * ppo_l).backward()
                            ep_loss += (w / (len(rollouts) / mini_batch_size)) * float(ppo_l.item())
                        gnorm = float(clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                        pre_clip_gnorms.append(gnorm)
                        policy_optimizer.step()
                    actor_loss_sum += ep_loss
            upd_s = time.monotonic() - t_upd
            step_s = time.monotonic() - t_step

            token_count += total_actions
            mean_len = total_actions / len(rollouts)
            trunc_rate = sum(1 for ro in rollouts if ro["finish_reason"] == "length") / len(rollouts)
            loop_rate = sum(1 for ro in rollouts if ro["is_loop"]) / len(rollouts)
            clip_frac = clipped_tokens_total / max(1, total_actions * args.ppo_epochs)
            pre_gnorm = sum(pre_clip_gnorms) / max(1, len(pre_clip_gnorms))
            gclip_hit = sum(1 for g in pre_clip_gnorms if g > 1.0) / max(1, len(pre_clip_gnorms))

            rec = {
                "step": step,
                "generated_tokens": token_count,
                "batch_tokens": total_actions,
                "train/reward": reward_seq_mean,
                "train/reward_seq_mean": reward_seq_mean,
                "train/baseline_seq_mean": baseline_seq_mean,
                "train/reward_tok_mean": reward_tok_mean,
                "train/baseline_tok_mean": baseline_tok_mean,
                "train/mean_length": mean_len,
                "train/truncation_rate": trunc_rate,
                "train/loop_rate": loop_rate,
                "train/clip_fraction": clip_frac,
                "train/actor_loss": actor_loss_sum / max(1, args.ppo_epochs),
                "train/critic_loss": critic_loss_val,
                "critic/ev_early": ev_early,
                "critic/ev_mid": ev_mid,
                "critic/ev_late": ev_late,
                "critic/bf16_sat_frac": bf16_sat_frac,
                **rich_critic_diag,
                "actor/pre_clip_grad_norm": pre_gnorm,
                "actor/grad_clip_hit_frac": gclip_hit,
                "dr_grpo/zero_group_frac": zero_group_frac,
                **poise_diag,
                "verify/error_rate": verify_errors / max(1, len(rollouts)),
                "sync/vllm_median_abs_dev": sync_med,
                "sync/tis_frac_gt2": tis_gt2_count / max(1, tis_total_count),
                "perf/step_s": step_s,
                "perf/gen_s": gen_s,
                "perf/fwd_s": fwd_s,
                "perf/upd_s": upd_s,
                "perf/verify_s": ver_s,
                "perf/sync_s": sync_s,
                "perf/gen_tok_per_s": total_actions / max(0.1, gen_s),
                "perf/peak_gpu_gb": torch.cuda.max_memory_allocated() / (1024**3),
            }
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")

            print(
                f"[{args.run_name} s{step:03d} | {token_count/1e6:5.2f}M/{args.token_budget/1e6:.1f}M] "
                f"rew={reward_seq_mean:.3f} base_seq={baseline_seq_mean:.3f} "
                f"len={mean_len:.0f} trunc={trunc_rate*100:.1f}% ev=({ev_early:+.2f}/{ev_mid:+.2f}/{ev_late:+.2f}) "
                f"gnorm={pre_gnorm:.0f} clip={clip_frac*100:.2f}% sync={sync_med:.4f} err={verify_errors} "
                f"gen={total_actions/max(0.1,gen_s):.0f}tok/s ({step_s:.1f}s)",
                flush=True,
            )

            if not saved_1m and token_count >= 1_000_000:
                saved_1m = True
                _save_ckpt("tok_1M")
            if not saved_5m and token_count >= 5_000_000:
                saved_5m = True
                _save_ckpt("tok_5M")
            if token_count >= next_save_tokens:
                next_save_tokens = token_count + args.save_every_tokens
                _save_ckpt("latest")

            if preempt.requested and token_count < args.token_budget:
                _save_ckpt("latest")
                preempted = True
                break

        if not preempted:
            _save_ckpt("latest")
            _save_ckpt("final")
            atomic_write_json(
                out_dir / "train_summary.json",
                {
                    "run_name": args.run_name,
                    "critic": critic,
                    "thinking": True,
                    "steps": step,
                    "generated_tokens": token_count,
                    "elapsed_s": round(time.monotonic() - t_train_start, 1),
                    "final_adapter_rel_path": f"runs/{args.run_name}/final",
                },
            )
    finally:
        try:
            llm.llm_engine.engine_core.shutdown()
        except Exception:
            pass
        shutil.rmtree(sync_root, ignore_errors=True)

    return 75 if preempted else 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--model", default="qwen3_4b", choices=sorted(MODEL_SPECS.keys()))
    p.add_argument(
        "--critic",
        required=True,
        choices=["mean_mcpo", "prompt_v0", "final_head", "l19_mlp", "l19_v0", "poise_l19", "poise", "batch_loo", "dr_grpo", "logit_sum_ridge"] + sorted(NEW_CRITIC_NAMES),
    )
    p.add_argument("--spec-method", default="auto", choices=["auto", "eagle3", "ngram", "none"])
    p.add_argument("--token-budget", type=int, default=10_000_000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--mini-batch-size", type=int, default=8)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--critic-epochs", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--critic-learning-rate", type=float, default=1e-4)
    p.add_argument("--critic-mlp-lr", type=float, default=3e-4)
    p.add_argument("--critic-depth-lr", type=float, default=3e-5)
    p.add_argument("--vllm-gpu-mem-util", type=float, default=0.45)
    p.add_argument("--vllm-max-num-seqs", type=int, default=0)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--critic-aux-weight", type=float, default=0.25)
    p.add_argument("--loss-norm", type=float, default=0.0)
    p.add_argument("--max-prompt-length", type=int, default=4096)
    p.add_argument("--max-completion-length", type=int, default=16384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every-tokens", type=int, default=500_000)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--ratio-tolerance", type=float, default=0.01)
    p.add_argument("--max-sync-median-dev", type=float, default=0.05)
    p.add_argument("--verify-workers", type=int, default=12)
    args = p.parse_args()
    sys.exit(train_dapo(args))


if __name__ == "__main__":
    main()
