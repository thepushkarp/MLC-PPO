"""Streaming multi-layer critic heads, patched losses, and diagnostics for MCPO.

Implements all 7 fixes over legacy `mean_mcpo`:
  1. Residual all-layer head (`residual_mcpo` 1-band / 3-band): 1 final-layer MLP
     + zero-init linear depth residual(s) `u` (`36x` fewer params, exact `final_head` at u=0).
  2. Additive logit aggregation + single final sigmoid (`aux_weight = 0.0`), eliminating
     probability-averaging `0.50` ceiling drag.
  3. Token-weighted `BCEWithLogits` with fixed divisor (`mini_batch_size * max_completion_len`),
     matching the actor's token-sum policy gradient.
  4. Step-1 `batch_loo` baseline + `b_0 = logit(clip(mean(R_step1), 0.05, 0.95))` init.
  5. Direct block forward hooks on `model.layers[0..L-1]` (`output_hidden_states=False`):
     fixes HF's post-`model.norm` mismatch on layer L and streams GPU means (`9x-18x` less RAM).
  6. Parameter-free FP32 `RMSNorm_0` (native to Qwen3, SmolLM3, OLMo3).
  7. Split critic LR (`3e-4` final MLP, `3e-5` depth residual `u`) + bias/Brier/delta-Brier logs.

Also provides `PatchedMeanMCPO` (bug-fix isolation control) and `LogitSumLinearRidge`
(convex L-BFGS Ridge over all L layers for Stage 0 offline benchmarking).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

NEW_CRITIC_NAMES = frozenset({
    "residual_mcpo",
    "residual_mcpo_3band",
    "final_rms",
    "mean_mcpo_patched",
})


def resolve_backbone_rms_eps(model_or_cfg: Any) -> float:
    """Resolve backbone RMSNorm epsilon from model or HF config (default 1e-6)."""
    cfg = getattr(model_or_cfg, "config", model_or_cfg)
    cfg = getattr(cfg, "text_config", cfg)
    for attr in ("rms_norm_eps", "layer_norm_eps"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return float(val)
    return 1e-6


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Return `model.layers` (0-indexed decoder blocks) across raw HF and PEFT wrappers."""
    cur: Any = model
    for _ in range(4):
        if hasattr(cur, "layers") and isinstance(cur.layers, nn.ModuleList):
            return cur.layers
        if hasattr(cur, "model"):
            cur = cur.model
        elif hasattr(cur, "base_model"):
            cur = cur.base_model
        else:
            break
    raise AttributeError(f"Could not locate decoder block ModuleList `.layers` on {type(model).__name__}")


def rmsnorm_no_affine(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm computed in FP32, returning FP32 tensor."""
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * inv_rms


def split_depth_bands(num_layers: int, num_bands: int) -> list[tuple[int, int]]:
    """Partition intermediate blocks `0 .. num_layers - 2` into `num_bands` contiguous ranges."""
    n_inter = num_layers - 1
    if num_bands <= 0 or n_inter <= 0:
        return []
    if num_bands == 1:
        return [(0, n_inter)]
    bands: list[tuple[int, int]] = []
    for b in range(num_bands):
        lo = (b * n_inter) // num_bands
        hi = ((b + 1) * n_inter) // num_bands
        if hi > lo:
            bands.append((lo, hi))
    return bands


def stratified_token_indices(length: int, k: int = 32) -> list[int]:
    """Deterministic stratified token indices across `[0, length)` for K-subsample replay."""
    if length <= 0:
        return []
    if length <= k:
        return list(range(length))
    return sorted({int((i + 0.5) * length / k) for i in range(k)})


class StreamingLayerTap:
    """Forward-hook context manager that streams pre-action block outputs on GPU.

    Never sets `output_hidden_states=True`, taps every block `0 .. L-1` identically
    before the backbone's final `model.norm`, normalizes with parameter-free FP32
    `RMSNorm_0`, and accumulates running depth means on GPU before offloading compact
    BF16 features to CPU.
    """

    def __init__(
        self,
        model: nn.Module,
        mode: str,
        rms_eps: float | None = None,
        subsample_k: int = 32,
        offload_to_cpu: bool = True,
    ) -> None:
        assert mode in {"residual_1band", "residual_3band", "final_only", "all_layers", "offline_all"}
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)
        self.mode = mode
        self.rms_eps = resolve_backbone_rms_eps(model) if rms_eps is None else float(rms_eps)
        self.subsample_k = int(subsample_k)
        self.offload_to_cpu = bool(offload_to_cpu)

        if mode in {"residual_1band", "offline_all"}:
            self.bands_1 = split_depth_bands(self.num_layers, 1)
        else:
            self.bands_1 = []
        if mode in {"residual_3band", "offline_all"}:
            self.bands_3 = split_depth_bands(self.num_layers, 3)
        else:
            self.bands_3 = []

        self._handles: list[Any] = []
        self._start: int = 0
        self._length: int = 0
        self._k_idx: torch.Tensor | None = None
        self._reset_buffers()

    def _reset_buffers(self) -> None:
        self._final: torch.Tensor | None = None
        self._band1_sums: list[torch.Tensor | None] = [None] * len(self.bands_1)
        self._band1_cnts: list[int] = [0] * len(self.bands_1)
        self._band3_sums: list[torch.Tensor | None] = [None] * len(self.bands_3)
        self._band3_cnts: list[int] = [0] * len(self.bands_3)
        self._all_layers: list[torch.Tensor] = []
        self._sub_layers: list[torch.Tensor] = []

    def prepare(self, start: int, length: int) -> None:
        """Configure pre-action slice `[start, start + length)` before a forward call."""
        self._start = int(start)
        self._length = int(length)
        self._reset_buffers()
        if self.mode == "offline_all":
            self._k_idx = torch.tensor(stratified_token_indices(self._length, self.subsample_k), dtype=torch.long)
        else:
            self._k_idx = None

    def _to_store(self, t: torch.Tensor) -> torch.Tensor:
        out = t.to(dtype=torch.bfloat16)
        return out.cpu() if self.offload_to_cpu else out

    def _make_hook(self, layer_idx: int):
        is_last = layer_idx == self.num_layers - 1
        b1_slot = next((i for i, (lo, hi) in enumerate(self.bands_1) if lo <= layer_idx < hi), -1)
        b3_slot = next((i for i, (lo, hi) in enumerate(self.bands_3) if lo <= layer_idx < hi), -1)

        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if self._length <= 0:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            # Strictly pre-action tokens: [1, T, d]
            h_slice = hidden[:, self._start : self._start + self._length, :].detach()
            x = rmsnorm_no_affine(h_slice, eps=self.rms_eps)  # [1, T, d] float32

            if is_last:
                self._final = self._to_store(x)

            if b1_slot >= 0:
                if self._band1_sums[b1_slot] is None:
                    self._band1_sums[b1_slot] = x.clone()
                else:
                    self._band1_sums[b1_slot].add_(x)
                self._band1_cnts[b1_slot] += 1

            if b3_slot >= 0:
                if self._band3_sums[b3_slot] is None:
                    self._band3_sums[b3_slot] = x.clone()
                else:
                    self._band3_sums[b3_slot].add_(x)
                self._band3_cnts[b3_slot] += 1

            if self.mode == "all_layers":
                self._all_layers.append(self._to_store(x))

            if self.mode == "offline_all" and self._k_idx is not None:
                k_dev = self._k_idx.to(device=x.device)
                xk = x.index_select(dim=1, index=k_dev)  # [1, K, d]
                self._sub_layers.append(self._to_store(xk))

        return _hook

    def __enter__(self) -> "StreamingLayerTap":
        self._handles = []
        if self.mode == "final_only":
            idx = self.num_layers - 1
            self._handles.append(self.layers[idx].register_forward_hook(self._make_hook(idx)))
        else:
            for idx in range(self.num_layers):
                self._handles.append(self.layers[idx].register_forward_hook(self._make_hook(idx)))
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._reset_buffers()

    def pop_features(self) -> dict[str, Any]:
        """Finalize streaming averages and return compact BF16 features."""
        assert self._final is not None, "StreamingLayerTap did not capture the final decoder block"
        out: dict[str, Any] = {"final": self._final}

        if self.mode == "residual_1band":
            out["bands"] = [
                self._to_store(s.div_(max(1, c)))
                for s, c in zip(self._band1_sums, self._band1_cnts)
                if s is not None
            ]
        elif self.mode == "residual_3band":
            out["bands"] = [
                self._to_store(s.div_(max(1, c)))
                for s, c in zip(self._band3_sums, self._band3_cnts)
                if s is not None
            ]
        elif self.mode == "final_only":
            out["bands"] = []
        elif self.mode == "all_layers":
            out["layers"] = self._all_layers
        elif self.mode == "offline_all":
            out["bands_1"] = [
                self._to_store(s.div_(max(1, c)))
                for s, c in zip(self._band1_sums, self._band1_cnts)
                if s is not None
            ]
            out["bands_3"] = [
                self._to_store(s.div_(max(1, c)))
                for s, c in zip(self._band3_sums, self._band3_cnts)
                if s is not None
            ]
            # [L, K, d] BF16
            out["sub_layers"] = torch.cat(self._sub_layers, dim=0)
            out["sub_indices"] = self._k_idx.tolist() if self._k_idx is not None else []

        self._reset_buffers()
        return out


@dataclass
class CriticOutput:
    baseline: torch.Tensor       # [B, T] probability in (0, 1)
    total_logit: torch.Tensor    # [B, T] combined logit Z(t)
    final_logit: torch.Tensor    # [B, T] final-layer branch logit Z_final(t)
    depth_logit: torch.Tensor    # [B, T] intermediate depth branch logit Z_depth(t)


class ResidualMCPO(nn.Module):
    """Streaming residual all-layer critic: final-layer MLP + zero-init linear depth residual(s).

    When `num_bands == 0`, reduces identically to `final_rms` (matched final-only control).
    When `depth_heads` weights are 0 (at init), recovers `final_rms` exactly.
    """

    def __init__(self, hidden_size: int, num_bands: int = 1, head_size: int = 256) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_bands = int(num_bands)
        self.head_size = int(head_size)

        self.fc1 = nn.Linear(self.hidden_size, self.head_size)
        self.fc2 = nn.Linear(self.head_size, 1)
        self.depth_heads = nn.ModuleList(
            nn.Linear(self.hidden_size, 1, bias=False) for _ in range(self.num_bands)
        )

        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        for head in self.depth_heads:
            nn.init.zeros_(head.weight)

        self.bias_calibrated: bool = False

    def init_bias_from_rate(self, mean_reward: float) -> float:
        """Initialize `fc2.bias = logit(clip(mean_reward, 0.05, 0.95))` after Step 1."""
        p = max(0.05, min(0.95, float(mean_reward)))
        b0 = math.log(p / (1.0 - p))
        with torch.no_grad():
            self.fc2.bias.fill_(b0)
        self.bias_calibrated = True
        return b0

    def forward(
        self,
        final_feat: torch.Tensor,
        band_feats: Sequence[torch.Tensor] = (),
    ) -> CriticOutput:
        if len(band_feats) != self.num_bands:
            raise ValueError(f"Expected {self.num_bands} depth band tensors, got {len(band_feats)}")
        x_final = final_feat.detach().float()
        h = F.silu(self.fc1(x_final))
        z_final = self.fc2(h).squeeze(-1)

        if self.num_bands == 0:
            z_depth = torch.zeros_like(z_final)
        else:
            z_depth = torch.zeros_like(z_final)
            for feat, head in zip(band_feats, self.depth_heads):
                z_depth = z_depth + head(feat.detach().float()).squeeze(-1)

        z_total = z_final + z_depth
        baseline = torch.sigmoid(z_total)
        return CriticOutput(
            baseline=baseline,
            total_logit=z_total,
            final_logit=z_final,
            depth_logit=z_depth,
        )

    def make_optimizer(
        self,
        mlp_lr: float = 3e-4,
        depth_lr: float = 3e-5,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.99),
    ) -> torch.optim.AdamW:
        """Split-LR AdamW: `mlp_lr` on final MLP, `depth_lr` on `u`, zero WD on biases."""
        groups: list[dict[str, Any]] = [
            {"params": [self.fc1.weight, self.fc2.weight], "lr": mlp_lr, "weight_decay": weight_decay},
            {"params": [self.fc1.bias, self.fc2.bias], "lr": mlp_lr, "weight_decay": 0.0},
        ]
        if self.num_bands > 0:
            groups.append({
                "params": [h.weight for h in self.depth_heads],
                "lr": depth_lr,
                "weight_decay": weight_decay,
            })
        return torch.optim.AdamW(groups, betas=betas, eps=1e-8)


class PatchedMeanMCPO(nn.Module):
    """Bug-fix isolation control: L independent MLPs, but with Fixes #1-#5 applied.

    Uses pre-RMSNormed raw block taps, averages LOGITS before a single final sigmoid,
    shared calibrated bias `b_0`, and token-weighted BCEWithLogits (`aux = 0`).
    """

    def __init__(self, hidden_size: int, num_layers: int, head_size: int = 256) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.head_size = int(head_size)

        self.heads = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.hidden_size, self.head_size),
                nn.SiLU(),
                nn.Linear(self.head_size, 1, bias=False),
            )
            for _ in range(self.num_layers)
        )
        self.bias = nn.Parameter(torch.zeros(1))
        for head in self.heads:
            nn.init.zeros_(head[0].bias)
            nn.init.zeros_(head[2].weight)
        self.bias_calibrated: bool = False

    def init_bias_from_rate(self, mean_reward: float) -> float:
        p = max(0.05, min(0.95, float(mean_reward)))
        b0 = math.log(p / (1.0 - p))
        with torch.no_grad():
            self.bias.fill_(b0)
        self.bias_calibrated = True
        return b0

    def forward(self, layer_feats: Sequence[torch.Tensor]) -> CriticOutput:
        if len(layer_feats) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layer tensors, got {len(layer_feats)}")
        z_sum: torch.Tensor | None = None
        z_final: torch.Tensor | None = None
        for idx, (feat, head) in enumerate(zip(layer_feats, self.heads)):
            zl = head(feat.detach().float()).squeeze(-1)
            if z_sum is None:
                z_sum = zl
            else:
                z_sum = z_sum + zl
            if idx == self.num_layers - 1:
                z_final = zl
        assert z_sum is not None and z_final is not None
        z_total = z_sum / float(self.num_layers) + self.bias
        z_final_b = z_final + self.bias
        z_depth = z_total - z_final_b
        return CriticOutput(
            baseline=torch.sigmoid(z_total),
            total_logit=z_total,
            final_logit=z_final_b,
            depth_logit=z_depth,
        )

    def make_optimizer(
        self,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.99),
    ) -> torch.optim.AdamW:
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = [self.bias]
        for head in self.heads:
            decay_params.extend([head[0].weight, head[2].weight])
            nodecay_params.append(head[0].bias)
        return torch.optim.AdamW(
            [
                {"params": decay_params, "lr": lr, "weight_decay": weight_decay},
                {"params": nodecay_params, "lr": lr, "weight_decay": 0.0},
            ],
            betas=betas,
            eps=1e-8,
        )


def token_weighted_bce_with_logits(
    logits: torch.Tensor,
    reward: float,
    divisor: float,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Fixed-divisor token-weighted BCEWithLogits, optionally chunked over time."""
    flat = logits.float().reshape(-1)
    n = flat.numel()
    if n == 0:
        return flat.sum()
    target_val = max(0.0, min(1.0, float(reward)))
    if n <= chunk_size:
        targets = torch.full_like(flat, target_val)
        return F.binary_cross_entropy_with_logits(flat, targets, reduction="sum") / float(divisor)
    loss_acc = flat.new_zeros(())
    for s in range(0, n, chunk_size):
        seg = flat[s : s + chunk_size]
        targets = torch.full_like(seg, target_val)
        loss_acc = loss_acc + F.binary_cross_entropy_with_logits(seg, targets, reduction="sum")
    return loss_acc / float(divisor)


def critic_tap_mode(critic_name: str) -> str:
    if critic_name == "residual_mcpo":
        return "residual_1band"
    if critic_name == "residual_mcpo_3band":
        return "residual_3band"
    if critic_name == "final_rms":
        return "final_only"
    if critic_name == "mean_mcpo_patched":
        return "all_layers"
    raise ValueError(f"Unsupported streaming critic: {critic_name!r}")


def build_new_critic(
    critic_name: str,
    hidden_size: int,
    num_layers: int,
    head_size: int = 256,
    mlp_lr: float = 3e-4,
    depth_lr: float = 3e-5,
    weight_decay: float = 0.01,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, torch.optim.Optimizer]:
    if critic_name == "residual_mcpo":
        net: nn.Module = ResidualMCPO(hidden_size, num_bands=1, head_size=head_size).to(device=device, dtype=torch.float32)
        opt = net.make_optimizer(mlp_lr=mlp_lr, depth_lr=depth_lr, weight_decay=weight_decay)
    elif critic_name == "residual_mcpo_3band":
        net = ResidualMCPO(hidden_size, num_bands=3, head_size=head_size).to(device=device, dtype=torch.float32)
        opt = net.make_optimizer(mlp_lr=mlp_lr, depth_lr=depth_lr, weight_decay=weight_decay)
    elif critic_name == "final_rms":
        net = ResidualMCPO(hidden_size, num_bands=0, head_size=head_size).to(device=device, dtype=torch.float32)
        opt = net.make_optimizer(mlp_lr=mlp_lr, depth_lr=depth_lr, weight_decay=weight_decay)
    elif critic_name == "mean_mcpo_patched":
        net = PatchedMeanMCPO(hidden_size, num_layers=num_layers, head_size=head_size).to(device=device, dtype=torch.float32)
        opt = net.make_optimizer(lr=mlp_lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown new critic: {critic_name!r}")
    return net, opt


def forward_new_critic(
    critic_name: str,
    critic_net: nn.Module,
    feats_dict: dict[str, Any],
    device: torch.device,
) -> CriticOutput:
    if critic_name == "mean_mcpo_patched":
        layers_gpu = [f.to(device=device, dtype=torch.float32) for f in feats_dict["layers"]]
        return critic_net(layers_gpu)
    final_gpu = feats_dict["final"].to(device=device, dtype=torch.float32)
    bands_gpu = [f.to(device=device, dtype=torch.float32) for f in feats_dict.get("bands", [])]
    return critic_net(final_gpu, bands_gpu)


def compute_rich_critic_diagnostics(rollouts: list[dict[str, Any]]) -> dict[str, float]:
    """Compute token-weighted bias, Brier, uncentered EV, and depth-branch diagnostics."""
    if not rollouts:
        return {}
    tot_tok = 0
    sum_b = 0.0
    sum_r = 0.0
    sum_sq_err = 0.0
    sum_r_sq = 0.0
    sum_brier_final = 0.0
    has_branch = True
    z_final_vals: list[torch.Tensor] = []
    z_depth_vals: list[torch.Tensor] = []

    for ro in rollouts:
        b = ro["baseline"].detach().float().reshape(-1)
        t_len = int(b.numel())
        if t_len == 0:
            continue
        r = float(ro["reward"])
        tot_tok += t_len
        sum_b += float(b.sum().item())
        sum_r += r * t_len
        sum_r_sq += (r * r) * t_len
        sum_sq_err += float((b - r).pow(2).sum().item())

        zf = ro.get("z_final")
        zd = ro.get("z_depth")
        if zf is not None and zd is not None:
            zf_1d = zf.detach().float().reshape(-1)
            zd_1d = zd.detach().float().reshape(-1)
            z_final_vals.append(zf_1d)
            z_depth_vals.append(zd_1d)
            sum_brier_final += float((torch.sigmoid(zf_1d) - r).pow(2).sum().item())
        else:
            has_branch = False

    if tot_tok == 0:
        return {}
    mean_b = sum_b / tot_tok
    mean_r = sum_r / tot_tok
    brier_tok = sum_sq_err / tot_tok
    var_r = max(0.0, (sum_r_sq / tot_tok) - mean_r * mean_r)
    ev_uncentered = (1.0 - brier_tok / var_r) if var_r > 1e-8 else 0.0

    diag: dict[str, float] = {
        "critic/bias_tok": mean_b - mean_r,
        "critic/brier_tok": brier_tok,
        "critic/ev_uncentered": ev_uncentered,
    }
    if has_branch and z_final_vals:
        zf_all = torch.cat(z_final_vals)
        zd_all = torch.cat(z_depth_vals)
        brier_final = sum_brier_final / tot_tok
        diag["critic/z_final_std"] = float(zf_all.std(unbiased=False).item())
        diag["critic/z_depth_std"] = float(zd_all.std(unbiased=False).item())
        diag["critic/delta_brier_depth"] = brier_final - brier_tok
    return diag


class LogitSumLinearRidge:
    """Convex all-layer linear logistic-Ridge probe (Opus #1, for Stage 0 offline tournament).

    Maintains a rolling replay buffer of `K`-subsampled tokens (`[L, K, d]` per trajectory),
    freezes per-channel `(mu_l, sigma_l)` from step 1, and solves the exact Ridge-logistic
    optimum via warm-started L-BFGS across a small lambda grid with out-of-sample selection.
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        lambdas: Sequence[float] = (1e-3, 1e-2, 1e-1),
        replay_steps: int = 8,
        lbfgs_iters: int = 30,
        device: torch.device | str = "cuda",
    ) -> None:
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.dim = self.num_layers * self.hidden_size
        self.lambdas = tuple(float(l) for l in lambdas)
        self.replay_steps = int(replay_steps)
        self.lbfgs_iters = int(lbfgs_iters)
        self.device = torch.device(device)

        self.mu: torch.Tensor | None = None      # [L, 1, d]
        self.sigma: torch.Tensor | None = None   # [L, 1, d]
        self.weights: list[torch.Tensor] = [
            torch.zeros(self.dim, dtype=torch.float32, device=self.device) for _ in self.lambdas
        ]
        self.biases: list[float] = [0.0 for _ in self.lambdas]
        self.oos_bce_hist: list[list[float]] = [[] for _ in self.lambdas]
        self.best_idx: int = min(1, len(self.lambdas) - 1)
        self.buffer: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []  # (X_flat, y, w)
        self.fitted: bool = False

    def _standardize_flatten(self, sub_layers: torch.Tensor) -> torch.Tensor:
        """sub_layers: [N, L, K, d] -> [N*K, L*d] float32 on device."""
        assert self.mu is not None and self.sigma is not None
        x = sub_layers.to(device=self.device, dtype=torch.float32)
        # [N, L, K, d]
        x = ((x - self.mu.unsqueeze(0)) / self.sigma.unsqueeze(0)).clamp(-8.0, 8.0)
        x = x / math.sqrt(float(self.num_layers))
        n, l, k, d = x.shape
        return x.permute(0, 2, 1, 3).reshape(n * k, l * d)

    def predict_batch(self, sub_layers: torch.Tensor) -> list[torch.Tensor]:
        """Return list of predicted probabilities [N, K] for each lambda probe."""
        n, _l, k, _d = sub_layers.shape
        if not self.fitted or self.mu is None:
            return [torch.full((n, k), 0.5, dtype=torch.float32) for _ in self.lambdas]
        xf = self._standardize_flatten(sub_layers)
        preds: list[torch.Tensor] = []
        with torch.no_grad():
            for w, b in zip(self.weights, self.biases):
                z = xf @ w + b
                preds.append(torch.sigmoid(z).clamp(0.02, 0.98).reshape(n, k).cpu())
        return preds

    def predict_selected(self, sub_layers: torch.Tensor) -> torch.Tensor:
        return self.predict_batch(sub_layers)[self.best_idx]

    def observe_and_fit(
        self,
        sub_layers: torch.Tensor,
        rewards: Sequence[float],
        lengths: Sequence[int],
    ) -> dict[str, float]:
        """Score OOS BCE for lambda selection, append to replay buffer, and re-fit via L-BFGS."""
        n, _l, k, _d = sub_layers.shape
        r_vec = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        len_vec = torch.tensor(lengths, dtype=torch.float32, device=self.device)
        y_tok = r_vec.unsqueeze(1).expand(n, k).reshape(-1)
        w_tok = (len_vec / float(k)).unsqueeze(1).expand(n, k).reshape(-1)

        if self.mu is None:
            x0 = sub_layers.to(device=self.device, dtype=torch.float32)  # [N, L, K, d]
            self.mu = x0.mean(dim=(0, 2), keepdim=False).unsqueeze(1)    # [L, 1, d]
            self.sigma = x0.std(dim=(0, 2), unbiased=False).clamp_min(1e-3).unsqueeze(1)
            mean_r = float(r_vec.mean().item())
            p = max(0.05, min(0.95, mean_r))
            b0 = math.log(p / (1.0 - p))
            self.biases = [b0 for _ in self.lambdas]

        xf = self._standardize_flatten(sub_layers)

        # Out-of-sample BCE scoring before updating on this batch
        if self.fitted:
            w_norm = w_tok / w_tok.sum().clamp_min(1.0)
            with torch.no_grad():
                for j, (w, b) in enumerate(zip(self.weights, self.biases)):
                    z = xf @ w + b
                    bce = float((F.binary_cross_entropy_with_logits(z, y_tok, reduction="none") * w_norm).sum().item())
                    self.oos_bce_hist[j].append(bce)
                    if len(self.oos_bce_hist[j]) > 3:
                        self.oos_bce_hist[j].pop(0)
            avg_oos = [sum(h) / max(1, len(h)) for h in self.oos_bce_hist]
            self.best_idx = int(min(range(len(self.lambdas)), key=lambda j: avg_oos[j]))

        self.buffer.append((xf.cpu(), y_tok.cpu(), w_tok.cpu()))
        if len(self.buffer) > self.replay_steps:
            self.buffer.pop(0)

        x_all = torch.cat([t[0] for t in self.buffer], dim=0).to(self.device)
        y_all = torch.cat([t[1] for t in self.buffer], dim=0).to(self.device)
        w_all = torch.cat([t[2] for t in self.buffer], dim=0).to(self.device)
        w_all = w_all / w_all.sum().clamp_min(1.0)

        for j, lam in enumerate(self.lambdas):
            w_param = nn.Parameter(self.weights[j].clone())
            b_param = nn.Parameter(torch.tensor(self.biases[j], dtype=torch.float32, device=self.device))
            opt = torch.optim.LBFGS(
                [w_param, b_param],
                lr=1.0,
                max_iter=self.lbfgs_iters,
                line_search_fn="strong_wolfe",
            )

            def _closure():
                opt.zero_grad()
                z = x_all @ w_param + b_param
                data_loss = (F.binary_cross_entropy_with_logits(z, y_all, reduction="none") * w_all).sum()
                reg = 0.5 * lam * w_param.pow(2).sum()
                loss = data_loss + reg
                loss.backward()
                return loss

            opt.step(_closure)
            self.weights[j] = w_param.detach().clone()
            self.biases[j] = float(b_param.detach().item())

        self.fitted = True
        w_sel = self.weights[self.best_idx].reshape(self.num_layers, self.hidden_size)
        layer_norms = w_sel.norm(dim=-1)
        b1 = max(1, self.num_layers // 3)
        b2 = max(b1 + 1, (2 * self.num_layers) // 3)
        return {
            "ridge/selected_lambda": float(self.lambdas[self.best_idx]),
            "ridge/bias_b0": float(self.biases[self.best_idx]),
            "ridge/norm_early": float(layer_norms[:b1].mean().item()),
            "ridge/norm_mid": float(layer_norms[b1:b2].mean().item()),
            "ridge/norm_late": float(layer_norms[b2:].mean().item()),
        }

    def selected_layer_weights(self) -> tuple[torch.Tensor, float]:
        """Return `(U_selected [L, d], bias)` on `self.device` for streaming per-token inference."""
        u = self.weights[self.best_idx].reshape(self.num_layers, self.hidden_size).to(self.device)
        return u, float(self.biases[self.best_idx])

    def state_dict(self) -> dict[str, Any]:
        return {
            "mu": self.mu.cpu() if self.mu is not None else None,
            "sigma": self.sigma.cpu() if self.sigma is not None else None,
            "weights": [w.cpu() for w in self.weights],
            "biases": list(self.biases),
            "oos_bce_hist": [list(h) for h in self.oos_bce_hist],
            "best_idx": int(self.best_idx),
            "buffer": [(x.cpu(), y.cpu(), w.cpu()) for x, y, w in self.buffer],
            "fitted": bool(self.fitted),
        }

    def load_state_dict(self, st: dict[str, Any]) -> None:
        self.mu = st["mu"].to(self.device) if st.get("mu") is not None else None
        self.sigma = st["sigma"].to(self.device) if st.get("sigma") is not None else None
        self.weights = [w.to(self.device) for w in st["weights"]]
        self.biases = [float(b) for b in st["biases"]]
        self.oos_bce_hist = [list(h) for h in st["oos_bce_hist"]]
        self.best_idx = int(st["best_idx"])
        self.buffer = [(x.cpu(), y.cpu(), w.cpu()) for x, y, w in st["buffer"]]
        self.fitted = bool(st["fitted"])


class StreamingRidgeTap:
    """Zero-cache streaming hook for online RL `logit_sum_ridge`.

    Inside the existing no-grad old-logprob forward pass (`output_hidden_states=False`):
      1. Applies parameter-free FP32 `RMSNorm_0` to every block `0..L-1`.
      2. If `ridge.fitted`, streams exact full-sequence logit `Z(t) += x_std(t) @ u_l`
         in 4096-token chunks (`< 30 MB` transient VRAM) so ALL tokens get exact baselines.
      3. Captures `K=32` stratified pre-action tokens (`[L, K, d]` BF16, ~5 MB/trajectory)
         for L-BFGS Ridge replay fitting after the batch finishes.
    """

    def __init__(
        self,
        model: nn.Module,
        ridge: LogitSumLinearRidge,
        rms_eps: float | None = None,
        subsample_k: int = 32,
        token_chunk: int = 4096,
    ) -> None:
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)
        self.ridge = ridge
        self.rms_eps = resolve_backbone_rms_eps(model) if rms_eps is None else float(rms_eps)
        self.subsample_k = int(subsample_k)
        self.token_chunk = int(token_chunk)
        self._handles: list[Any] = []
        self._u_sel: torch.Tensor | None = None
        self._b_sel: float = 0.0
        self._start: int = 0
        self._length: int = 0
        self._k_idx: torch.Tensor | None = None
        self._z_acc: torch.Tensor | None = None
        self._sub_layers: list[torch.Tensor] = []

    def prepare(self, start: int, length: int) -> None:
        self._start = int(start)
        self._length = int(length)
        self._k_idx = torch.tensor(stratified_token_indices(self._length, self.subsample_k), dtype=torch.long)
        self._z_acc = None
        self._sub_layers = []

    def _make_hook(self, layer_idx: int):
        inv_sqrt_l = 1.0 / math.sqrt(float(self.num_layers))

        def _hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            if self._length <= 0 or self._k_idx is None:
                return
            hidden = output[0] if isinstance(output, tuple) else output
            h_slice = hidden[:, self._start : self._start + self._length, :].detach()  # [1, T, d]
            x = rmsnorm_no_affine(h_slice, eps=self.rms_eps)  # [1, T, d] fp32

            k_dev = self._k_idx.to(device=x.device)
            self._sub_layers.append(x.index_select(dim=1, index=k_dev).to(dtype=torch.bfloat16).cpu())

            if self._u_sel is not None and self.ridge.mu is not None and self.ridge.sigma is not None:
                mu_l = self.ridge.mu[layer_idx].to(device=x.device, dtype=torch.float32)       # [1, d]
                sig_l = self.ridge.sigma[layer_idx].to(device=x.device, dtype=torch.float32)   # [1, d]
                u_l = self._u_sel[layer_idx].to(device=x.device, dtype=torch.float32)          # [d]
                t_len = x.shape[1]
                if self._z_acc is None:
                    self._z_acc = torch.zeros((1, t_len), dtype=torch.float32, device=x.device)
                for s in range(0, t_len, self.token_chunk):
                    e = min(t_len, s + self.token_chunk)
                    xc = ((x[:, s:e, :] - mu_l.unsqueeze(0)) / sig_l.unsqueeze(0)).clamp(-8.0, 8.0) * inv_sqrt_l
                    self._z_acc[:, s:e].add_(torch.matmul(xc, u_l))

        return _hook

    def __enter__(self) -> "StreamingRidgeTap":
        if self.ridge.fitted:
            self._u_sel, self._b_sel = self.ridge.selected_layer_weights()
        else:
            self._u_sel, self._b_sel = None, 0.0
        self._handles = [
            self.layers[idx].register_forward_hook(self._make_hook(idx))
            for idx in range(self.num_layers)
        ]
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._z_acc = None
        self._sub_layers = []

    def pop_result(self) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return `(baseline [1, T] fp32 on CPU or None if unfitted, sub_layers [L, K, d] bf16 on CPU)`."""
        sub = torch.cat(self._sub_layers, dim=0)  # [L, K, d]
        baseline: torch.Tensor | None = None
        if self._z_acc is not None:
            baseline = torch.sigmoid(self._z_acc + self._b_sel).clamp(0.02, 0.98).cpu()
        self._z_acc = None
        self._sub_layers = []
        return baseline, sub
