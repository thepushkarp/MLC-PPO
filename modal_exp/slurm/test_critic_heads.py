"""CPU unit tests for streaming critic_heads, losses, diagnostics, and Colab notebook JSON."""

from __future__ import annotations

import json
import math
import py_compile
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.slurm.critic_heads import (
    LogitSumLinearRidge,
    PatchedMeanMCPO,
    ResidualMCPO,
    StreamingLayerTap,
    StreamingRidgeTap,
    build_new_critic,
    compute_rich_critic_diagnostics,
    forward_new_critic,
    rmsnorm_no_affine,
    token_weighted_bce_with_logits,
)


class _DummyBlock(nn.Module):
    def __init__(self, d: int, scale: float) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.proj.weight.mul_(scale)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + self.proj(x),)


class _DummyBackbone(nn.Module):
    """Mimics HF CausalLM where `model.norm` has a large learned gain applied only after block L."""

    def __init__(self, num_layers: int = 6, d: int = 32) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"rms_norm_eps": 1e-6})()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyBlock(d, 0.1) for _ in range(num_layers)])
        self.model.norm = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            # Deliberately distort post-norm to prove hooks capture raw pre-norm block L
            self.model.norm.weight.copy_(torch.eye(d) * 7.5)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        raw_outs: list[torch.Tensor] = []
        h = x
        for blk in self.model.layers:
            h = blk(h)[0]
            raw_outs.append(h.clone())
        post_norm = self.model.norm(h)
        return post_norm, raw_outs


def test_streaming_tap_matches_raw_prenorm_and_slices_pre_action() -> None:
    torch.manual_seed(0)
    backbone = _DummyBackbone(num_layers=6, d=32)
    x_in = torch.randn(1, 20, 32)
    prompt_len = 7
    comp_len = 13
    start = prompt_len - 1  # strict pre-action alignment

    with StreamingLayerTap(backbone, mode="residual_1band", offload_to_cpu=True) as tap:
        tap.prepare(start, comp_len)
        _post_norm, raw_outs = backbone(x_in)
        feats = tap.pop_features()

    # Exact reference on raw pre-norm block outputs
    normed = [rmsnorm_no_affine(r[:, start : start + comp_len, :], eps=1e-6) for r in raw_outs]
    ref_final = normed[-1].to(torch.bfloat16)
    ref_mean = (sum(normed[:-1]) / 5.0).to(torch.bfloat16)

    assert feats["final"].dtype == torch.bfloat16
    assert feats["final"].shape == (1, comp_len, 32)
    assert len(feats["bands"]) == 1
    assert torch.allclose(feats["final"].float(), ref_final.float(), atol=1e-3)
    assert torch.allclose(feats["bands"][0].float(), ref_mean.float(), atol=1e-3)

    # Verify 3-band mode produces 3 bands
    with StreamingLayerTap(backbone, mode="residual_3band", offload_to_cpu=True) as tap3:
        tap3.prepare(start, comp_len)
        backbone(x_in)
        f3 = tap3.pop_features()
    assert len(f3["bands"]) == 3


def test_residual_mcpo_param_counts_recovery_and_split_lr() -> None:
    # Qwen3-4B exact param counts: 655,873 (final) + 2,560 (1-band) = 658,433
    m1 = ResidualMCPO(hidden_size=2560, num_bands=1, head_size=256)
    m3 = ResidualMCPO(hidden_size=2560, num_bands=3, head_size=256)
    m0 = ResidualMCPO(hidden_size=2560, num_bands=0, head_size=256)
    assert sum(p.numel() for p in m0.parameters()) == 655_873
    assert sum(p.numel() for p in m1.parameters()) == 658_433
    assert sum(p.numel() for p in m3.parameters()) == 663_553

    # At u=0, residual_mcpo matches final_rms identically
    torch.manual_seed(1)
    xf = torch.randn(1, 12, 64)
    xb = [torch.randn(1, 12, 64)]
    net = ResidualMCPO(hidden_size=64, num_bands=1, head_size=32)
    b0 = net.init_bias_from_rate(0.25)
    assert abs(b0 - math.log(0.25 / 0.75)) < 1e-6
    out = net(xf, xb)
    assert torch.allclose(out.total_logit, out.final_logit)
    assert torch.allclose(out.depth_logit, torch.zeros_like(out.depth_logit))
    assert torch.allclose(out.baseline, torch.full_like(out.baseline, 0.25), atol=1e-5)

    # Split LR & bias weight decay check
    opt = net.make_optimizer(mlp_lr=3e-4, depth_lr=3e-5, weight_decay=0.01)
    assert len(opt.param_groups) == 3
    assert opt.param_groups[0]["lr"] == 3e-4 and opt.param_groups[0]["weight_decay"] == 0.01
    assert opt.param_groups[1]["lr"] == 3e-4 and opt.param_groups[1]["weight_decay"] == 0.0
    assert opt.param_groups[2]["lr"] == 3e-5 and opt.param_groups[2]["weight_decay"] == 0.01

    # Chunked vs unchunked token-weighted BCE parity + grad flow
    logits = net(xf, xb).total_logit
    l_full = token_weighted_bce_with_logits(logits, reward=1.0, divisor=100.0, chunk_size=1000)
    l_chunk = token_weighted_bce_with_logits(logits, reward=1.0, divisor=100.0, chunk_size=5)
    assert torch.allclose(l_full, l_chunk, atol=1e-6)
    l_full.backward()
    assert net.fc2.weight.grad is not None
    assert net.depth_heads[0].weight.grad is not None and net.depth_heads[0].weight.grad.abs().sum() > 0


def test_patched_mean_mcpo_and_diagnostics() -> None:
    net, opt = build_new_critic("mean_mcpo_patched", hidden_size=32, num_layers=4, head_size=16, device="cpu")
    assert isinstance(net, PatchedMeanMCPO)
    net.init_bias_from_rate(0.30)
    feats = {"layers": [torch.randn(1, 10, 32) for _ in range(4)]}
    out = forward_new_critic("mean_mcpo_patched", net, feats, torch.device("cpu"))
    assert torch.allclose(out.baseline, torch.full_like(out.baseline, 0.30), atol=1e-5)

    rollouts = [
        {"reward": 1.0, "baseline": torch.full((1, 10), 0.8), "z_final": torch.full((1, 10), 0.5), "z_depth": torch.full((1, 10), 0.886)},
        {"reward": 0.0, "baseline": torch.full((1, 10), 0.2), "z_final": torch.full((1, 10), -0.5), "z_depth": torch.full((1, 10), -0.886)},
    ]
    diag = compute_rich_critic_diagnostics(rollouts)
    assert abs(diag["critic/bias_tok"]) < 1e-6
    assert abs(diag["critic/brier_tok"] - 0.04) < 1e-6
    assert diag["critic/ev_uncentered"] > 0.8
    assert diag["critic/delta_brier_depth"] > 0.0  # depth improved Brier


def test_logit_sum_ridge_learns_separable_signal() -> None:
    torch.manual_seed(42)
    ridge = LogitSumLinearRidge(num_layers=2, hidden_size=4, lambdas=(1e-3, 1e-2, 1e-1), replay_steps=4, lbfgs_iters=25, device="cpu")
    true_w = torch.randn(2, 1, 4)
    for step in range(4):
        # Shared trajectory signal + small per-token variation (n/p = 16 per step)
        latent = torch.randn(128, 2, 1, 4)
        x = latent + 0.15 * torch.randn(128, 2, 4, 4)
        scores = (latent * true_w.unsqueeze(0)).sum(dim=(1, 2, 3))
        rewards = (scores > 0).float().tolist()
        lengths = [100] * 128
        if step == 3:
            preds = ridge.predict_selected(x).mean(dim=1)
            acc = ((preds > 0.5).float() == torch.tensor(rewards)).float().mean().item()
            assert acc >= 0.85, f"Expected Ridge probe to learn separable signal, got acc={acc:.2f}"
        ridge.observe_and_fit(x, rewards, lengths)

    # Also verify StreamingRidgeTap matches ridge.predict_selected on exact pre-action positions
    backbone = _DummyBackbone(num_layers=2, d=4)
    x_in = torch.randn(1, 14, 4)
    with StreamingRidgeTap(backbone, ridge, rms_eps=1e-6, subsample_k=4, token_chunk=3) as rtap:
        rtap.prepare(start=5, length=8)
        backbone(x_in)
        base_full, sub_k = rtap.pop_result()
    assert base_full is not None and base_full.shape == (1, 8)
    assert sub_k.shape == (2, 4, 4)
    k_idx = [1, 3, 5, 7]
    ref_k = ridge.predict_selected(sub_k.unsqueeze(0))
    # sub_k is stored in BF16 while streaming uses FP32, so allow ~1e-2 BF16 rounding tolerance
    assert torch.allclose(base_full[:, k_idx], ref_k, atol=1e-2), f"Mismatch: {base_full[:, k_idx]} vs {ref_k}"


def test_compile_all_scripts_and_notebook() -> None:
    for rel in (
        "modal_exp/slurm/paths.py",
        "modal_exp/slurm/critic_heads.py",
        "modal_exp/slurm/train_dapo_local.py",
        "modal_exp/slurm/train_guru_local.py",
        "modal_exp/slurm/eval_dapo_local.py",
        "modal_exp/slurm/eval_unified_16k_local.py",
        "modal_exp/slurm/bench_critics_offline.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)
    nb = json.loads((REPO_ROOT / "modal_exp/colab/run_residual_mcpo.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) == 6


if __name__ == "__main__":
    test_streaming_tap_matches_raw_prenorm_and_slices_pre_action()
    test_residual_mcpo_param_counts_recovery_and_split_lr()
    test_patched_mean_mcpo_and_diagnostics()
    test_logit_sum_ridge_learns_separable_signal()
    test_compile_all_scripts_and_notebook()
    print("ALL UNIT TESTS PASSED!")
