"""Self-sufficient server-side Modal H100 pipeline for `residual_mcpo` (Stages 0 -> 1 -> 2).

Designed for fully unattended overnight execution (`modal run --detach modal_exp/modal_residual_pipeline.py`):
  - Laptop can be closed immediately after launch; `orchestrate_all` runs on a $0.05/hr Modal CPU
    container and coordinates everything server-side:
      0. CPU `prep_assets` (`$0.05/hr`) -> populates `/vol` (`mlc-ppo-guru`) with pinned models & datasets.
      1. Stage 0 (1x H100, ~15 min, ~$1.25): runs `test_critic_heads.py` + `bench_critics_offline.py`
         on `smollm3_3b` DAPO, verifies gates (`|bias_tok| < 0.12`, `ev_late > 0`), and picks best
         1-band `residual_mcpo` LR among `(1e-4/1e-5, 3e-4/3e-5, 1e-3/1e-4)`.
      2. Stage 1 (4x parallel H100s, ~5-6h wall-clock, ~$78-$94):
           - run1_smollm3_dapo_residual  (1-band `residual_mcpo` + `mature_eval`)
           - run2_smollm3_dapo_patched   (`mean_mcpo_patched` bug-fix control + `mature_eval`)
           - run3_olmo3_dapo_residual    (1-band `residual_mcpo` + `mature_eval`)
           - run4_olmo3_guru_residual    (1-band `residual_mcpo` + `unified_16k`)
         Verifies both DAPO collapses recovered (`SmolLM3 >= 43.80` vs old `43.70`, `OLMo3 >= 33.30`
         vs old `33.14`) before spawning Stage 2.
      3. Stage 2 (3x parallel H100s, ~4-5h wall-clock, ~$48-$57):
           - run5_qwen3_dapo_residual    (1-band `residual_mcpo` + `mature_eval`)
           - run6_qwen3_guru_residual    (1-band `residual_mcpo` + `unified_16k`)
           - run7_smollm3_guru_residual  (1-band `residual_mcpo` + `unified_16k`)
      4. After EVERY finished run, commits `/vol` and uploads clean LoRA adapters (`tok_1M`, `tok_5M`,
         `final` — excluding `train_state.pt`), `metrics.jsonl`, `run_config.json`, `train_summary.json`,
         and eval summaries to `thepushkarp/MLC-PPO-DAPO-GURU-checkpoints`.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import modal

from modal_exp.common import POISE_REPO_REV, POISE_REPO_URL, VOLUME_NAME

REPO_ROOT = Path(__file__).resolve().parents[1]
HF_ARCHIVE_REPO = "thepushkarp/MLC-PPO-DAPO-GURU-checkpoints"

VARIANT_MAP = {
    "qwen3_4b": "qwen3-4b-thinking",
    "smollm3_3b": "smollm3-3b-thinking",
    "olmo3_7b": "olmo3-7b-thinking",
}
DATASET_MAP = {
    "dapo": "dapo-math-17k",
    "guru": "guru",
}

app = modal.App("mlc-ppo-residual-mcpo")
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

# 1. Unified H100 image (exact Slurm/Modal parity: CUDA 12.8 + vLLM 0.17.1 + exact verifiers + POISE + LCB)
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "build-essential", "util-linux")
    .run_commands(
        f"git clone {POISE_REPO_URL} /opt/poise && git -C /opt/poise checkout {POISE_REPO_REV}",
        "git clone --depth 1 https://github.com/LiveCodeBench/LiveCodeBench.git /opt/lcb",
        "pip install --no-cache-dir vllm==0.17.1",
        "pip install --no-cache-dir "
        "'transformers>=4.56.0,<5.0.0' 'peft>=0.14.0' 'accelerate>=1.2.0' 'scikit-learn>=1.5.0' 'joblib>=1.4.0' "
        "'huggingface-hub>=0.29.0,<1.0.0' 'datasets>=3.0.0' 'pyarrow>=18.0.0' "
        "'sympy>=1.13' 'math-verify==0.9.0' 'latex2sympy2-extended==1.11.0' "
        "'antlr4-python3-runtime==4.13.2' 'pydantic>=2.0' 'requests>=2.31' 'tqdm>=4.66'",
        "python3 -c \"import vllm, transformers, peft, math_verify; assert transformers.__version__.startswith('4.'), transformers.__version__; print('GPU IMAGE VERIFIED:', vllm.__version__, transformers.__version__)\"",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .add_local_file(str(REPO_ROOT / "mlcppo.py"), remote_path="/opt/repo/mlcppo.py", copy=True)
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/repo/guru_experiment", copy=True)
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "MLC_PPO_DATA_ROOT": "/vol",
        "POISE_OPT_DIR": "/opt/poise",
        "LCB_OPT_DIR": "/opt/lcb",
        "PYTHONPATH": "/opt/repo:/opt/poise/src:/opt/lcb",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    })
)

# 2. Cheap CPU image ($0.05/hr) for dataset/model prep and server-side overnight orchestration
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0.0",
        "huggingface-hub>=0.29.0",
        "pyarrow>=18.0.0",
        "math-verify==0.9.0",
        "latex2sympy2-extended==1.11.0",
        "antlr4-python3-runtime==4.13.2",
        "sympy>=1.13",
        "tqdm>=4.66",
    )
    .add_local_dir(str(REPO_ROOT / "modal_exp"), remote_path="/opt/repo/modal_exp", copy=True)
    .add_local_dir(str(REPO_ROOT / "guru_experiment"), remote_path="/opt/repo/guru_experiment", copy=True)
    .env({
        "MLC_PPO_DATA_ROOT": "/vol",
        "PYTHONPATH": "/opt/repo",
    })
)


def _extract_eval_headline(dataset: str, eval_label: str) -> dict[str, Any]:
    """Read locked 16k eval summary from `/vol/evals` and compute Ext. Avg @1 and In-Dom @1."""
    evals_root = Path("/vol/evals")
    if dataset == "dapo":
        sfile = evals_root / "dapo_17k" / eval_label / "mature_eval" / "summary.json"
        if not sfile.is_file():
            return {"found": False, "summary_path": str(sfile)}
        data = json.loads(sfile.read_text())
        b = data.get("benchmarks", {})
        ood_keys = ["olympiad_math", "aime24", "aime25", "aime26", "gpqa_diamond"]
        ood_vals = [float(b[k]["acc"]) for k in ood_keys if k in b]
        in_dom = float(b["dapo_val"]["acc"]) if "dapo_val" in b else None
        ext_avg = round(sum(ood_vals) / len(ood_vals), 2) if len(ood_vals) == len(ood_keys) else None
        return {
            "found": True,
            "summary_path": str(sfile),
            "in_dom_at1": round(in_dom, 2) if in_dom is not None else None,
            "ext_avg_at1": ext_avg,
            "per_bench": {k: {"acc": v.get("acc"), "pass_at_k": v.get("pass_at_k"), "errors": v.get("errors")} for k, v in b.items()},
        }
    else:
        u_dir = evals_root / "unified_16k" / eval_label
        ood_keys = ["olympiad_math", "aime_24", "aime_25", "aime_26", "lcb_v6", "gpqa_diamond"]
        per_bench: dict[str, Any] = {}
        for k in ["guru_193_s4", *ood_keys]:
            sf = u_dir / k / "summary.json"
            if sf.is_file():
                per_bench[k] = json.loads(sf.read_text())
        ood_vals = [float(per_bench[k]["avg_at_k_exact"]) for k in ood_keys if k in per_bench]
        in_dom = float(per_bench["guru_193_s4"]["avg_at_k_exact"]) if "guru_193_s4" in per_bench else None
        ext_avg = round(sum(ood_vals) / len(ood_vals), 2) if len(ood_vals) == len(ood_keys) else None
        return {
            "found": len(per_bench) > 0,
            "summary_path": str(u_dir),
            "in_dom_at1": round(in_dom, 2) if in_dom is not None else None,
            "ext_avg_at1": ext_avg,
            "per_bench": {
                k: {
                    "avg_at_k_exact": v.get("avg_at_k_exact"),
                    "pass_at_k": v.get("pass_at_k"),
                    "mean_tokens": v.get("mean_tokens"),
                    "truncation_rate": v.get("truncation_rate"),
                    "loop_rate": v.get("loop_rate"),
                    "errors": v.get("errors"),
                }
                for k, v in per_bench.items()
            },
        }


def _upload_run_artifacts_to_hf(
    run_name: str,
    dataset: str,
    model_key: str,
    critic: str,
    seed: int,
    eval_label: str,
) -> bool:
    """Upload clean LoRA adapters (no train_state.pt) + metrics + eval summaries to private HF repo."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if not token:
        print(f"[hf-upload] No HF_TOKEN in environment; skipping HF upload for {run_name}", flush=True)
        return False
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    ds_slug = DATASET_MAP[dataset]
    var_slug = VARIANT_MAP[model_key]
    hf_ckpt_base = f"checkpoints/{ds_slug}/{var_slug}/{critic}_bs32_s{seed}"
    run_dir = Path("/vol/runs") / run_name

    for milestone in ("tok_1M", "tok_5M", "final"):
        mdir = run_dir / milestone
        if (mdir / "adapter_config.json").is_file():
            api.upload_folder(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                folder_path=str(mdir),
                path_in_repo=f"{hf_ckpt_base}/{milestone}",
                ignore_patterns=["train_state.pt", "*.tmp", ".DS_Store", "README.md"],
            )

    for fname in ("run_config.json", "metrics.jsonl", "train_summary.json"):
        fpath = run_dir / fname
        if fpath.is_file():
            api.upload_file(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                path_or_fileobj=str(fpath),
                path_in_repo=f"{hf_ckpt_base}/{fname}",
            )

    # Upload eval summary JSONs (lightweight, canonical layout)
    if dataset == "dapo":
        eval_dir = Path("/vol/evals/dapo_17k") / eval_label / "mature_eval"
        if eval_dir.is_dir():
            api.upload_folder(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                folder_path=str(eval_dir),
                path_in_repo=f"evals/{ds_slug}/{var_slug}/{critic}_bs32_s{seed}/mature_eval",
                allow_patterns=["*.json"],
            )
    else:
        eval_dir = Path("/vol/evals/unified_16k") / eval_label
        if eval_dir.is_dir():
            api.upload_folder(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                folder_path=str(eval_dir),
                path_in_repo=f"evals/{ds_slug}/{var_slug}/{critic}_bs32_s{seed}/unified_16k",
                allow_patterns=["*/summary.json", "*.json"],
            )

    print(f"[hf-upload] Uploaded {run_name} -> {HF_ARCHIVE_REPO}/{hf_ckpt_base}", flush=True)
    return True


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/vol": vol},
)
def prep_assets(models: str = "all") -> dict[str, Any]:
    """Download all pinned models & datasets into `/vol` on a cheap CPU container ($0.05/hr)."""
    vol.reload()
    t0 = time.monotonic()
    cmd = ["python3", "/opt/repo/modal_exp/slurm/prep_all.py", "--models", models]
    print(f"[prep_assets] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd="/opt/repo")
    vol.commit()
    summary_path = Path("/vol/prep_summary.json")
    out = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    print(f"[prep_assets] Done in {time.monotonic() - t0:.1f}s", flush=True)
    return out


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=8,
    memory=49152,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def run_stage0_offline(model_key: str = "smollm3_3b", num_steps: int = 24, seed: int = 42) -> dict[str, Any]:
    """Stage 0 (1x H100, ~15 min, ~$1.25): run 5 PyTorch unit tests + offline prequential benchmark."""
    vol.reload()
    t0 = time.monotonic()

    print("[stage0] Running PyTorch unit tests (test_critic_heads.py)...", flush=True)
    subprocess.run(["python3", "/opt/repo/modal_exp/slurm/test_critic_heads.py"], check=True, cwd="/opt/repo")

    out_path = Path("/vol/evals/stage0_offline") / f"{model_key}_dapo_s{seed}.json"
    if not out_path.is_file():
        cmd = [
            "python3",
            "/opt/repo/modal_exp/slurm/bench_critics_offline.py",
            "--model", model_key,
            "--num-steps", str(num_steps),
            "--batch-size", "32",
            "--mini-batch-size", "8",
            "--vllm-gpu-mem-util", "0.85",
            "--vllm-max-num-seqs", "64",
            "--seed", str(seed),
        ]
        print(f"[stage0] Running: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True, cwd="/opt/repo")
        vol.commit()
    else:
        print(f"[stage0] Reusing cached summary {out_path}", flush=True)

    summary = json.loads(out_path.read_text())
    summary["elapsed_s"] = round(time.monotonic() - t0, 1)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_file(
            repo_id=HF_ARCHIVE_REPO,
            repo_type="model",
            path_or_fileobj=str(out_path),
            path_in_repo=f"evals/residual_mcpo_campaign/stage0_{model_key}_dapo_s{seed}.json",
        )
    return summary


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=12,
    memory=229376,
    timeout=36000,  # 10 hours max per single H100 run + eval
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def run_rl_and_eval(
    preset: str,
    model_key: str,
    dataset: str,
    critic: str,
    mlp_lr: float,
    depth_lr: float,
    vllm_util: float,
    vllm_seqs: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one 10M-token RL training job + its locked 16k eval on 1x H100, commit `/vol`, upload to HF."""
    vol.reload()
    if critic == "logit_sum_ridge":
        subprocess.run(["python3", "/opt/repo/modal_exp/slurm/test_critic_heads.py"], check=True, cwd="/opt/repo")
    t0 = time.monotonic()
    run_name = f"{dataset}_{model_key}_{critic}_bs32_s{seed}"
    eval_label = f"{run_name}_final"

    train_script = (
        "/opt/repo/modal_exp/slurm/train_dapo_local.py"
        if dataset == "dapo"
        else "/opt/repo/modal_exp/slurm/train_guru_local.py"
    )
    train_cmd = [
        "python3", train_script,
        "--run-name", run_name,
        "--model", model_key,
        "--critic", critic,
        "--token-budget", "10000000",
        "--batch-size", "32",
        "--mini-batch-size", "8",
        "--critic-mlp-lr", str(mlp_lr),
        "--critic-depth-lr", str(depth_lr),
        "--vllm-gpu-mem-util", str(vllm_util),
        "--vllm-max-num-seqs", str(vllm_seqs),
        "--seed", str(seed),
    ]
    print(f"[{preset}] TRAIN: {' '.join(train_cmd)}", flush=True)
    proc = subprocess.run(train_cmd, cwd="/opt/repo")
    vol.commit()
    if proc.returncode == 75:
        raise RuntimeError(f"[{preset}] Preempted cleanly after saving latest checkpoint; triggering retry.")
    if proc.returncode != 0:
        raise RuntimeError(f"[{preset}] Training failed with exit code {proc.returncode}")

    t_eval = time.monotonic()
    if dataset == "dapo":
        eval_cmd = [
            "python3", "/opt/repo/modal_exp/slurm/eval_dapo_local.py",
            "--model", model_key,
            "--label", eval_label,
            "--adapter-rel-path", f"runs/{run_name}/final",
            "--suite", "mature_eval",
        ]
    else:
        eval_cmd = [
            "python3", "/opt/repo/modal_exp/slurm/eval_unified_16k_local.py",
            "--model", model_key,
            "--method", eval_label,
            "--adapter-rel-path", f"runs/{run_name}/final",
            "--mode", "all",
        ]
    print(f"[{preset}] EVAL: {' '.join(eval_cmd)}", flush=True)
    subprocess.run(eval_cmd, check=True, cwd="/opt/repo")
    vol.commit()

    eval_info = _extract_eval_headline(dataset, eval_label)
    hf_ok = False
    try:
        hf_ok = _upload_run_artifacts_to_hf(run_name, dataset, model_key, critic, seed, eval_label)
    except Exception as exc:
        print(f"[{preset}] WARNING: HF upload failed (artifacts safe in Modal Volume /vol): {exc}", flush=True)

    res = {
        "preset": preset,
        "run_name": run_name,
        "model_key": model_key,
        "dataset": dataset,
        "critic": critic,
        "mlp_lr": mlp_lr,
        "depth_lr": depth_lr,
        "seed": seed,
        "status": "OK",
        "train_hrs": round((t_eval - t0) / 3600.0, 2),
        "eval_hrs": round((time.monotonic() - t_eval) / 3600.0, 2),
        "total_hrs": round((time.monotonic() - t0) / 3600.0, 2),
        "hf_uploaded": hf_ok,
        **eval_info,
    }
    print(f"[{preset}] COMPLETE: ext_avg@1={res.get('ext_avg_at1')} in_dom@1={res.get('in_dom_at1')} ({res['total_hrs']}h)", flush=True)
    return res


def _select_best_1band_lr(stage0_summary: dict[str, Any]) -> tuple[bool, float, float, str]:
    """Verify Stage 0 gates and pick best 1-band `residual_mcpo` LR (preferring 3e-4/3e-5 on near-ties)."""
    methods = stage0_summary.get("methods", {})
    lr_map = {
        "res1_1e-4": (1e-4, 1e-5),
        "res1_3e-4": (3e-4, 3e-5),
        "res1_1e-3": (1e-3, 1e-4),
    }
    valid: list[tuple[str, float, float, float]] = []  # (name, brier, abs_bias, ev_late)
    for name in lr_map:
        m = methods.get(name)
        if not m:
            continue
        brier = float(m.get("brier_tok", float("nan")))
        abias = float(m.get("abs_bias_tok", float("nan")))
        ev_l = float(m.get("ev_late", float("nan")))
        if all(math.isfinite(x) for x in (brier, abias, ev_l)) and abias < 0.12 and ev_l > 0.0:
            valid.append((name, brier, abias, ev_l))

    if not valid:
        return False, 3e-4, 3e-5, f"Stage 0 gate FAILED: no 1-band LR passed (abs_bias < 0.12 & ev_late > 0). Methods={methods}"

    best_name, best_brier, best_bias, best_ev = min(valid, key=lambda t: t[1])
    # Prefer canonical default (3e-4 / 3e-5) if within 0.002 Brier of the winner
    for name, brier, abias, ev_l in valid:
        if name == "res1_3e-4" and (brier - best_brier) <= 0.002:
            best_name, best_brier, best_bias, best_ev = name, brier, abias, ev_l
            break
    mlp_lr, depth_lr = lr_map[best_name]
    reason = f"Selected {best_name} (mlp_lr={mlp_lr}, depth_lr={depth_lr}; Brier={best_brier:.4f}, |Bias|={best_bias:.4f}, EV_late={best_ev:+.3f})"
    return True, mlp_lr, depth_lr, reason


def _save_and_push_campaign_report(report: dict[str, Any]) -> None:
    out_dir = Path("/vol/evals/residual_mcpo_campaign")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "CAMPAIGN_SUMMARY.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    vol.commit()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                path_or_fileobj=str(out_file),
                path_in_repo="evals/residual_mcpo_campaign/CAMPAIGN_SUMMARY.json",
            )
        except Exception as exc:
            print(f"[campaign] WARNING: could not upload CAMPAIGN_SUMMARY.json to HF: {exc}", flush=True)


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=54000,  # 15 hours server-side orchestration
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def orchestrate_all(
    include_patched_control: bool = True,
    skip_stage0: bool = False,
    skip_stage2: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fully self-sufficient server-side orchestrator: CPU prep -> Stage 0 -> Stage 1 -> Stage 2."""
    t_start = time.monotonic()
    report: dict[str, Any] = {
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "stage0": None,
        "stage1": {},
        "stage2": {},
        "gates": {},
        "status": "RUNNING",
    }

    # 0. Cheap CPU asset prep
    print("=== [0/3] CPU ASSET PREP (models=all, datasets=all) ===", flush=True)
    prep_assets.remote("all")

    # 1. Stage 0 offline tournament + automatic LR selection & gate
    mlp_lr, depth_lr = 3e-4, 3e-5
    if not skip_stage0:
        print("=== [1/3] STAGE 0 OFFLINE TOURNAMENT (1x H100, ~15m) ===", flush=True)
        s0 = run_stage0_offline.remote("smollm3_3b", 24, seed)
        report["stage0"] = s0
        passed_s0, mlp_lr, depth_lr, s0_msg = _select_best_1band_lr(s0)
        report["gates"]["stage0"] = {"passed": passed_s0, "mlp_lr": mlp_lr, "depth_lr": depth_lr, "reason": s0_msg}
        print(f"[GATE 0] passed={passed_s0} | {s0_msg}", flush=True)
        _save_and_push_campaign_report(report)
        if not passed_s0:
            report["status"] = "STOPPED_AT_STAGE0_GATE"
            report["total_hrs"] = round((time.monotonic() - t_start) / 3600.0, 2)
            _save_and_push_campaign_report(report)
            return report

    # 2. Stage 1 — 4 parallel H100s
    print(f"=== [2/3] STAGE 1 CORE VALIDATION (parallel H100s, mlp_lr={mlp_lr}, depth_lr={depth_lr}) ===", flush=True)
    stage1_jobs = [
        ("run1_smollm3_dapo_residual", "smollm3_3b", "dapo", "residual_mcpo", mlp_lr, depth_lr, 0.45, 32),
        ("run3_olmo3_dapo_residual",   "olmo3_7b",   "dapo", "residual_mcpo", mlp_lr, depth_lr, 0.40, 16),
        ("run4_olmo3_guru_residual",   "olmo3_7b",   "guru", "residual_mcpo", mlp_lr, depth_lr, 0.40, 16),
    ]
    if include_patched_control:
        stage1_jobs.insert(
            1,
            ("run2_smollm3_dapo_patched", "smollm3_3b", "dapo", "mean_mcpo_patched", mlp_lr, depth_lr, 0.45, 32),
        )

    s1_handles = [
        (job[0], run_rl_and_eval.spawn(*job, seed))
        for job in stage1_jobs
    ]
    for preset, handle in s1_handles:
        try:
            report["stage1"][preset] = handle.get()
        except Exception as exc:
            traceback.print_exc()
            report["stage1"][preset] = {"preset": preset, "status": f"FAILED: {exc}"}

    # Stage 1 -> Stage 2 gate: both DAPO collapses strictly beat old mean_mcpo (43.70 & 33.14)
    r1 = report["stage1"].get("run1_smollm3_dapo_residual", {})
    r3 = report["stage1"].get("run3_olmo3_dapo_residual", {})
    r1_ext = r1.get("ext_avg_at1")
    r3_ext = r3.get("ext_avg_at1")
    passed_s1 = (
        r1.get("status") == "OK"
        and r3.get("status") == "OK"
        and r1_ext is not None and float(r1_ext) >= 43.80
        and r3_ext is not None and float(r3_ext) >= 33.30
    )
    s1_msg = f"SmolLM3 DAPO ext_avg={r1_ext} (gate>=43.80, old=43.70) | OLMo3 DAPO ext_avg={r3_ext} (gate>=33.30, old=33.14)"
    report["gates"]["stage1"] = {"passed": passed_s1, "reason": s1_msg}
    print(f"[GATE 1] passed={passed_s1} | {s1_msg}", flush=True)
    _save_and_push_campaign_report(report)

    if skip_stage2 or not passed_s1:
        report["status"] = "DONE_STAGE1_ONLY" if skip_stage2 else "STOPPED_AT_STAGE1_GATE"
        report["total_hrs"] = round((time.monotonic() - t_start) / 3600.0, 2)
        _save_and_push_campaign_report(report)
        return report

    # 3. Stage 2 — 3 parallel H100s to complete full 6/6 matrix
    print("=== [3/3] STAGE 2 COMPLETE 6/6 MATRIX (3 parallel H100s) ===", flush=True)
    stage2_jobs = [
        ("run5_qwen3_dapo_residual",   "qwen3_4b",   "dapo", "residual_mcpo", mlp_lr, depth_lr, 0.45, 32),
        ("run6_qwen3_guru_residual",   "qwen3_4b",   "guru", "residual_mcpo", mlp_lr, depth_lr, 0.45, 32),
        ("run7_smollm3_guru_residual", "smollm3_3b", "guru", "residual_mcpo", mlp_lr, depth_lr, 0.45, 32),
    ]
    s2_handles = [
        (job[0], run_rl_and_eval.spawn(*job, seed))
        for job in stage2_jobs
    ]
    for preset, handle in s2_handles:
        try:
            report["stage2"][preset] = handle.get()
        except Exception as exc:
            traceback.print_exc()
            report["stage2"][preset] = {"preset": preset, "status": f"FAILED: {exc}"}

    report["status"] = "COMPLETE_ALL_STAGES"
    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    report["total_hrs"] = round((time.monotonic() - t_start) / 3600.0, 2)
    _save_and_push_campaign_report(report)
    print(f"=== CAMPAIGN COMPLETE in {report['total_hrs']} hrs ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=54000,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def orchestrate_olmo_and_ridge(
    mlp_lr: float = 3e-4,
    depth_lr: float = 3e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """Repair OLMo-3-7B shards on CPU, then run OLMo3 (DAPO+GURU) residual + SmolLM3 DAPO logit_sum_ridge."""
    t_start = time.monotonic()
    print("=== [1/2] CPU MODEL INTEGRITY REPAIR (olmo3_7b) ===", flush=True)
    prep_assets.remote("olmo3_7b")

    jobs = [
        ("run3_olmo3_dapo_residual",   "olmo3_7b",   "dapo", "residual_mcpo",   mlp_lr, depth_lr, 0.40, 16),
        ("run4_olmo3_guru_residual",   "olmo3_7b",   "guru", "residual_mcpo",   mlp_lr, depth_lr, 0.40, 16),
        ("run1b_smollm3_dapo_ridge",   "smollm3_3b", "dapo", "logit_sum_ridge", mlp_lr, depth_lr, 0.45, 32),
    ]
    print("=== [2/2] LAUNCHING 3 PARALLEL H100s (OLMo3 DAPO/GURU residual + SmolLM3 DAPO logit_sum_ridge) ===", flush=True)
    handles = [(j[0], run_rl_and_eval.spawn(*j, seed)) for j in jobs]
    results: dict[str, Any] = {}
    for preset, h in handles:
        try:
            results[preset] = h.get()
        except Exception as exc:
            traceback.print_exc()
            results[preset] = {"preset": preset, "status": f"FAILED: {exc}"}

    out = {
        "campaign": "olmo_and_ridge",
        "seed": seed,
        "total_hrs": round((time.monotonic() - t_start) / 3600.0, 2),
        "results": results,
    }
    out_dir = Path("/vol/evals/residual_mcpo_campaign")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "OLMO_AND_RIDGE_SUMMARY.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                path_or_fileobj=str(out_file),
                path_in_repo="evals/residual_mcpo_campaign/OLMO_AND_RIDGE_SUMMARY.json",
            )
        except Exception as exc:
            print(f"[olmo_and_ridge] HF upload warning: {exc}", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=36000,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def orchestrate_qwen_dapo_head2head(
    mlp_lr: float = 3e-4,
    depth_lr: float = 3e-5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Qwen3-4B DAPO head-to-head: residual_mcpo vs logit_sum_ridge on 2 parallel H100s."""
    t_start = time.monotonic()
    jobs = [
        ("run5_qwen3_dapo_residual", "qwen3_4b", "dapo", "residual_mcpo",   mlp_lr, depth_lr, 0.45, 32),
        ("run5b_qwen3_dapo_ridge",   "qwen3_4b", "dapo", "logit_sum_ridge", mlp_lr, depth_lr, 0.45, 32),
    ]
    print("=== LAUNCHING 2 PARALLEL H100s: Qwen3-4B DAPO (residual_mcpo vs logit_sum_ridge) ===", flush=True)
    handles = [(j[0], run_rl_and_eval.spawn(*j, seed)) for j in jobs]
    results: dict[str, Any] = {}
    for preset, h in handles:
        try:
            results[preset] = h.get()
        except Exception as exc:
            traceback.print_exc()
            results[preset] = {"preset": preset, "status": f"FAILED: {exc}"}

    out = {
        "campaign": "qwen_dapo_head2head",
        "seed": seed,
        "total_hrs": round((time.monotonic() - t_start) / 3600.0, 2),
        "results": results,
    }
    out_dir = Path("/vol/evals/residual_mcpo_campaign")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "QWEN_DAPO_HEAD2HEAD_SUMMARY.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                path_or_fileobj=str(out_file),
                path_in_repo="evals/residual_mcpo_campaign/QWEN_DAPO_HEAD2HEAD_SUMMARY.json",
            )
        except Exception as exc:
            print(f"[qwen_dapo_head2head] HF upload warning: {exc}", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=36000,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def orchestrate_phase2(
    winner: str,
    mlp_lr: float = 3e-4,
    depth_lr: float = 3e-5,
    include_qwen_dapo: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Phase 2 (remaining cells for full 6/6 matrix) with the Phase-1 winning critic."""
    t_start = time.monotonic()
    jobs = [
        (f"p2_olmo3_dapo_{winner}",   "olmo3_7b",   "dapo", winner, mlp_lr, depth_lr, 0.40, 16),
        (f"p2_olmo3_guru_{winner}",   "olmo3_7b",   "guru", winner, mlp_lr, depth_lr, 0.40, 16),
        (f"p2_qwen3_guru_{winner}",   "qwen3_4b",   "guru", winner, mlp_lr, depth_lr, 0.45, 32),
        (f"p2_smollm3_guru_{winner}", "smollm3_3b", "guru", winner, mlp_lr, depth_lr, 0.45, 32),
    ]
    if include_qwen_dapo:
        jobs.append((f"p2_qwen3_dapo_{winner}", "qwen3_4b", "dapo", winner, mlp_lr, depth_lr, 0.45, 32))
    print(f"=== PHASE 2: LAUNCHING {len(jobs)} PARALLEL H100s FOR WINNER={winner!r} ===", flush=True)
    handles = [(j[0], run_rl_and_eval.spawn(*j, seed)) for j in jobs]
    results: dict[str, Any] = {}
    for preset, h in handles:
        try:
            results[preset] = h.get()
        except Exception as exc:
            traceback.print_exc()
            results[preset] = {"preset": preset, "status": f"FAILED: {exc}"}

    out = {
        "campaign": f"phase2_{winner}",
        "winner": winner,
        "seed": seed,
        "total_hrs": round((time.monotonic() - t_start) / 3600.0, 2),
        "results": results,
    }
    out_dir = Path("/vol/evals/residual_mcpo_campaign")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"PHASE2_{winner.upper()}_SUMMARY.json"
    out_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        try:
            from huggingface_hub import HfApi
            HfApi(token=token).upload_file(
                repo_id=HF_ARCHIVE_REPO,
                repo_type="model",
                path_or_fileobj=str(out_file),
                path_in_repo=f"evals/residual_mcpo_campaign/PHASE2_{winner.upper()}_SUMMARY.json",
            )
        except Exception as exc:
            print(f"[phase2] HF upload warning: {exc}", flush=True)
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def sync_stage1_to_hf(seed: int = 42) -> dict[str, Any]:
    """Cheap CPU-only sync (~$0.01) of Stage-1 runs (`mean_mcpo_patched` + `residual_mcpo`) to HF."""
    vol.reload()
    targets = [
        ("smollm3_3b", "dapo", "mean_mcpo_patched"),
        ("smollm3_3b", "dapo", "residual_mcpo"),
        ("qwen3_4b", "dapo", "mean_mcpo_patched"),
        ("qwen3_4b", "dapo", "residual_mcpo"),
    ]
    status: dict[str, Any] = {}
    for model_key, dataset, critic in targets:
        run_name = f"{dataset}_{model_key}_{critic}_bs32_s{seed}"
        eval_label = f"{run_name}_final"
        try:
            ok = _upload_run_artifacts_to_hf(run_name, dataset, model_key, critic, seed, eval_label)
            status[run_name] = "UPLOADED" if ok else "SKIPPED"
            print(f"[hf-sync] {run_name}: {status[run_name]}", flush=True)
        except Exception as exc:
            status[run_name] = f"FAILED: {exc}"
            print(f"[hf-sync] {run_name}: {status[run_name]}", flush=True)
    return status


@app.function(
    image=gpu_image,
    gpu="H100",
    cpu=4,
    memory=32768,
    timeout=7200,  # 2 hours max for single split or resume (~$4.40/hr)
    volumes={"/vol": vol},
)
def run_eval_only(
    model_key: str,
    dataset: str,
    critic: str,
    seed: int = 42,
    benchmarks: str = "",
    trigger_hf_sync: bool = False,
) -> dict[str, Any]:
    """Lean eval-only H100 worker (4 CPU / 32 GiB RAM): runs requested split(s), skips cached ones, commits `/vol`."""
    vol.reload()
    t0 = time.monotonic()
    run_name = f"{dataset}_{model_key}_{critic}_bs32_s{seed}"
    eval_label = f"{run_name}_final"
    if dataset == "dapo":
        eval_cmd = [
            "python3", "/opt/repo/modal_exp/slurm/eval_dapo_local.py",
            "--model", model_key,
            "--label", eval_label,
            "--adapter-rel-path", f"runs/{run_name}/final",
            "--suite", "mature_eval",
        ]
        if benchmarks:
            eval_cmd += ["--benchmarks", benchmarks]
    else:
        eval_cmd = [
            "python3", "/opt/repo/modal_exp/slurm/eval_unified_16k_local.py",
            "--model", model_key,
            "--method", eval_label,
            "--adapter-rel-path", f"runs/{run_name}/final",
            "--mode", "all",
        ]
    print(f"[eval-only {run_name} {benchmarks or 'all'}] CMD: {' '.join(eval_cmd)}", flush=True)
    subprocess.run(eval_cmd, check=True, cwd="/opt/repo")
    vol.commit()
    eval_info = _extract_eval_headline(dataset, eval_label)
    if trigger_hf_sync:
        sync_stage1_to_hf.spawn(seed=seed)
    res = {
        "run_name": run_name,
        "benchmarks": benchmarks or "all",
        "eval_hrs": round((time.monotonic() - t0) / 3600.0, 2),
        **eval_info,
    }
    print(f"[eval-only {run_name} {benchmarks or 'all'}] DONE in {res['eval_hrs']}h", flush=True)
    return res


@app.function(
    image=cpu_image,
    cpu=2,
    memory=4096,
    timeout=10800,
    volumes={"/vol": vol},
    secrets=[hf_secret],
)
def orchestrate_parallel_dapo_eval(
    model_key: str = "qwen3_4b",
    critic: str = "mean_mcpo_patched",
    splits: str = "aime24,aime25,aime26,gpqa_diamond",
    seed: int = 42,
) -> dict[str, Any]:
    """Fan out remaining DAPO mature_eval splits in parallel on lean H100s, assemble summary.json, and sync HF."""
    t0 = time.monotonic()
    split_list = [s.strip() for s in splits.split(",") if s.strip()]
    print(f"[parallel-eval] Launching {len(split_list)} parallel lean H100s for {model_key}/{critic}: {split_list}", flush=True)
    handles = [
        (sp, run_eval_only.spawn(model_key, "dapo", critic, seed=seed, benchmarks=sp, trigger_hf_sync=False))
        for sp in split_list
    ]
    results: dict[str, Any] = {}
    for sp, h in handles:
        results[sp] = h.get()
        print(f"[parallel-eval] Split {sp} finished in {results[sp].get('eval_hrs')}h", flush=True)

    # Reload volume after all workers commit, assemble mature_eval/summary.json on CPU!
    vol.reload()
    run_name = f"dapo_{model_key}_{critic}_bs32_s{seed}"
    eval_label = f"{run_name}_final"
    out_dir = Path("/vol/evals/dapo_17k") / eval_label / "mature_eval"
    expected = ["dapo_val", "olympiad_math", "aime24", "aime25", "aime26", "gpqa_diamond"]
    benchmarks_dict: dict[str, Any] = {}
    for bname in expected:
        bf = out_dir / f"{bname}_summary.json"
        if not bf.is_file():
            raise RuntimeError(f"Missing expected split summary {bf}")
        benchmarks_dict[bname] = json.loads(bf.read_text())
    summary = {
        "label": eval_label,
        "suite": "mature_eval",
        "thinking": True,
        "vllm_version": "0.17.1",
        "benchmarks": benchmarks_dict,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    headline = _extract_eval_headline("dapo", eval_label)
    print(f"[parallel-eval] ASSEMBLED summary.json -> ext_avg@1={headline.get('ext_avg_at1')} in_dom@1={headline.get('in_dom_at1')} (wall={round((time.monotonic()-t0)/60.0, 1)}m)", flush=True)

    hf_status = sync_stage1_to_hf.local(seed=seed)
    return {
        "run_name": run_name,
        "wall_min": round((time.monotonic() - t0) / 60.0, 1),
        "headline": headline,
        "hf_sync": hf_status,
    }


@app.local_entrypoint()
def main(
    mode: str = "all",
    winner: str = "logit_sum_ridge",
    include_qwen_dapo: bool = False,
    include_patched_control: bool = True,
    skip_stage0: bool = False,
    skip_stage2: bool = False,
    seed: int = 42,
) -> None:
    if mode == "eval_qwen_patched_parallel":
        print(f"[modal_residual_pipeline] Launching 4x parallel lean H100s (aime24/25/26 + gpqa) for Qwen3-4B mean_mcpo_patched (seed={seed})...", flush=True)
        call = orchestrate_parallel_dapo_eval.spawn(
            model_key="qwen3_4b", critic="mean_mcpo_patched", splits="aime24,aime25,aime26,gpqa_diamond", seed=seed
        )
        print(f"[modal_residual_pipeline] Detached eval_qwen_patched_parallel spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "eval_qwen_patched":
        print(f"[modal_residual_pipeline] Resuming lean eval-only H100 (4 CPU / 32 GiB) for Qwen3-4B mean_mcpo_patched (seed={seed})...", flush=True)
        call = run_eval_only.spawn("qwen3_4b", "dapo", "mean_mcpo_patched", seed=seed, trigger_hf_sync=True)
        print(f"[modal_residual_pipeline] Detached eval_qwen_patched spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "sync_hf":
        print(f"[modal_residual_pipeline] Launching cheap CPU-only HF sync for all 6 Stage-1 runs (seed={seed})...", flush=True)
        call = sync_stage1_to_hf.spawn(seed=seed)
        print(f"[modal_residual_pipeline] Detached sync_hf spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "qwen_dapo_patched":
        print(f"[modal_residual_pipeline] Launching Qwen3-4B DAPO mean_mcpo_patched (seed={seed})...", flush=True)
        call = run_rl_and_eval.spawn(
            "run5c_qwen3_dapo_patched", "qwen3_4b", "dapo", "mean_mcpo_patched", 3e-4, 3e-5, 0.45, 32, seed
        )
        print(f"[modal_residual_pipeline] Detached qwen_dapo_patched spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "phase2":
        print(f"[modal_residual_pipeline] Launching Phase 2 for winner={winner!r} (include_qwen_dapo={include_qwen_dapo}, seed={seed})...", flush=True)
        call = orchestrate_phase2.spawn(winner=winner, include_qwen_dapo=include_qwen_dapo, seed=seed)
        print(f"[modal_residual_pipeline] Detached phase2 spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "qwen_dapo_head2head":
        print(f"[modal_residual_pipeline] Launching Qwen3-4B DAPO head-to-head: residual_mcpo vs logit_sum_ridge (seed={seed})...", flush=True)
        call = orchestrate_qwen_dapo_head2head.spawn(seed=seed)
        print(f"[modal_residual_pipeline] Detached qwen_dapo_head2head spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "single_ridge":
        print(f"[modal_residual_pipeline] Launching single SmolLM3-3B DAPO logit_sum_ridge run (seed={seed})...", flush=True)
        call = run_rl_and_eval.spawn(
            "run1b_smollm3_dapo_ridge", "smollm3_3b", "dapo", "logit_sum_ridge", 3e-4, 3e-5, 0.45, 32, seed
        )
        print(f"[modal_residual_pipeline] Detached single_ridge spawned! call_id={call.object_id}", flush=True)
        return
    if mode == "olmo_and_ridge":
        print(f"[modal_residual_pipeline] Launching OLMo3 repair + OLMo3 (DAPO/GURU) residual + SmolLM3 DAPO logit_sum_ridge (seed={seed})...", flush=True)
        call = orchestrate_olmo_and_ridge.spawn(seed=seed)
        print(f"[modal_residual_pipeline] Detached orchestrator spawned! call_id={call.object_id}", flush=True)
        return
    print(
        f"[modal_residual_pipeline] Launching self-sufficient server-side pipeline "
        f"(include_patched_control={include_patched_control}, skip_stage0={skip_stage0}, skip_stage2={skip_stage2}, seed={seed})...",
        flush=True,
    )
    call = orchestrate_all.spawn(
        include_patched_control=include_patched_control,
        skip_stage0=skip_stage0,
        skip_stage2=skip_stage2,
        seed=seed,
    )
    print(f"[modal_residual_pipeline] Detached server-side orchestrator spawned! call_id={call.object_id}", flush=True)
