"""Live local dashboard for MLC-PPO Slurm training & 16k evaluation progress."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from modal_exp.slurm.paths import EVALS_DIR, RUNS_DIR

TRAIN_RUNS = [
    ("GURU", "step5_dr_grpo_10m_bs32_s42"),
    ("GURU", "step5_l19_v0_10m_bs32_s42"),
    ("DAPO", "dapo_think_mean_mcpo_10m_bs32_mb8_s42"),
    ("DAPO", "dapo_think_prompt_v0_10m_bs32_mb8_s42"),
    ("DAPO", "dapo_think_batch_loo_10m_bs32_mb8_s42"),
    ("DAPO", "dapo_think_dr_grpo_10m_bs32_mb8_s42"),
    ("DAPO", "dapo_think_final_head_10m_bs32_mb8_s42"),
    ("DAPO", "dapo_think_poise_l19_10m_bs32_mb8_s42"),
]


def main() -> None:
    print("=== SLURM QUEUE (pushkar) ===")
    subprocess.run(["squeue", "-u", "pushkar", "-o", "%.10i %.10P %.10q %.18j %.2t %.10M %.6D %R"], check=False)

    print("\n=== TRAINING PROGRESS (10.0M token budget) ===")
    for ds, rname in TRAIN_RUNS:
        rdir = RUNS_DIR / rname
        mfile = rdir / "metrics.jsonl"
        done = (rdir / "final" / "adapter_config.json").is_file()
        ckpts = [t for t in ("tok_1M", "tok_5M", "final") if (rdir / t / "adapter_config.json").is_file()]
        if mfile.is_file() and mfile.stat().st_size > 0:
            last = json.loads(mfile.read_text().strip().splitlines()[-1])
            tok = last.get("generated_tokens", 0) / 1e6
            step = last.get("step", 0)
            rew = last.get("train/reward", 0.0)
            sync = last.get("sync/vllm_median_abs_dev", last.get("sync/vllm_median_ratio_dev", 0.0))
            err = last.get("verify/error_rate", 0.0)
            state = "DONE" if done else f"s{step:03d}"
            print(f"  [{ds}] {rname:<42} {state:<6} {tok:5.2f}M | rew={rew:.3f} sync={sync:.4f} err={err:.2f} ckpts={ckpts}")
        else:
            print(f"  [{ds}] {rname:<42} {'WAIT':<6}  0.00M | ckpts={ckpts}")

    print("\n=== DAPO EVAL SUMMARIES ===")
    dapo_eval_root = EVALS_DIR / "dapo_17k"
    if dapo_eval_root.is_dir():
        for summ in sorted(dapo_eval_root.glob("*/*/summary.json")):
            data = json.loads(summ.read_text())
            parts = [f"{b}={v['acc']:.1f}%(e={v['errors']})" for b, v in data["benchmarks"].items()]
            print(f"  {data['label']:<48} {data['suite']:<12} | " + " ".join(parts))

    print("\n=== UNIFIED 16K EVAL SUMMARIES ===")
    u16k_root = EVALS_DIR / "unified_16k"
    if u16k_root.is_dir():
        for mdir in sorted(p for p in u16k_root.iterdir() if p.is_dir()):
            parts = []
            for bdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
                sf = bdir / "summary.json"
                if sf.is_file():
                    s = json.loads(sf.read_text())
                    parts.append(f"{bdir.name}={s['avg_at_k_exact']:.1f}%(e={s['errors']})")
            if parts:
                print(f"  {mdir.name:<32} | " + " ".join(parts))


if __name__ == "__main__":
    main()
