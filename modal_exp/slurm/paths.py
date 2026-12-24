"""Shared local paths, atomic I/O, and Slurm preemption handling."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MLC_PPO_DATA_ROOT", "/scratch/pushkar/mlc-ppo"))

MODELS_DIR = DATA_ROOT / "models"
HF_CACHE_DIR = DATA_ROOT / "hf_cache"
WORK_DIR = DATA_ROOT / "work"
DAPO_DATA_DIR = DATA_ROOT / "dapo_17k_data"
U16K_DATA_DIR = DATA_ROOT / "unified_16k_data"
POISE_DATA_DIR = DATA_ROOT / "poise_eval_data" / "offline_eval"
RUNS_DIR = DATA_ROOT / "runs"
EVALS_DIR = DATA_ROOT / "evals"
LOGS_DIR = DATA_ROOT / "logs"

POISE_OPT_DIR = Path(os.environ.get("POISE_OPT_DIR", "/opt/poise"))
LCB_OPT_DIR = Path(os.environ.get("LCB_OPT_DIR", "/opt/lcb"))


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))


class PreemptionMonitor:
    """Catch Slurm SIGUSR1/SIGTERM so training saves `latest` cleanly before requeue."""

    def __init__(self) -> None:
        self.requested = False
        self.signal_name: str | None = None
        for sig_name in ("SIGUSR1", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                signal.signal(sig, self._handle)

    def _handle(self, signum: int, _frame: Any) -> None:
        self.requested = True
        self.signal_name = signal.Signals(signum).name
        print(
            f"[preempt] Received {self.signal_name}; will checkpoint and exit cleanly after current step.",
            flush=True,
        )
