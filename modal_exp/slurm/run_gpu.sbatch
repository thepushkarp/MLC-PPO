#!/bin/bash
# Generic Slurm GPU runner for MLC-PPO training/eval inside mlcppo-b200-vllm0171.sqsh.
# Always submit via `swb backlog`, e.g.:
#   swb backlog --requeue --signal=B:USR1@120 --time=06:00:00 \
#     -J <name> -o /scratch/pushkar/mlc-ppo/logs/<name>-%j.out \
#     modal_exp/slurm/run_gpu.sbatch modal_exp/slurm/train_dapo_local.py --critic mean_mcpo ...
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --time=06:00:00

set -euo pipefail

unset CURL_CA_BUNDLE SSL_CERT_FILE REQUESTS_CA_BUNDLE GIT_SSL_CAINFO
unset LD_LIBRARY_PATH LIBRARY_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CC CXX PKG_CONFIG_PATH
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <python_script> [args...]" >&2
  exit 2
fi

IMG="/scratch/pushkar/mlc-ppo/images/mlcppo-b200-vllm0171.sqsh"
REPO="/scratch/pushkar/code/MLC-PPO"
DATA_ROOT="/scratch/pushkar/mlc-ppo"

export XDG_DATA_HOME="/tmp/${USER}/enroot-run"
export XDG_CACHE_HOME="/tmp/${USER}/enroot-cache"
mkdir -p "$XDG_DATA_HOME" "$XDG_CACHE_HOME" "/tmp/${USER}/home_${SLURM_JOB_ID}" "${DATA_ROOT}/logs" "${DATA_ROOT}/cache/flashinfer/cubins"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} | Restart: ${SLURM_RESTART_COUNT:-0} ==="
echo "=== Command: python $* ==="
df -h /tmp | tail -1
FREE_KB=$(df -k /tmp | awk 'NR==2 {print $4}')
if [[ "${FREE_KB:-0}" -lt 52428800 ]]; then
  echo "ERROR: /tmp has less than 50G free (${FREE_KB} KB)" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || echo "No GPU allocated"

# Forward SIGUSR1/SIGTERM to srun child so Python saves `latest` cleanly on preemption
SRUN_PID=""
forward_sig() {
  local sig="$1"
  echo "[run_gpu.sbatch] Caught ${sig}; forwarding to srun pid ${SRUN_PID}" >&2
  if [[ -n "$SRUN_PID" ]]; then
    kill "-${sig}" "$SRUN_PID" 2>/dev/null || true
  fi
}
trap 'forward_sig USR1' USR1
trap 'forward_sig TERM' TERM

srun \
  --container-image="$IMG" \
  --container-mounts="/scratch:/scratch" \
  --container-workdir="$REPO" \
  env -u LD_LIBRARY_PATH -u LIBRARY_PATH -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u CC -u CXX \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin" \
    CUDA_HOME="/usr/local/cuda" \
    HOME="/tmp/${USER}/home_${SLURM_JOB_ID}" \
    PYTHONPATH="${REPO}:/opt/poise/src:/opt/lcb" \
    MLC_PPO_DATA_ROOT="${DATA_ROOT}" \
    POISE_OPT_DIR="/opt/poise" \
    LCB_OPT_DIR="/opt/lcb" \
    HF_HOME="/tmp/${USER}/hf_cache_${SLURM_JOB_ID}" \
    FLASHINFER_CUBIN_DIR="${DATA_ROOT}/cache/flashinfer/cubins" \
    HF_HUB_OFFLINE="1" \
    WANDB_MODE="disabled" \
    TOKENIZERS_PARALLELISM="false" \
    VLLM_NO_USAGE_STATS="1" \
    VLLM_WORKER_MULTIPROC_METHOD="spawn" \
    PYTORCH_ALLOC_CONF="expandable_segments:True" \
    /opt/venv/bin/python -u "$@" &

SRUN_PID=$!
set +e
wait "$SRUN_PID"
RC=$?
set -e

if [[ $RC -eq 75 ]]; then
  echo "[run_gpu.sbatch] Clean preemption checkpoint saved (rc=75); requeuing job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}" || true
  exit 0
fi

exit "$RC"
