#!/usr/bin/env bash
#PBS -N guru_pk_gpu
#PBS -q workq
#PBS -l select=1:ncpus=4:mem=16gb:ngpus=1
#PBS -l walltime=72:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:-/scratch/tsa5252/RLVR-MLCPPO}"
export PATH="/opt/pbs/bin:/usr/bin:/bin:${PATH:-}"
export LD_LIBRARY_PATH="/scratch/tsa5252/.conda/envs/grpo_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/scratch/tsa5252/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=/tmp/tsa5252-mlcppo-cache/vllm
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NLTK_DATA=/scratch/tsa5252/.conda/envs/grpo_env/nltk_data
OPTIONS=()
if [[ "${ROLE:-worker}" == pilot ]];then OPTIONS=(--pilot "${FAMILY:?}");fi
if [[ "${ROLE:-worker}" == throughput ]];then
  exec /scratch/tsa5252/.venvs/vllm-pilot/bin/python -m guru_passk.benchmark
fi
if [[ "${ROLE:-worker}" == integration ]];then
  exec /scratch/tsa5252/.venvs/vllm-pilot/bin/python -m guru_passk.rolling_integration
fi
if [[ "${ROLE:-worker}" == backends ]];then
  exec /scratch/tsa5252/.venvs/vllm-pilot/bin/python -m guru_passk.backend_benchmark
fi
if [[ "${ROLE:-worker}" == trace ]];then
  exec /scratch/tsa5252/.venvs/vllm-pilot/bin/python -m guru_passk.trace_replay
fi
/scratch/tsa5252/.venvs/vllm-pilot/bin/python -m guru_passk.generate "${OPTIONS[@]}"
