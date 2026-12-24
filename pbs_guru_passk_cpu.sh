#!/usr/bin/env bash
#PBS -N guru_pk_cpu
#PBS -q workq
#PBS -l select=1:ncpus=1:mem=2gb
#PBS -l walltime=72:00:00
set -euo pipefail
cd "${PBS_O_WORKDIR:-/scratch/tsa5252/RLVR-MLCPPO}"
export PATH="/opt/pbs/bin:/usr/bin:/bin:${PATH:-}"
export LD_LIBRARY_PATH="/scratch/tsa5252/.conda/envs/grpo_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME=/scratch/tsa5252/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NLTK_DATA=/scratch/tsa5252/.conda/envs/grpo_env/nltk_data
case "${ROLE:?}" in
prepare) MODULE=prepare;;
score) MODULE=score;;
controller) MODULE=controller;;
report) MODULE=report;;
promote) MODULE=promote_scheduler;;
*) exit 2;;
esac
/scratch/tsa5252/.venvs/vllm-pilot/bin/python -m "guru_passk.$MODULE"
