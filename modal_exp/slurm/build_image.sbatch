#!/bin/bash
# Build reusable B200 container image matching Modal's CUDA 12.8 + vLLM 0.17.1 + POISE + LCB + verifiers.
# Submit via: swb backlog --gres=gpu:0 -c 8 --mem=64G --time=00:35:00 modal_exp/slurm/build_image.sbatch
#SBATCH --time=00:35:00
#SBATCH --job-name=build-mlcppo-img
#SBATCH --output=/scratch/pushkar/mlc-ppo/logs/build-img-%j.out

set -euo pipefail

unset CURL_CA_BUNDLE SSL_CERT_FILE REQUESTS_CA_BUNDLE GIT_SSL_CAINFO
BASE_IMG="/scratch/pushkar/mlc-ppo/images/cuda128-base.sqsh"
IMG_OUT="/scratch/pushkar/mlc-ppo/images/mlcppo-b200-vllm0171.sqsh"
mkdir -p "$(dirname "$IMG_OUT")" "/scratch/pushkar/mlc-ppo/logs"

export XDG_DATA_HOME="/tmp/${USER}/enroot-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/${USER}/enroot-cache-${SLURM_JOB_ID}"
mkdir -p "$XDG_DATA_HOME" "$XDG_CACHE_HOME"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
df -h /tmp | tail -1
rm -f "$IMG_OUT"

srun \
  --container-image="$BASE_IMG" \
  --container-writable \
  --container-remap-root \
  --container-save="$IMG_OUT" \
  --container-mounts=/scratch:/scratch \
  bash -euo pipefail -c '
export UV_CACHE_DIR=/tmp/uv-cache
export UV_PYTHON_INSTALL_DIR=/opt/uv-python
export UV_LINK_MODE=copy

cp /scratch/pushkar/mlc-ppo/vendor/uv /usr/local/bin/uv
which prlimit nvcc g++ uv
uv venv --python 3.11 /opt/venv
export PATH="/opt/venv/bin:$PATH"

# Install exact Modal parity dependencies
uv pip install --python /opt/venv/bin/python \
  "vllm==0.17.1" \
  "peft>=0.14.0" \
  "accelerate>=1.2.0" \
  "scikit-learn>=1.5.0" \
  "joblib>=1.4.0" \
  "huggingface-hub>=0.29.0" \
  "datasets>=3.0.0" \
  "pyarrow>=18.0.0" \
  "sympy>=1.13" \
  "math-verify==0.9.0" \
  "latex2sympy2-extended==1.11.0" \
  "antlr4-python3-runtime==4.13.2" \
  "pydantic>=2.0" \
  "requests>=2.31" \
  "pytest>=8.0" \
  "tqdm>=4.66"

# Copy pinned holi-lab/POISE and LiveCodeBench into /opt
cp -a /scratch/pushkar/mlc-ppo/vendor/poise /opt/poise
cp -a /scratch/pushkar/mlc-ppo/vendor/lcb /opt/lcb

# Clean temp caches so the saved sqsh is compact
rm -rf /tmp/uv-cache /root/.cache

# Full build-time verification
/opt/venv/bin/python -c "
import json, sys, subprocess
import numpy as np, torch, vllm, peft, sklearn, joblib
from pathlib import Path
from importlib.metadata import version

sys.path.insert(0, \"/opt/poise/src\")
sys.path.insert(0, \"/opt/lcb\")

assert vllm.__version__ == \"0.17.1\", vllm.__version__
assert version(\"math-verify\") == \"0.9.0\"
assert version(\"latex2sympy2-extended\") == \"1.11.0\"
assert version(\"antlr4-python3-runtime\") == \"4.13.2\"
print(\"CUDA available:\", torch.cuda.is_available(), \"torch:\", torch.__version__, \"vllm:\", vllm.__version__)

from poise.core import compute_group_targets_and_cross_baselines
from poise.estimator import FeatureBuilderConfig, EstimatorFitConfig, fit_estimator
from poise.domain_estimator_bank import domain_from_data_source
fc = FeatureBuilderConfig.from_dict(json.loads(Path(\"/opt/poise/src/poise/config/feature_builder_config_qwen3_4b.json\").read_text()))
ec = EstimatorFitConfig.from_dict(json.loads(Path(\"/opt/poise/src/poise/config/estimator_fit_config_qwen3_4b.json\").read_text()))
rng = np.random.default_rng(0)
rows = [{
    \"prompt_hidden\": rng.standard_normal(64, dtype=np.float32),
    \"response_hidden\": rng.standard_normal(64, dtype=np.float32),
    \"response_features\": {\"output_mean_token_entropy\": 0.5, \"reasoning_mean_token_entropy\": 0.5, \"answer_mean_token_entropy\": 0.2},
    \"target\": float(i % 2),
} for i in range(20)]
est, _ = fit_estimator(rows=rows, feature_config=fc, fit_config=ec)
p = est.predict_value(prompt_hidden=rows[0][\"prompt_hidden\"], response_hidden=rows[0][\"response_hidden\"], response_features=rows[0][\"response_features\"])
assert 0.0 <= p <= 1.0, p

from math_verify import parse, verify
assert verify(parse(\"\\\\boxed{42}\"), parse(\"42\"))
from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

req = json.dumps({\"data_source\": \"math__math\", \"solution\": \"\\\\boxed{42}\", \"ground_truth\": \"42\", \"extra_info\": {}})
env = {
    \"PATH\": \"/opt/venv/bin:/usr/local/bin:/usr/bin:/bin\",
    \"HOME\": \"/tmp\", \"TMPDIR\": \"/tmp\",
    \"PYTHONPATH\": \"/scratch/pushkar/code/MLC-PPO/guru_experiment/vendor\",
    \"CODER1_EXEC\": \"unsafe_local\",
    \"CONDA_BIN_PATH\": \"/opt/venv/bin\",
}
proc = subprocess.run(
    [\"prlimit\", \"--as=12884901888\", \"--cpu=40\", \"--\", \"/opt/venv/bin/python\", \"/scratch/pushkar/code/MLC-PPO/guru_experiment/verifier_worker.py\"],
    input=req, text=True, capture_output=True, check=True, env=env,
)
sc = float(json.loads(proc.stdout.strip().splitlines()[-1])[\"score\"])
assert sc == 1.0, proc.stdout
print(\"ALL CONTAINER CHECKS PASSED! poise_pred=\", round(p, 3), \"guru_score=\", sc)
"
'

ls -lh "$IMG_OUT"
rm -rf "$XDG_DATA_HOME" "$XDG_CACHE_HOME"
echo "=== DONE building $IMG_OUT ==="
