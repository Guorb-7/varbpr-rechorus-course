#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
TORCH_PYTHON="${TORCH_PYTHON:-/home/grb/miniconda3/envs/lab/bin/python}"
if [[ ! -x "$TORCH_PYTHON" ]]; then
  echo 'Set TORCH_PYTHON to an existing Python with PyTorch 2.7+ and CUDA 12.8+.'
  exit 1
fi
"$TORCH_PYTHON" -m venv --system-site-packages .venv
export PYTHONNOUSERSITE=1
.venv/bin/python - <<'PY'
import sys, torch
assert sys.prefix != sys.base_prefix, 'Not running in a virtual environment'
print('Project venv:', sys.prefix)
print('Read-only reuse of PyTorch:', torch.__file__, torch.__version__)
PY
# All installations target the venv; pip cannot uninstall the inherited lab packages.
# Set indexes per invocation, never by changing the user's global pip config.
PRIMARY_INDEX="${REPRO_PIP_INDEX:-https://pypi.org/simple}"
FALLBACK_INDEX="${REPRO_PIP_FALLBACK:-https://pypi.tuna.tsinghua.edu.cn/simple}"
DOWNLOAD_TIMEOUT="${REPRO_PIP_TIMEOUT:-300}"
DOWNLOAD_RETRIES="${REPRO_PIP_RETRIES:-5}"
install_requirements() {
  .venv/bin/python -m pip install --index-url "$1" --timeout "$DOWNLOAD_TIMEOUT" --retries "$DOWNLOAD_RETRIES" \
    --cache-dir "$PROJECT_DIR/.cache/pip" -r requirements-reproduction.txt
}
if ! install_requirements "$PRIMARY_INDEX"; then
  if [[ "$PRIMARY_INDEX" == "$FALLBACK_INDEX" ]]; then
    echo 'Dependency installation failed. Check the network/proxy output above.' >&2
    exit 1
  fi
  echo 'First package index failed; retrying with the fallback index.'
  install_requirements "$FALLBACK_INDEX"
fi
.venv/bin/python - <<'PY'
import sys, torch, numpy, pandas, scipy, sklearn, matplotlib, yaml, tqdm
assert sys.prefix != sys.base_prefix
print('Dependencies verified:', sys.executable)
print('PyTorch:', torch.__version__, 'pandas:', pandas.__version__)
PY
echo 'Ready. Activate with:'
echo "source '$PROJECT_DIR/.venv/bin/activate'"
