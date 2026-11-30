#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
if [[ -n "${TORCH_PYTHON:-}" ]]; then
  "$TORCH_PYTHON" -m venv --system-site-packages .venv
else
  "${PYTHON_BIN:-python3}" -m venv .venv
fi
export PYTHONNOUSERSITE=1
.venv/bin/python - <<'PY'
import sys
assert sys.prefix != sys.base_prefix, 'A project virtual environment is required'
assert sys.version_info >= (3, 10), 'Use Python >=3.10; Python 3.11 is recommended'
print('Project environment:', sys.executable)
PY
if ! .venv/bin/python -c 'import torch; assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 7)'; then
  if [[ -n "${TORCH_PYTHON:-}" ]]; then
    echo 'The reused Python needs PyTorch >=2.7; its packages have not been modified.' >&2
    exit 1
  fi
  .venv/bin/python -m pip install --timeout 300 --retries 5 \
    --cache-dir "$PROJECT_DIR/.cache/pip" torch==2.7.0 \
    --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
fi
.venv/bin/python -m pip install --timeout 300 --retries 5 \
  --cache-dir "$PROJECT_DIR/.cache/pip" -r requirements-reproduction.txt \
  --index-url "${REPRO_PIP_INDEX:-https://pypi.org/simple}"
.venv/bin/python -c 'import torch, numpy, pandas, scipy, sklearn, matplotlib, yaml, tqdm; print("Dependencies verified", torch.__version__)'
echo "Activate with: source '$PROJECT_DIR/.venv/bin/activate'"
