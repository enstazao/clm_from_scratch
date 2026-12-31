#!/usr/bin/env bash
# Set up the Python environment on a fresh machine (cloud GPU or Mac)
# and check that it works. Run from the project root:
#
#     bash scripts/setup_env.sh
#
# Optional environment variables:
#   PYTHON_VERSION   Python for the venv (default 3.11)
#   TORCH_INDEX_URL  PyTorch wheel index for a specific CUDA build, e.g.
#                    https://download.pytorch.org/whl/cu128
#                    (default: the standard PyPI build, which on Linux
#                    already includes CUDA support)
set -euo pipefail

PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
cd "$(dirname "$0")/.."

# 1. GPU driver (informational; CPU/MPS machines skip this).
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "nvidia-smi not found: no NVIDIA GPU or driver on this machine"
fi

# 2. Virtual environment, using uv when available.
if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (fast Python package installer)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
uv venv .venv --python "$PYTHON_VERSION"

# 3. Dependencies. Install torch first if a specific CUDA build is requested.
if [ -n "${TORCH_INDEX_URL:-}" ]; then
    uv pip install --python .venv/bin/python torch --index-url "$TORCH_INDEX_URL"
fi
uv pip install --python .venv/bin/python -r requirements.txt

# 4. Report the device the trainer will use and its precision support.
.venv/bin/python - <<'EOF'
import torch
print(f"torch {torch.__version__}")
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"CUDA GPU: {name}, {memory_gb:.0f} GB, compute capability {major}.{minor}")
    print(f"precision 'auto' will use: {'bf16' if major >= 8 else 'fp16'}")
elif torch.backends.mps.is_available():
    print("Apple MPS available (fp32 only)")
else:
    print("No GPU found: training will use the CPU (fp32)")
EOF

# 5. Unit tests on synthetic data (no downloads).
.venv/bin/python -m pytest tests/ -q

# 6. Free disk space where the data will be stored.
df -h .
echo "Setup complete. Activate with: source .venv/bin/activate"
