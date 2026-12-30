#!/usr/bin/env bash
# One-time setup script for running the APIDS AI Security Gateway on an HPC cluster.
# Run this on the HPC login node from the repository root:
#   bash hpc/setup_hpc.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

echo "=== Setting up APIDS Gateway in ${REPO_ROOT} ==="

# Load a Python module if the HPC uses environment modules
if command -v module >/dev/null 2>&1; then
  module load python/3.12 2>/dev/null || module load python/3.11 2>/dev/null || module load python 2>/dev/null || true
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON_BIN} not found. Load a Python 3.10+ module or set PYTHON_BIN." >&2
  exit 1
fi

echo "Using Python: $(${PYTHON_BIN} --version)"

if [[ ! -d ".venv" ]]; then
  "${PYTHON_BIN}" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-train.txt

mkdir -p gateway/logs logs/slurm logs/archive models results

if [[ ! -f "hpc/gateway.env" ]]; then
  cp hpc/gateway.env.example hpc/gateway.env
  echo "Created hpc/gateway.env — EDIT BACKEND_URL before submitting hpc/run_gateway.slurm!"
else
  echo "Keeping existing hpc/gateway.env"
fi

chmod +x hpc/*.sh hpc/*.slurm 2>/dev/null || true
echo "=== Setup complete ==="
echo "Next steps:"
echo "  1. Edit hpc/gateway.env (set BACKEND_URL=http://<backend-ip>:8001)"
echo "  2. Submit gateway:  sbatch hpc/run_gateway.slurm"
echo "  3. Submit retrain:  sbatch hpc/retrain_model.slurm"
