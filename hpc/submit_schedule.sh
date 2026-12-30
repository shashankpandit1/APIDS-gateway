#!/usr/bin/env bash
# Helper to submit and inspect APIDS Slurm jobs on HPC.
# Usage:
#   bash hpc/submit_schedule.sh start     # submit gateway server job
#   bash hpc/submit_schedule.sh retrain   # submit one-off model retraining job
#   bash hpc/submit_schedule.sh archive   # archive audit & slurm logs
#   bash hpc/submit_schedule.sh status    # show running jobs and active node endpoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs/slurm logs/archive

CMD="${1:-status}"

case "${CMD}" in
  start)
    sbatch hpc/run_gateway.slurm
    ;;
  retrain)
    sbatch hpc/retrain_model.slurm
    ;;
  archive)
    sbatch hpc/archive_logs.slurm
    ;;
  status)
    echo "=== Slurm Queue ==="
    squeue -u "${USER}" --name=apids-gateway,apids-retrain,apids-archive || true
    echo ""
    echo "=== Active Gateway Endpoint ==="
    if [[ -f "logs/slurm/gateway_active.json" ]]; then
      cat "logs/slurm/gateway_active.json"
      echo ""
    else
      echo "No logs/slurm/gateway_active.json found."
    fi
    ;;
  *)
    echo "Usage: $0 {start|retrain|archive|status}" >&2
    exit 1
    ;;
esac
