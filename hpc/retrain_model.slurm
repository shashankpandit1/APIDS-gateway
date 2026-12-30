#!/usr/bin/env bash
#SBATCH --job-name=apids-retrain
#SBATCH --output=logs/slurm/retrain_%j.out
#SBATCH --error=logs/slurm/retrain_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
# Adjust --partition / --account to match your HPC cluster if required:
# #SBATCH --partition=standard
# #SBATCH --account=myaccount

set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${SUBMIT_DIR}/gateway/daily_trainer.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
elif [[ -f "${SUBMIT_DIR}/../gateway/daily_trainer.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-$(cd "${SUBMIT_DIR}/.." && pwd)}"
else
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
fi

cd "${APIDS_DIR}"
mkdir -p logs/slurm gateway/logs models results

ENV_FILE="${GATEWAY_ENV_FILE:-${APIDS_DIR}/hpc/gateway.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

export MODELS_DIR="${MODELS_DIR:-${APIDS_DIR}/models}"
export AUDIT_LOG_PATH="${AUDIT_LOG_PATH:-${APIDS_DIR}/gateway/logs/audit.jsonl}"

SINCE_HOURS="${SINCE_HOURS:-24}"
MIN_NORMAL_ROWS="${MIN_NORMAL_ROWS:-200}"
MIN_ATTACK_ROWS="${MIN_ATTACK_ROWS:-100}"

ARGS=(
  --since-hours "${SINCE_HOURS}"
  --min-normal "${MIN_NORMAL_ROWS}"
  --min-attack "${MIN_ATTACK_ROWS}"
)

if [[ "${INCLUDE_ML_BLOCKS:-0}" == "1" ]]; then
  ARGS+=(--include-ml-blocks)
fi
if [[ "${INCLUDE_ML_FLAGGED:-0}" == "1" ]]; then
  ARGS+=(--include-ml-flagged)
fi
if [[ "${ROLLBACK:-0}" == "1" ]]; then
  ARGS=(--rollback)
fi

if [[ -f "${APIDS_DIR}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${APIDS_DIR}/.venv/bin/activate"
fi

echo "============================================================"
echo "APIDS Model Retraining Job (Slurm Job ${SLURM_JOB_ID:-local})"
echo "Started    : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Models Dir : ${MODELS_DIR}"
echo "Audit Log  : ${AUDIT_LOG_PATH}"
echo "Arguments  : ${ARGS[*]}"
echo "============================================================"

python -m gateway.daily_trainer "${ARGS[@]}"

echo "============================================================"
echo "Retraining finished at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Active model pointer:"
cat "${MODELS_DIR}/active_model.json" 2>/dev/null || true
echo ""
echo "Running gateway workers auto-reload promoted models within"
echo "MODEL_WATCH_INTERVAL_SEC (default 5s)."
echo "============================================================"
