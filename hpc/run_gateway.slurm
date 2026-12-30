#!/usr/bin/env bash
#SBATCH --job-name=apids-gateway
#SBATCH --output=logs/slurm/gateway_%j.out
#SBATCH --error=logs/slurm/gateway_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
# Adjust --partition / --account to match your HPC cluster if required:
# #SBATCH --partition=standard
# #SBATCH --account=myaccount

set -euo pipefail

# Resolve repo root (works when submitted via `sbatch hpc/run_gateway.slurm` from repo root or hpc/)
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${SUBMIT_DIR}/gateway/app.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
elif [[ -f "${SUBMIT_DIR}/../gateway/app.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-$(cd "${SUBMIT_DIR}/.." && pwd)}"
else
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
fi

cd "${APIDS_DIR}"
mkdir -p logs/slurm logs/archive gateway/logs models results

# Load HPC environment file if present
ENV_FILE="${GATEWAY_ENV_FILE:-${APIDS_DIR}/hpc/gateway.env}"
if [[ -f "${ENV_FILE}" ]]; then
  echo "Loading config from ${ENV_FILE}"
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

# Ensure defaults
export GATEWAY_HOST="${GATEWAY_HOST:-0.0.0.0}"
export GATEWAY_PORT="${GATEWAY_PORT:-8000}"
export WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
export MODELS_DIR="${MODELS_DIR:-${APIDS_DIR}/models}"
export AUDIT_LOG_PATH="${AUDIT_LOG_PATH:-${APIDS_DIR}/gateway/logs/audit.jsonl}"
export ML_MODE="${ML_MODE:-monitor}"
export RATE_LIMIT_BACKEND="${RATE_LIMIT_BACKEND:-memory}"

if [[ -z "${BACKEND_URL:-}" ]]; then
  echo "ERROR: BACKEND_URL is not set. Edit hpc/gateway.env or pass --export=ALL,BACKEND_URL=http://<ip>:8001" >&2
  exit 1
fi

# Activate venv if present
if [[ -f "${APIDS_DIR}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${APIDS_DIR}/.venv/bin/activate"
fi

NODE_HOST="$(hostname -f 2>/dev/null || hostname)"
NODE_IP="$(hostname -I 2>/dev/null | awk '{print $1}' || echo 'unknown')"

echo "============================================================"
echo "APIDS AI Security Gateway (Slurm Job ${SLURM_JOB_ID:-local})"
echo "============================================================"
echo "Node Hostname : ${NODE_HOST}"
echo "Node IP       : ${NODE_IP}"
echo "Listen        : http://${GATEWAY_HOST}:${GATEWAY_PORT} (workers=${WORKERS})"
echo "Backend URL   : ${BACKEND_URL}"
echo "ML Mode       : ${ML_MODE}"
echo "Rate Limiter  : ${RATE_LIMIT_BACKEND}"
echo "Models Dir    : ${MODELS_DIR}"
echo "Audit Log     : ${AUDIT_LOG_PATH}"
echo "------------------------------------------------------------"
echo "If compute nodes are not directly reachable, run from your"
echo "local / frontend / attacker machine:"
echo "  ssh -N -L ${GATEWAY_PORT}:${NODE_HOST}:${GATEWAY_PORT} <user>@<hpc-login-host>"
echo "============================================================"

# Save live endpoint metadata so other scripts / monitoring know where the gateway is
cat > "${APIDS_DIR}/logs/slurm/gateway_active.json" <<EOF
{
  "job_id": "${SLURM_JOB_ID:-local}",
  "node_host": "${NODE_HOST}",
  "node_ip": "${NODE_IP}",
  "gateway_host": "${GATEWAY_HOST}",
  "gateway_port": "${GATEWAY_PORT}",
  "backend_url": "${BACKEND_URL}",
  "ml_mode": "${ML_MODE}",
  "started_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

# Quick connectivity check to backend (non-fatal warning so job can still wait for backend)
if command -v curl >/dev/null 2>&1; then
  if curl -fsS --max-time 5 "${BACKEND_URL}/health" >/dev/null 2>&1; then
    echo "Backend health check OK: ${BACKEND_URL}/health"
  else
    echo "WARNING: Could not reach ${BACKEND_URL}/health yet. Gateway will still start and retry on requests."
  fi
fi

cleanup() {
  echo "Stopping APIDS gateway (job ${SLURM_JOB_ID:-local})..."
  rm -f "${APIDS_DIR}/logs/slurm/gateway_active.json"
}
trap cleanup EXIT INT TERM

if command -v gunicorn >/dev/null 2>&1; then
  exec gunicorn gateway.app:app \
    -k uvicorn.workers.UvicornWorker \
    --workers "${WORKERS}" \
    --bind "${GATEWAY_HOST}:${GATEWAY_PORT}" \
    --access-logfile "${APIDS_DIR}/logs/slurm/gateway_access_${SLURM_JOB_ID:-local}.log" \
    --error-logfile "${APIDS_DIR}/logs/slurm/gateway_error_${SLURM_JOB_ID:-local}.log" \
    --timeout 60 \
    --graceful-timeout 30
else
  exec uvicorn gateway.app:app \
    --host "${GATEWAY_HOST}" \
    --port "${GATEWAY_PORT}" \
    --workers "${WORKERS}"
fi
