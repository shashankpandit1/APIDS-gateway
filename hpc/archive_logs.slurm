#!/usr/bin/env bash
#SBATCH --job-name=apids-archive
#SBATCH --output=logs/slurm/archive_%j.out
#SBATCH --error=logs/slurm/archive_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:15:00

set -euo pipefail

SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [[ -f "${SUBMIT_DIR}/gateway/app.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
elif [[ -f "${SUBMIT_DIR}/../gateway/app.py" ]]; then
  APIDS_DIR="${APIDS_DIR:-$(cd "${SUBMIT_DIR}/.." && pwd)}"
else
  APIDS_DIR="${APIDS_DIR:-${SUBMIT_DIR}}"
fi

cd "${APIDS_DIR}"
ENV_FILE="${GATEWAY_ENV_FILE:-${APIDS_DIR}/hpc/gateway.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

AUDIT_LOG_PATH="${AUDIT_LOG_PATH:-${APIDS_DIR}/gateway/logs/audit.jsonl}"
ARCHIVE_DIR="${ARCHIVE_DIR:-${APIDS_DIR}/logs/archive}"
RETENTION_LINES="${RETENTION_LINES:-50000}"
STAMP="$(date -u +%Y%m%d_%H%M%S)"

mkdir -p "${ARCHIVE_DIR}"

echo "=== Archiving APIDS logs (${STAMP}) ==="

if [[ -f "${AUDIT_LOG_PATH}" ]]; then
  SNAPSHOT="${ARCHIVE_DIR}/audit_${STAMP}.jsonl"
  cp "${AUDIT_LOG_PATH}" "${SNAPSHOT}"
  gzip -f "${SNAPSHOT}"
  echo "Archived audit log -> ${SNAPSHOT}.gz"

  # Optional compaction: keep only the most recent N lines if the file is huge
  LINE_COUNT="$(wc -l < "${AUDIT_LOG_PATH}")"
  if [[ "${COMPACT_AUDIT_LOG:-0}" == "1" && "${LINE_COUNT}" -gt "${RETENTION_LINES}" ]]; then
    tail -n "${RETENTION_LINES}" "${AUDIT_LOG_PATH}" > "${AUDIT_LOG_PATH}.tmp"
    mv "${AUDIT_LOG_PATH}.tmp" "${AUDIT_LOG_PATH}"
    echo "Compacted audit log from ${LINE_COUNT} -> ${RETENTION_LINES} lines"
  fi
fi

# Archive Slurm logs older than 7 days
find "${APIDS_DIR}/logs/slurm" -type f \( -name "*.out" -o -name "*.err" -o -name "*.log" \) -mtime +7 -print0 \
  | xargs -0 -r tar -czf "${ARCHIVE_DIR}/slurm_old_${STAMP}.tar.gz" --remove-files

echo "=== Archive complete ==="
