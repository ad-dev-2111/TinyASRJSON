#!/usr/bin/env bash
set -euo pipefail

# LLD 04 automated bundle size gate: total bundle MUST be strictly < 50 MB (52,428,800 bytes).
MAX_BYTES=52428800
BUNDLE_DIR="${1:-dist/voice2json_bundle}"

if [[ ! -d "${BUNDLE_DIR}" ]]; then
  echo "ERROR: Bundle directory does not exist: ${BUNDLE_DIR}" >&2
  exit 1
fi

TOTAL_BYTES=$(find "${BUNDLE_DIR}" -type f -printf '%s\n' | awk '{sum += $1} END {print sum + 0}')
TOTAL_MB=$(awk -v b="${TOTAL_BYTES}" 'BEGIN { printf "%.2f", b / 1048576.0 }')
LIMIT_MB=$(awk -v b="${MAX_BYTES}" 'BEGIN { printf "%.2f", b / 1048576.0 }')

echo "Bundle directory: ${BUNDLE_DIR}"
echo "Total size:       ${TOTAL_BYTES} bytes (${TOTAL_MB} MiB)"
echo "Size limit:       < ${MAX_BYTES} bytes (${LIMIT_MB} MiB / 50 MB)"

if (( TOTAL_BYTES >= MAX_BYTES )); then
  echo "FAIL: Bundle size (${TOTAL_BYTES} bytes) exceeds or equals 50 MB limit (${MAX_BYTES} bytes)." >&2
  exit 1
fi

echo "PASS: Bundle size is within the < 50 MB budget."
