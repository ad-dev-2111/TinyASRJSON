#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HF_REPO_ID="${HF_REPO_ID:-TelegramMessenger/TinyASR}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/tinyasr_work}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PY="${PYTHON_BIN}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    PY="${REPO_ROOT}/.venv/bin/python"
else
    PY="python3"
fi

mkdir -p "${OUT_DIR}"

echo "[download_tinyasr_base] repo=${HF_REPO_ID} out=${OUT_DIR} python=${PY}"

"${PY}" - "${HF_REPO_ID}" "${OUT_DIR}" <<'PYEOF'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
out_dir = Path(sys.argv[2]).resolve()

allow_patterns = [
    "train/**",
    "checkpoints/float32/en-ru-uk/**",
]

local_path = snapshot_download(
    repo_id=repo_id,
    repo_type="model",
    local_dir=str(out_dir),
    allow_patterns=allow_patterns,
)
print(f"[download_tinyasr_base] downloaded to {local_path}")
PYEOF

echo "[download_tinyasr_base] verifying downloaded files:"
ls -lh "${OUT_DIR}/train"
ls -lh "${OUT_DIR}/checkpoints/float32/en-ru-uk"
if [[ ! -f "${OUT_DIR}/checkpoints/float32/en-ru-uk/model.safetensors" ]]; then
    echo "ERROR: missing model.safetensors" >&2
    exit 1
fi
du -sh "${OUT_DIR}/train" "${OUT_DIR}/checkpoints/float32/en-ru-uk"
