#!/usr/bin/env bash
set -euo pipefail

# LLD 04 bundle packaging script.
# Assembles:
#   <out-dir>/tinyasr_ner_int4.tzf.gz
#   <out-dir>/potion_int8/embeddings_int8.npz
#   <out-dir>/potion_int8/tokenizer.json
#   <out-dir>/silero_vad.onnx(.gz)      [optional via --vad or auto-discovered]
#   <out-dir>/manifest.json
# Then runs scripts/check_bundle_size.sh (< 50 MB hard gate).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

TZF_PATH=""
POTION_DIR=""
VAD_PATH=""
OUT_DIR="dist/voice2json_bundle"
VERSION="0.1.0"

usage() {
  cat <<'EOF'
Usage: package_bundle.sh --tzf <path> --potion-dir <dir> [--vad <path>] [--out-dir <dir>] [--version <ver>]

Options:
  --tzf <path>         Path to exported INT4 tinyasr model (.tzf.gz)
  --potion-dir <dir>   Directory containing embeddings_int8.npz and tokenizer.json
  --vad <path>         Optional path to silero_vad.onnx or silero_vad.onnx.gz
                       (if omitted, auto-discovers tinyasr_work/tinyasr_native/models/silero_vad.onnx[.gz])
  --out-dir <dir>      Output bundle directory (default: dist/voice2json_bundle)
  --version <ver>      Bundle semantic version (default: 0.1.0)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tzf)
      TZF_PATH="${2:-}"
      shift 2
      ;;
    --potion-dir)
      POTION_DIR="${2:-}"
      shift 2
      ;;
    --vad)
      VAD_PATH="${2:-}"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="${2:-}"
      shift 2
      ;;
    --version)
      VERSION="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "${TZF_PATH}" || -z "${POTION_DIR}" ]]; then
  echo "ERROR: --tzf and --potion-dir are required." >&2
  usage >&2
  exit 2
fi

if [[ ! -f "${TZF_PATH}" ]]; then
  echo "ERROR: TinyASR model file not found: ${TZF_PATH}" >&2
  exit 1
fi

EMB_SRC="${POTION_DIR}/embeddings_int8.npz"
TOK_SRC="${POTION_DIR}/tokenizer.json"

if [[ ! -f "${EMB_SRC}" ]]; then
  echo "ERROR: Missing embeddings file: ${EMB_SRC}" >&2
  exit 1
fi
if [[ ! -f "${TOK_SRC}" ]]; then
  echo "ERROR: Missing tokenizer file: ${TOK_SRC}" >&2
  exit 1
fi

if [[ -n "${VAD_PATH}" ]]; then
  if [[ ! -f "${VAD_PATH}" ]]; then
    echo "ERROR: Silero VAD file not found: ${VAD_PATH}" >&2
    exit 1
  fi
else
  for candidate in \
    "${REPO_ROOT}/tinyasr_work/tinyasr_native/models/silero_vad.onnx.gz" \
    "${REPO_ROOT}/tinyasr_work/tinyasr_native/models/silero_vad.onnx"; do
    if [[ -f "${candidate}" ]]; then
      VAD_PATH="${candidate}"
      break
    fi
  done
fi

mkdir -p "${OUT_DIR}/potion_int8"
cp -f "${TZF_PATH}" "${OUT_DIR}/tinyasr_ner_int4.tzf.gz"
cp -f "${EMB_SRC}" "${OUT_DIR}/potion_int8/embeddings_int8.npz"
cp -f "${TOK_SRC}" "${OUT_DIR}/potion_int8/tokenizer.json"

VAD_REL=""
if [[ -n "${VAD_PATH}" ]]; then
  VAD_REL="$(basename "${VAD_PATH}")"
  cp -f "${VAD_PATH}" "${OUT_DIR}/${VAD_REL}"
else
  echo "WARNING: No Silero VAD model found; bundle will omit silero_vad.onnx[.gz]." >&2
fi

python3 - "${OUT_DIR}" "${VERSION}" "${VAD_REL}" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out_dir = Path(sys.argv[1])
version = sys.argv[2]
vad_rel = sys.argv[3]

rel_files: list[tuple[str, str]] = [
    ("tinyasr_ner_int4.tzf.gz", "Apache-2.0"),
    ("potion_int8/embeddings_int8.npz", "Apache-2.0"),
    ("potion_int8/tokenizer.json", "Apache-2.0"),
]
if vad_rel:
    rel_files.append((vad_rel, "MIT"))

components: dict[str, dict[str, object]] = {}
total_component_bytes = 0
for rel, comp_license in rel_files:
    path = out_dir / rel
    data = path.read_bytes()
    size = len(data)
    sha = hashlib.sha256(data).hexdigest()
    components[rel] = {
        "size_bytes": size,
        "sha256": sha,
        "license": comp_license,
    }
    total_component_bytes += size

license_notice = (
    "Bundles models/artifacts compatible with Apache License 2.0 "
    "(dkaraush/tinyasr runtime and TinyASRJSON binder)."
)
third_party_licenses: dict[str, str] = {}
if vad_rel:
    license_notice += " Includes Silero VAD model licensed under the MIT License."
    third_party_licenses[vad_rel] = "MIT"

manifest: dict[str, object] = {
    "name": "voice2json_bundle",
    "version": version,
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "license": "Apache-2.0",
    "license_notice": license_notice,
    "size_limit_bytes": 52428800,
    "total_component_bytes": total_component_bytes,
    "components": components,
}
if third_party_licenses:
    manifest["third_party_licenses"] = third_party_licenses

manifest_path = out_dir / "manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

echo "Packaged bundle into ${OUT_DIR} (version ${VERSION})."
"${SCRIPT_DIR}/check_bundle_size.sh" "${OUT_DIR}"
