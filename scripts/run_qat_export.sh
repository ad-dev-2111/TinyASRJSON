#!/usr/bin/env bash
# Safe LLD 02 QAT + TZF3 INT4 export wrapper for Zipformer v9a (en-ru-uk).
#
# IMPORTANT UPSTREAM NOTE:
# tinyasr_work/train/qat_and_export.sh targets Zapformer v10 and calls:
#   export_tzf_zapformer.py <ckpt> <tok_dir> <out.tzf> --int4 1 --int8 0
# Our base checkpoint (checkpoints/float32/en-ru-uk) is Zipformer v9a (TZF3), which
# per tinyasr_work/train/README.md MUST be exported via tinyasr_work/train/support/export_tzf2.py:
#   V5_LANGS=en,ru,uk V5_TOK_SIZE=1048 python3 export_tzf2.py <ckpt.pt> <tok_dir> <out.tzf> <scheme> [chunk]
# This wrapper mirrors qat_and_export.sh's exact QAT phase (finetune.sh --qat --lr-scale 0.105
# with V5_FREEZE_DEC_JOIN=1) and uses export_tzf2.py + gzip -9 -n + verify_tzf_export.py.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
else
  PY="python3"
fi

UPSTREAM_FINETUNE="${UPSTREAM_FINETUNE:-${REPO_ROOT}/tinyasr_work/train/finetune.sh}"
EXPORT_SCRIPT="${EXPORT_SCRIPT:-${REPO_ROOT}/tinyasr_work/train/support/export_tzf2.py}"
V5TOK_PATH="${V5TOK_PATH:-${REPO_ROOT}/tinyasr_work/train/support/v5tok.py}"
VERIFY_SCRIPT="${VERIFY_SCRIPT:-${SCRIPT_DIR}/verify_tzf_export.py}"

export MODEL_LANGS="${MODEL_LANGS:-en,ru,uk}"
export CONFIG="${CONFIG:-${REPO_ROOT}/tinyasr_work/train/recipes/zipformer_tdt_ner.json}"
export INIT_CKPT="${INIT_CKPT:-${REPO_ROOT}/exp/tinyasr_ner_fp32/averaged.safetensors}"
export TOK_DIR="${TOK_DIR:-${REPO_ROOT}/tinyasr_work/ner_init/tokenizer}"
export MIX_JSON="${MIX_JSON:-${REPO_ROOT}/tinyasr_work/data/mix.json}"
export DEV_CUTS="${DEV_CUTS:-${REPO_ROOT}/tinyasr_work/data/manifests/valid_cuts.jsonl.gz}"
export QAT_DIR="${QAT_DIR:-${REPO_ROOT}/exp/tinyasr_ner_qat}"
export OUT_TZF="${OUT_TZF:-${REPO_ROOT}/dist/tinyasr_ner_int4.tzf.gz}"
export GPUS="${GPUS:-0}"
export PYTHON="${PY}"

START_STEP="${START_STEP:-6000}"
QAT_STEPS="${QAT_STEPS:-1500}"
END_STEP="$((START_STEP + QAT_STEPS))"
COOLDOWN_STEPS="${COOLDOWN_STEPS:-${QAT_STEPS}}"
LR_SCALE="${LR_SCALE:-0.105}"
SAVE_EVERY="${SAVE_EVERY:-300}"
MAX_DURATION="${MAX_DURATION:-600}"
QAT_SCHEME="${QAT_SCHEME:-all=4g64,join=8,dec=8,embed=8}"
CHUNK="${CHUNK:-32}"
EXPECTED_TOK_SIZE="${EXPECTED_TOK_SIZE:-1048}"

DRY_RUN=0
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

[[ "${OUT_TZF}" == *.tzf.gz ]] || { echo "[run_qat_export] ERROR: OUT_TZF must end in .tzf.gz (got ${OUT_TZF})" >&2; exit 2; }
if (( DRY_RUN == 0 )) && [[ -e "${OUT_TZF}" || -e "${OUT_TZF%.gz}" ]]; then
  echo "[run_qat_export] ERROR: Output already exists: ${OUT_TZF} or ${OUT_TZF%.gz}" >&2
  exit 2
fi

echo "[run_qat_export] Running preflight checks..."
"${PY}" - "${INIT_CKPT}" "${TOK_DIR}" "${MIX_JSON}" "${DEV_CUTS}" "${CONFIG}" "${MODEL_LANGS}" "${V5TOK_PATH}" "${EXPECTED_TOK_SIZE}" "${UPSTREAM_FINETUNE}" "${EXPORT_SCRIPT}" <<'PYEOF'
import json
import sys
from pathlib import Path

(
    init_ckpt,
    tok_dir,
    mix_json,
    dev_cuts,
    config_path,
    model_langs,
    v5tok_path,
    expected_tok_size_str,
    upstream_finetune,
    export_script,
) = sys.argv[1:11]
expected_tok_size = int(expected_tok_size_str)

def fail(msg: str) -> None:
    print(f"[run_qat_export] PREFLIGHT ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)

for label, raw_path in [
    ("UPSTREAM_FINETUNE", upstream_finetune),
    ("EXPORT_SCRIPT", export_script),
    ("INIT_CKPT", init_ckpt),
    ("TOK_DIR", tok_dir),
    ("MIX_JSON", mix_json),
    ("DEV_CUTS", dev_cuts),
    ("CONFIG", config_path),
    ("V5TOK_PATH", v5tok_path),
]:
    if not Path(raw_path).exists():
        fail(f"{label} does not exist: {raw_path}")

cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
if cfg.get("tokenizer_size") != expected_tok_size:
    fail(f"CONFIG tokenizer_size={cfg.get('tokenizer_size')!r}, expected {expected_tok_size}")
if cfg.get("recipe") != "zipformer_v9a":
    fail(f"CONFIG recipe={cfg.get('recipe')!r}, expected 'zipformer_v9a'")

langs = [l.strip() for l in model_langs.split(",") if l.strip()]
for lang in langs:
    if not (Path(tok_dir) / lang / "tokenizer.model").is_file():
        fail(f"Missing tokenizer model for lang={lang!r}: {Path(tok_dir) / lang / 'tokenizer.model'}")

mix = json.loads(Path(mix_json).read_text(encoding="utf-8"))
if not isinstance(mix, dict) or not mix:
    fail(f"MIX_JSON must be a non-empty flat JSON object: {mix_json}")
for key, val in mix.items():
    if isinstance(val, (dict, list)) or not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
        fail(f"Invalid MIX_JSON entry {key!r}: {val!r}")
    if not Path(key).is_file():
        fail(f"MIX_JSON references missing manifest file: {key}")

v5_src = Path(v5tok_path).read_text(encoding="utf-8")
if "# [TinyASRJSON NER tag protection]" not in v5_src:
    fail(f"NER tag protection marker missing in {v5tok_path}. Run src.data.patch_v5tok_tags first.")

print(
    f"[run_qat_export] Preflight OK: recipe={cfg['recipe']} tokenizer_size={cfg['tokenizer_size']} "
    f"langs={langs} exporter={Path(export_script).name}"
)
PYEOF

FINAL_CKPT="${QAT_DIR}/checkpoint-${END_STEP}.pt"
OUT_RAW="${OUT_TZF%.gz}"

if (( DRY_RUN == 1 )); then
  echo "[run_qat_export] DRY RUN — QAT command:"
  INIT_CKPT="${INIT_CKPT}" EXP_DIR="${QAT_DIR}" START_STEP="${START_STEP}" END_STEP="${END_STEP}" \
    COOLDOWN_STEPS="${COOLDOWN_STEPS}" V5_FREEZE_DEC_JOIN=1 \
    bash "${UPSTREAM_FINETUNE}" --qat --lr-scale "${LR_SCALE}" --max-duration "${MAX_DURATION}" \
    --save-every "${SAVE_EVERY}" --dry-run "${EXTRA_ARGS[@]}"
  echo "[run_qat_export] DRY RUN — Zipformer v9a TZF3 export commands:"
  echo "mkdir -p $(printf '%q' "$(dirname -- "${OUT_TZF}")")"
  echo "V5_LANGS=$(printf '%q' "${MODEL_LANGS}") V5_TOK_SIZE=$(printf '%q' "${EXPECTED_TOK_SIZE}") $(printf '%q' "${PY}") $(printf '%q' "${EXPORT_SCRIPT}") $(printf '%q' "${FINAL_CKPT}") $(printf '%q' "${TOK_DIR}") $(printf '%q' "${OUT_RAW}") $(printf '%q' "${QAT_SCHEME}") $(printf '%q' "${CHUNK}")"
  echo "gzip -9 -n $(printf '%q' "${OUT_RAW}")"
  echo "gzip -t $(printf '%q' "${OUT_TZF}")"
  echo "$(printf '%q' "${PY}") $(printf '%q' "${VERIFY_SCRIPT}") $(printf '%q' "${OUT_TZF}")"
  exit 0
fi

INIT_CKPT="${INIT_CKPT}" EXP_DIR="${QAT_DIR}" START_STEP="${START_STEP}" END_STEP="${END_STEP}" \
  COOLDOWN_STEPS="${COOLDOWN_STEPS}" V5_FREEZE_DEC_JOIN=1 \
  bash "${UPSTREAM_FINETUNE}" --qat --lr-scale "${LR_SCALE}" --max-duration "${MAX_DURATION}" \
  --save-every "${SAVE_EVERY}" "${EXTRA_ARGS[@]}"

[[ -f "${FINAL_CKPT}" ]] || { echo "[run_qat_export] ERROR: Expected QAT checkpoint missing: ${FINAL_CKPT}" >&2; exit 1; }
mkdir -p -- "$(dirname -- "${OUT_TZF}")"
V5_LANGS="${MODEL_LANGS}" V5_TOK_SIZE="${EXPECTED_TOK_SIZE}" \
  "${PY}" "${EXPORT_SCRIPT}" "${FINAL_CKPT}" "${TOK_DIR}" "${OUT_RAW}" "${QAT_SCHEME}" "${CHUNK}"
gzip -9 -n "${OUT_RAW}"
gzip -t "${OUT_TZF}"
"${PY}" "${VERIFY_SCRIPT}" "${OUT_TZF}"
