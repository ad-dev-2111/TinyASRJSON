#!/usr/bin/env bash
# Safe LLD 02 wrapper around upstream tinyasr_work/train/finetune.sh for Zipformer v9a TZF3 NER fine-tuning.
# Runs preflight checks on checkpoint, tokenizer, flat mix.json, recipe tokenizer_size, and v5tok.py NER tag patch.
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
V5TOK_PATH="${V5TOK_PATH:-${REPO_ROOT}/tinyasr_work/train/support/v5tok.py}"

export MODEL_LANGS="${MODEL_LANGS:-en,ru,uk}"
export CONFIG="${CONFIG:-${REPO_ROOT}/tinyasr_work/train/recipes/zipformer_tdt_ner.json}"
export INIT_CKPT="${INIT_CKPT:-${REPO_ROOT}/tinyasr_work/ner_init/model.safetensors}"
export TOK_DIR="${TOK_DIR:-${REPO_ROOT}/tinyasr_work/ner_init/tokenizer}"
export MIX_JSON="${MIX_JSON:-${REPO_ROOT}/tinyasr_work/data/mix.json}"
export DEV_CUTS="${DEV_CUTS:-${REPO_ROOT}/tinyasr_work/data/manifests/valid_cuts.jsonl.gz}"
export EXP_DIR="${EXP_DIR:-${REPO_ROOT}/exp/tinyasr_ner_fp32}"
export GPUS="${GPUS:-0}"
export START_STEP="${START_STEP:-1000}"
export END_STEP="${END_STEP:-6000}"
export COOLDOWN_STEPS="${COOLDOWN_STEPS:-1500}"
export PYTHON="${PY}"

LR_SCALE="${LR_SCALE:-0.30}"
MAX_DURATION="${MAX_DURATION:-600}"
SAVE_EVERY="${SAVE_EVERY:-500}"
EXPECTED_TOK_SIZE="${EXPECTED_TOK_SIZE:-1048}"

# Parse optional wrapper flags while preserving extra flags verbatim for train/run.py.
PASSTHRU=()
HAS_LR=0
HAS_DUR=0
HAS_SAVE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --lr-scale) HAS_LR=1; PASSTHRU+=("$1" "$2"); shift 2 ;;
    --max-duration) HAS_DUR=1; PASSTHRU+=("$1" "$2"); shift 2 ;;
    --save-every) HAS_SAVE=1; PASSTHRU+=("$1" "$2"); shift 2 ;;
    *) PASSTHRU+=("$1"); shift ;;
  esac
done
(( HAS_LR == 0 )) && PASSTHRU+=(--lr-scale "${LR_SCALE}")
(( HAS_DUR == 0 )) && PASSTHRU+=(--max-duration "${MAX_DURATION}")
(( HAS_SAVE == 0 )) && PASSTHRU+=(--save-every "${SAVE_EVERY}")

echo "[run_finetune] Running preflight checks..."
"${PY}" - "${INIT_CKPT}" "${TOK_DIR}" "${MIX_JSON}" "${DEV_CUTS}" "${CONFIG}" "${MODEL_LANGS}" "${V5TOK_PATH}" "${EXPECTED_TOK_SIZE}" "${UPSTREAM_FINETUNE}" <<'PYEOF'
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
) = sys.argv[1:10]
expected_tok_size = int(expected_tok_size_str)

def fail(msg: str) -> None:
    print(f"[run_finetune] PREFLIGHT ERROR: {msg}", file=sys.stderr)
    raise SystemExit(2)

for label, raw_path in [
    ("UPSTREAM_FINETUNE", upstream_finetune),
    ("INIT_CKPT", init_ckpt),
    ("TOK_DIR", tok_dir),
    ("MIX_JSON", mix_json),
    ("DEV_CUTS", dev_cuts),
    ("CONFIG", config_path),
    ("V5TOK_PATH", v5tok_path),
]:
    if not Path(raw_path).exists():
        fail(f"{label} does not exist: {raw_path}")

# 1. Verify recipe JSON matches Zipformer v9a and expected expanded tokenizer size.
cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
if cfg.get("tokenizer_size") != expected_tok_size:
    fail(
        f"CONFIG tokenizer_size={cfg.get('tokenizer_size')!r}, expected {expected_tok_size}. "
        "Run: .venv/bin/python -m src.data.patch_v5tok_tags"
    )
if cfg.get("recipe") != "zipformer_v9a":
    fail(
        f"CONFIG recipe={cfg.get('recipe')!r}, expected 'zipformer_v9a' for TZF3 en-ru-uk."
    )

# 2. Verify tokenizer/<lang>/tokenizer.model exists for every language in MODEL_LANGS.
langs = [l.strip() for l in model_langs.split(",") if l.strip()]
if not langs:
    fail("MODEL_LANGS is empty")
for lang in langs:
    sp_model = Path(tok_dir) / lang / "tokenizer.model"
    if not sp_model.is_file():
        fail(f"Missing tokenizer model for lang={lang!r}: {sp_model}")

# 3. Verify mix.json is a flat dict {cut_manifest_path: positive_float} with existing files.
mix = json.loads(Path(mix_json).read_text(encoding="utf-8"))
if not isinstance(mix, dict) or not mix:
    fail(f"MIX_JSON must be a non-empty flat JSON object {{path: weight}}: {mix_json}")
for key, val in mix.items():
    if isinstance(val, (dict, list)) or not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
        fail(
            f"MIX_JSON must map manifest paths directly to positive numeric weights "
            f"(got {key!r}: {val!r}). Nested formats like {{'train': [...]}} are incompatible with upstream v9a."
        )
    if not Path(key).is_file():
        fail(f"MIX_JSON references missing manifest file: {key}")

# 4. Verify v5tok.py has NER tag protection patch applied so [/TAG] isn't corrupted by _QMARK.
v5_src = Path(v5tok_path).read_text(encoding="utf-8")
marker = "# [TinyASRJSON NER tag protection]"
if marker not in v5_src:
    fail(
        f"NER tag protection marker not found in {v5tok_path}. "
        "Run: .venv/bin/python -m src.data.patch_v5tok_tags --train-dir tinyasr_work/train --tok-dir tinyasr_work/ner_init/tokenizer"
    )

print(
    f"[run_finetune] Preflight OK: recipe={cfg['recipe']} tokenizer_size={cfg['tokenizer_size']} "
    f"langs={langs} mix_entries={len(mix)}"
)
PYEOF

echo "[run_finetune] Launching ${UPSTREAM_FINETUNE} ..."
exec bash "${UPSTREAM_FINETUNE}" "${PASSTHRU[@]}"
