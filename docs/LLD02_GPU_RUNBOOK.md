# LLD 02 GPU Runbook — Fine-Tuning, Averaging, QAT & `.tzf.gz` Export

This runbook targets the **actual** upstream `TelegramMessenger/TinyASR` Zipformer v9a (`TZF3`) pack at `checkpoints/float32/en-ru-uk/` (not Zapformer v10).

## Key Upstream Differences Verified in Repo Inspection

| Area | Outdated assumption | Actual upstream `tinyasr_work/train/` |
|---|---|---|
| Architecture / recipe | Zapformer c6 (`zapformer_c6.json`) | Zipformer v9a TDT (`zipformer_v9a`, `zipformer_tdt_ner.json`) |
| Tokenizer layout | Single flat `bpe.model` | Multilingual `tokenizer/{en,ru,uk}/tokenizer.model` + `own.json` (`SHARED=32`, `lang_size=1048`, `vocab=3176`) |
| `mix.json` schema | Nested `{"train": [...]}` | Flat dict `{"/abs/path/to/cuts.jsonl.gz": 0.75, ...}` |
| QAT & Export script | `qat_and_export.sh` -> `export_tzf_zapformer.py --int4 1 --int8 0` | `scripts/run_qat_export.sh` mirrors QAT flags and exports via `train/support/export_tzf2.py <ckpt.pt> <tok_dir> <out.tzf> all=4g64,join=8,dec=8,embed=8 [chunk]` with `V5_TOK_SIZE=1048` |
| Closing tag hazard | Unpatched `v5tok.py` | `_QMARK` rewrites `/` in `[/PER]` to `"` unless `src.data.patch_v5tok_tags` is applied |

---

## 1. Provision GPU Environment

Recommended: single NVIDIA GPU with >= 24 GB VRAM (bf16 support, e.g. A10G / L4 / 4090 / A100).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
# Install matching CUDA PyTorch + torchaudio + k2 build for your GPU/CUDA version:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# Install k2 matching your torch/CUDA version (see https://k2-fsa.github.io/k2/installation/from_wheels.html)
pip install safetensors sentencepiece protobuf numpy scipy soundfile lhotse tensorboard huggingface_hub jsonschema tokenizers pytest

# Upstream icefall (no patches to core required):
git clone https://github.com/k2-fsa/icefall.git
pip install -e icefall --no-deps
```

## 2. Fetch Base Weights, Expand Vocab & Patch `v5tok.py`

```bash
./scripts/download_tinyasr_base.sh
.venv/bin/python -m src.data.extend_tinyasr_vocab \
  --src tinyasr_work/checkpoints/float32/en-ru-uk \
  --dst tinyasr_work/ner_init \
  --seed 42
.venv/bin/python -m src.data.patch_v5tok_tags \
  --train-dir tinyasr_work/train \
  --tok-dir tinyasr_work/ner_init/tokenizer \
  --tokenizer-size 1048
```

Verify `v5tok.py` contains `# [TinyASRJSON NER tag protection]` and `tinyasr_work/train/recipes/zipformer_tdt_ner.json` has `"tokenizer_size": 1048`.

## 3. Scale LLD 1 Data (Smoke -> 10K–30K Utterances)

Before running a full-scale GPU job, clean up two minor transcript artifacts found in LLD 1 smoke fixtures:
1. Parentheses `(` / `)` are `<unk>` in the base `en` tokenizer — normalize or strip them before training.
2. Clean up bare `@` in real-speech fixture emails/transcripts (or normalize spoken `"at"` consistently across train/valid).

Generate and build full manifests:

```bash
# Synthetic tagged text + audio (swap --backend piper or custom command for higher-diversity TTS):
.venv/bin/python -m src.data.generate_synthetic \
  --output tinyasr_work/data/raw_synthetic/metadata.jsonl --count 20000 --seed 42 --backend template
.venv/bin/python -m src.data.synthesize_audio \
  --input tinyasr_work/data/raw_synthetic/metadata.jsonl \
  --out-dir tinyasr_work/data/raw_synthetic/wavs \
  --metadata-out tinyasr_work/data/raw_synthetic/audio_metadata.jsonl \
  --backend espeak --augment --seed 42

# Real speech tagging (configure LLM_API_KEY / LLM_BASE_URL / LLM_MODEL):
.venv/bin/python -m src.data.tag_real_speech \
  --input /path/to/real_corpus.jsonl \
  --output tinyasr_work/data/real_tagged/audio_metadata.jsonl \
  --backend llm

# Build Lhotse manifests + flat mix.json (75% synth / 25% real):
.venv/bin/python -m src.data.build_manifests \
  --synth-meta tinyasr_work/data/raw_synthetic/audio_metadata.jsonl \
  --real-meta tinyasr_work/data/real_tagged/audio_metadata.jsonl \
  --out-dir tinyasr_work/data/manifests \
  --mix-out tinyasr_work/data/mix.json \
  --synth-weight 0.75
```

## 4. Float32 Fine-Tuning

Always run `--dry-run` first to confirm preflight checks and the exact trainer command:

```bash
./scripts/run_finetune.sh --dry-run

# Execute (adjust GPUS, MAX_DURATION, END_STEP for your VRAM & dataset size):
GPUS=0 MAX_DURATION=600 LR_SCALE=0.30 START_STEP=1000 END_STEP=6000 COOLDOWN_STEPS=1500 \
  ./scripts/run_finetune.sh
```

Note: start with `MAX_DURATION=600` and raise once a training step completes without OOM.

## 5. Average Top-K Checkpoints

```bash
# Auto-select top-5 checkpoints by validation loss from exp/tinyasr_ner_fp32/metrics.json (or latest 5):
.venv/bin/python scripts/average_checkpoints.py \
  --exp-dir exp/tinyasr_ner_fp32 \
  --top-k 5 \
  --output exp/tinyasr_ner_fp32/averaged.safetensors

# Or pass explicit checkpoint paths:
.venv/bin/python scripts/average_checkpoints.py \
  --checkpoints exp/tinyasr_ner_fp32/checkpoint-{4000,4500,5000,5500,6000}.pt \
  --output exp/tinyasr_ner_fp32/averaged.safetensors
```

## 6. QAT & Zipformer v9a TZF3 INT4 Export

`scripts/run_qat_export.sh` mirrors upstream `qat_and_export.sh`'s QAT hyperparameters (`--qat --lr-scale 0.105`, `V5_FREEZE_DEC_JOIN=1`, `all=4g64,join=8,dec=8,embed=8`) while exporting with `tinyasr_work/train/support/export_tzf2.py` (TZF3 Zipformer v9a, `V5_TOK_SIZE=1048`).

```bash
./scripts/run_qat_export.sh --dry-run

# Execute:
GPUS=0 START_STEP=6000 QAT_STEPS=1500 CHUNK=32 \
  INIT_CKPT=exp/tinyasr_ner_fp32/averaged.safetensors \
  OUT_TZF=dist/tinyasr_ner_int4.tzf.gz \
  ./scripts/run_qat_export.sh
```

## 7. Verify Export Gate & KPIs

```bash
.venv/bin/python scripts/verify_tzf_export.py dist/tinyasr_ner_int4.tzf.gz \
  --cli-bin /path/to/tinyasr-cli \
  --sample-wav tinyasr_work/data/raw_synthetic/wavs/synth_000001.wav
```

### Target KPIs (LLD 02 Exit Criteria)
- **Clean WER delta** (vs base `en-ru-uk` after stripping tags): `<= +1.5%`
- **Inline Span F1** (exact tag + normalized span match on held-out valid set): `>= 0.85`
- **Exported `.tzf.gz` size**: strictly `< 38 MB` (`39,845,888` bytes)
- **Archive & runtime sanity**: valid gzip CRC, `TZF3` magic inside, zero crashes / zero `<unk>` in sample CLI decodes.
