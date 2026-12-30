# LLD 02: TinyASR Fine-Tuning, QAT & `.tzf.gz` Export

## 1. Scope & Objectives
This LLD covers **Phase 2** of the PoC:
1. Configuring `mix.json` and training hyperparameters for `train/finetune.sh`.
2. Fine-tuning the surgically expanded float32 `TinyASR` checkpoint while preventing catastrophic forgetting of base ASR quality.
3. Averaging top validation checkpoints, running Quantization-Aware Training (QAT), and exporting the final **INT4 `.tzf.gz`** model (`< 38 MB`).

---

## 2. Dataset Mixture (`mix.json`) Configuration

To prevent the transducer from overfitting to synthetic TTS acoustics while still learning high-recall entity tagging, configure `data/mix.json` with an **80/20** (or **70/30**) mixture:

```json
{
  "train": [
    {
      "name": "synthetic_tagged_ner",
      "cuts": "/abs/path/tinyasr_work/data/manifests/train_synth_cuts.jsonl.gz",
      "weight": 0.75
    },
    {
      "name": "real_tagged_ner",
      "cuts": "/abs/path/tinyasr_work/data/manifests/train_real_cuts.jsonl.gz",
      "weight": 0.25
    }
  ]
}
```

---

## 3. Fine-Tuning Strategy & Hyperparameters

### 3.1 Training Schedule
Because the encoder and 99%+ of the vocabulary are already pretrained, aggressive learning rates will destroy base Word Error Rate (WER).

| Parameter | Recommended Value | Rationale |
| :--- | :--- | :--- |
| **Base Learning Rate** | `1e-4` to `3e-4` (or $0.1\times$ pretrain LR) | Allows new tag embeddings to converge without destabilizing Zipformer blocks |
| **Warmup Steps** | `500–1000` steps | Stabilizes gradients from newly initialized `[TAG]` rows |
| **Epochs** | `8–15` epochs | Monitor validation tag F1 and clean WER; stop early if clean WER rises $> 1.5\%$ |
| **SpecAugment** | Enabled (default) | Prevents overfitting to synthetic TTS spectrograms |
| **Max Duration / Batch** | `300–600` seconds per GPU | Adjust based on GPU VRAM (16 GB vs 24 GB+) |

### 3.2 Dry-Run & Execution Commands

Always run `--dry-run` first to inspect the exact Python command and verify that `train/finetune.sh` picks up the expanded `TOK_DIR` and `INIT_CKPT`:

```bash
# Step 1: Dry run verification
EXP_DIR="$PWD/exp/tinyasr_ner_fp32" \
INIT_CKPT="$PWD/tinyasr_work/ner_init/model.safetensors" \
TOK_DIR="$PWD/tinyasr_work/ner_init/tokenizer" \
MIX_JSON="$PWD/tinyasr_work/data/mix.json" \
DEV_CUTS="$PWD/tinyasr_work/data/manifests/valid_cuts.jsonl.gz" \
MODEL_LANGS=en \
GPUS=0 \
bash tinyasr_work/train/finetune.sh --dry-run

# Step 2: Launch float32 fine-tuning
EXP_DIR="$PWD/exp/tinyasr_ner_fp32" \
INIT_CKPT="$PWD/tinyasr_work/ner_init/model.safetensors" \
TOK_DIR="$PWD/tinyasr_work/ner_init/tokenizer" \
MIX_JSON="$PWD/tinyasr_work/data/mix.json" \
DEV_CUTS="$PWD/tinyasr_work/data/manifests/valid_cuts.jsonl.gz" \
MODEL_LANGS=en \
GPUS=0 \
bash tinyasr_work/train/finetune.sh
```

---

## 4. Checkpoint Averaging, QAT & `.tzf.gz` Export

### 4.1 Checkpoint Averaging
Average the top 3–5 checkpoints with the lowest validation loss to smooth weight variance before quantization:
* Output artifact: `exp/tinyasr_ner_fp32/averaged.safetensors`.

### 4.2 Quantization-Aware Training (QAT) & INT4 Export
Run `train/qat_and_export.sh` to simulate INT4 quantization during a short fine-tuning pass (1–3 epochs) and serialize the final model into TinyASR's native `.tzf.gz` format:

```bash
EXP_DIR="$PWD/exp/tinyasr_ner_qat" \
INIT_CKPT="$PWD/exp/tinyasr_ner_fp32/averaged.safetensors" \
TOK_DIR="$PWD/tinyasr_work/ner_init/tokenizer" \
MIX_JSON="$PWD/tinyasr_work/data/mix.json" \
DEV_CUTS="$PWD/tinyasr_work/data/manifests/valid_cuts.jsonl.gz" \
MODEL_LANGS=en \
GPUS=0 \
bash tinyasr_work/train/qat_and_export.sh
```

### 4.3 Export Verification Gate
Before handing off the `.tzf.gz` file to Phase 3/4, verify:
1. **File Size:** `ls -lh exp/tinyasr_ner_qat/*.tzf.gz` MUST be `< 38 MB`.
2. **Native Runtime Load:** Run `dkaraush/tinyasr` CLI on 5 sample WAV files and confirm it decodes both clean text and `[TAG] ... [/TAG]` markers without crashing or emitting `<unk>`.

---

## 5. Actionable TODO Checklist

- [ ] **TODO 2.1:** Create `data/mix.json` pointing to `train_synth_cuts.jsonl.gz` and `train_real_cuts.jsonl.gz`.
- [ ] **TODO 2.2:** Execute `train/finetune.sh --dry-run` and verify `vocab_size` matches $V_{\text{new}}$ in the printed command.
- [ ] **TODO 2.3:** Run float32 fine-tuning and log validation loss, clean WER, and inline tag F1 per epoch.
- [ ] **TODO 2.4:** Average the top 3–5 checkpoints into `averaged.safetensors`.
- [ ] **TODO 2.5:** Run `train/qat_and_export.sh` to produce `tinyasr_ner_int4.tzf.gz`.
- [ ] **TODO 2.6 (Verification):** Confirm `.tzf.gz` size is `< 38 MB` and passes smoke-test inference in `dkaraush/tinyasr`.