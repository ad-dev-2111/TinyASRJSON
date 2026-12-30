# LLD 01: Data Pipeline & Surgical Vocabulary Expansion

## 1. Scope & Objectives
This LLD covers **Phase 1** of the PoC:
1. Generating and curating a 10,000–30,000 utterance audio dataset annotated with the **Universal 12-Tag Ontology**.
2. Formatting audio and inline-tagged transcripts into **Lhotse** `.jsonl.gz` cut manifests compatible with `TelegramMessenger/TinyASR`.
3. Surgically expanding TinyASR's SentencePiece tokenizer (`bpe.model`) and float32 checkpoint (`model.safetensors`) without losing pretrained weights.

---

## 2. Directory & Artifact Layout

```text
tinyasr_work/
├── checkpoints/float32/en-ru-uk/        # Downloaded base checkpoint & tokenizer
├── ner_init/                            # Output of surgical expansion
│   ├── model.safetensors                # Resized float32 weights
│   ├── config.json                      # Updated vocab_size
│   └── tokenizer/
│       ├── bpe.model                    # Extended SentencePiece proto (+24 tags)
│       ├── tokens.txt                   # Icefall/k2 token ID map
│       └── tokens.json                  # JSON token list
└── data/
    ├── raw_synthetic/                   # Generated .wav (16kHz mono) + metadata.jsonl
    ├── raw_real_tagged/                 # Teacher-tagged LibriSpeech/CommonVoice
    ├── manifests/
    │   ├── train_synth_cuts.jsonl.gz
    │   ├── train_real_cuts.jsonl.gz
    │   └── valid_cuts.jsonl.gz
    └── mix.json                         # Dataset mixture ratios
```

---

## 3. Universal 12-Tag Ontology Specification

All 24 tokens MUST be registered as `USER_DEFINED` pieces in SentencePiece so they are tokenized as atomic IDs and never split into subwords like `[`, `PER`, `]`.

```python
UNIVERSAL_TAGS: list[str] = [
    "[PER]", "[/PER]", "[ORG]", "[/ORG]", "[LOC]", "[/LOC]",
    "[DATE]", "[/DATE]", "[TIME]", "[/TIME]", "[MONEY]", "[/MONEY]",
    "[NUM]", "[/NUM]", "[PHONE]", "[/PHONE]", "[EMAIL]", "[/EMAIL]",
    "[ITEM]", "[/ITEM]", "[ACTION]", "[/ACTION]", "[MISC]", "[/MISC]",
]
```

### Annotation Rules (Strict)
1. **No Nested Tags:** `[ORG] [PER] Dr. Verma [/PER] Clinic [/ORG]` is strictly forbidden. Always emit flat, non-overlapping spans.
2. **Preserve Native Casing & Punctuation:** Keep TinyASR's native punctuation outside the tags (e.g., `[MONEY] 500 rupees [/MONEY].`).
3. **Whitespace Normalization:** Always place a single space before `[TAG]` (unless start-of-string) and after `[/TAG]` (unless followed by punctuation).

---

## 4. Synthetic & Real Data Pipeline Design

### 4.1 Synthetic Utterance Generation (80% of Training Data)
* **Step 1 (Text Generation):** Prompt an offline LLM to generate diverse conversational utterances across 5+ domains (healthcare, banking, food delivery, travel, reminders).
* **Step 2 (Tag Validation Gate):** Run a deterministic regex validator over every generated transcript to reject:
  * Unbalanced or unclosed tags.
  * Unknown tags not in `UNIVERSAL_TAGS`.
  * Nested tags.
* **Step 3 (Multi-Speaker TTS Synthesis):** Strip tags to get clean text for TTS synthesis (e.g., Kokoro / Piper / XTTS), generating `16 kHz, 16-bit PCM mono WAV`.
* **Step 4 (Acoustic Augmentation):** Apply random speed perturbation ($0.9\times, 1.0\times, 1.1\times$), additive background noise (SNR $10\text{--}25\text{ dB}$), and Room Impulse Responses (RIR) to prevent overfitting to clean TTS audio.

### 4.2 Real Speech Anchoring (20% of Training Data)
* Sample 3,000–6,000 utterances from real speech corpora (LibriSpeech / CommonVoice / internal mic recordings).
* Run the same offline teacher LLM to insert the 12 universal tags into the ground-truth transcripts.
* **Validation:** Verify that stripping all `[TAG]` / `[/TAG]` markers from the tagged output yields the exact original transcript (character-for-character match).

### 4.3 Lhotse Manifest Schema
Each record in `train_*_cuts.jsonl.gz` is a standard Lhotse `MonoCut`:
```json
{
  "id": "synth_000142",
  "start": 0.0,
  "duration": 5.42,
  "channel": 0,
  "recording": {
    "id": "synth_000142",
    "sampling_rate": 16000,
    "num_samples": 86720,
    "duration": 5.42,
    "sources": [{"type": "file", "channels": [0], "source": "/abs/path/synth_000142.wav"}]
  },
  "supervisions": [
    {
      "id": "synth_000142",
      "recording_id": "synth_000142",
      "start": 0.0,
      "duration": 5.42,
      "text": "Transfer [MONEY] 5000 rupees [/MONEY] to [PER] Rahul [/PER]."
    }
  ]
}
```

---

## 5. Surgical Checkpoint Expansion Algorithm

Let $V_{\text{old}}$ be the original vocabulary size and $V_{\text{new}} = V_{\text{old}} + 24$.

1. **Tokenizer Update:**
   * Load `bpe.model` via `sentencepiece_model_pb2.ModelProto`.
   * Append each tag in `UNIVERSAL_TAGS` with `score = 0.0` and `type = USER_DEFINED`.
   * Write updated `bpe.model`, `tokens.txt` (`<piece> <id>`), and `tokens.json`.
2. **Tensor Resizing (`model.safetensors`):**
   * Iterate over all tensors $W$ in `model.safetensors`.
   * Match condition: `W.shape[0] == V_old` AND tensor key contains any of `("embedding", "output_linear", "lm_proj", "ctc_output", "classifier")`.
   * If `W.ndim == 2` (Weight matrix $\mathbb{R}^{V_{\text{old}} \times D}$):
     $$W_{\text{pad}} \sim \mathcal{N}\left(0,\; (0.5 \cdot \sigma(W))^2\right), \quad W_{\text{new}} = \text{concat}(W, W_{\text{pad}}, \text{dim}=0)$$
   * If `W.ndim == 1` (Bias vector $\mathbb{R}^{V_{\text{old}}}$):
     $$b_{\text{pad}} = \mathbf{0}^{24}, \quad b_{\text{new}} = \text{concat}(b, b_{\text{pad}}, \text{dim}=0)$$
3. **Config Sync:** Update `vocab_size` in `config.json` to $V_{\text{new}}$.

---

## 6. Actionable TODO Checklist

- [ ] **TODO 1.1:** Download `checkpoints/float32/en-ru-uk/*` and `train/*` from `TelegramMessenger/TinyASR`.
- [ ] **TODO 1.2:** Write `validate_tags.py` to enforce flat, balanced, valid tags and exact clean-text preservation.
- [ ] **TODO 1.3:** Generate 10,000+ synthetic tagged transcripts across 5 domains and synthesize 16 kHz mono WAVs with noise/RIR augmentation.
- [ ] **TODO 1.4:** Tag 3,000+ real speech utterances with the teacher LLM and pass them through `validate_tags.py`.
- [ ] **TODO 1.5:** Build Lhotse `.jsonl.gz` manifests (`train_synth_cuts`, `train_real_cuts`, `valid_cuts`) and verify audio durations (`1.0s <= duration <= 20.0s`).
- [ ] **TODO 1.6:** Run `extend_tinyasr_vocab.py` to produce `ner_init/model.safetensors` and `ner_init/tokenizer/`.
- [ ] **TODO 1.7 (Verification):** Load `ner_init/tokenizer/bpe.model` in Python and assert that `sp.encode("[PER] Rahul [/PER]", out_type=str)` returns `['[PER]', '▁Rahul', '▁', '[/PER]']` (tags are single atomic tokens).