# LLD 04: End-to-End Runtime Integration, Packaging & Evaluation

## 1. Scope & Objectives
This LLD covers **Phase 4** of the PoC:
1. Integrating the fine-tuned `TinyASR` `.tzf.gz` runtime (`dkaraush/tinyasr`) with the `VoiceSchemaExtractor` into a unified `extract(audio, schema) -> dict` API.
2. Enforcing the **< 50 MB** total bundle budget via automated packaging checks.
3. Building an automated **Evaluation Harness** to measure Clean WER, Universal Span F1, Slot-Filling Accuracy, and Latency.

---

## 2. Unified Runtime API Contract

### 2.1 Public Interface (Python / Rust FFI)

```python
class VoiceToJsonEngine:
    def __init__(self, tinyasr_model_path: str, potion_int8_dir: str) -> None:
        """
        Loads:
          1. TinyASR native C-API / Rust shared library (.so/.dylib/.dll) with .tzf.gz
          2. Int8StaticEmbedder (~7.6 MB)
        """

    def extract(
        self,
        audio_pcm_16k: np.ndarray,   # float32 mono PCM in [-1.0, 1.0]
        schema: dict[str, Any],      # Standard JSON Schema (draft-07+)
        enable_fallback: bool = True
    ) -> dict[str, Any]:
        """
        Returns:
          {
            "transcript": str,       # Clean, punctuated transcript
            "data": dict[str, Any],  # Schema-validated extracted JSON
            "meta": {
              "asr_ms": float,
              "bind_ms": float,
              "raw_spans": list[dict]
            }
          }
        """
```

### 2.2 Audio Preprocessing Requirements
* **Sample Rate:** Strictly `16,000 Hz`. Resample any incoming audio (e.g., 44.1 kHz / 48 kHz) via linear/polyphase resampling before passing to TinyASR.
* **Channels:** Mono (downmix stereo by averaging channels).
* **VAD / Chunking:** For audio longer than `30 seconds`, split on silence boundaries (e.g., energy-based VAD) and concatenate tagged transcripts before running Stage 2.

---

## 3. Packaging & Budget Verification (< 50 MB Gate)

Create a single release bundle directory `dist/voice2json_bundle/`:

```text
dist/voice2json_bundle/
├── tinyasr_ner_int4.tzf.gz      # Target: 32 - 36 MB
├── potion_int8/
│   ├── embeddings_int8.npz      # Target: ~7.4 MB
│   └── tokenizer.json           # Target: ~0.2 MB
└── manifest.json                # Version, checksums, license notice (Apache 2.0)
```

### Automated Size Gate Script
CI/build script MUST fail if total bundle size exceeds 50 MB (`52,428,800` bytes):
```bash
TOTAL_BYTES=$(du -sb dist/voice2json_bundle | awk '{print $1}')
MAX_BYTES=52428800
if [ "$TOTAL_BYTES" -gt "$MAX_BYTES" ]; then
  echo "FAIL: Bundle size ($TOTAL_BYTES bytes) exceeds 50 MB limit!"
  exit 1
fi
echo "PASS: Bundle size is $((TOTAL_BYTES / 1048576)) MB."
```

---

## 4. Automated Evaluation Harness

Evaluate the full pipeline on a held-out benchmark of **500 real-voice utterances** paired with **5 unseen JSON Schemas** (domains not explicitly named in training).

### 4.1 Metrics & Formulas

1. **Clean Transcript WER (Word Error Rate):**
   Strip all `[TAG]` / `[/TAG]` markers from predicted and ground-truth transcripts:
   $$\text{WER} = \frac{S + D + I}{N}$$
   * **Gate:** $\Delta\text{WER} \le +1.5\%$ absolute compared to base untagged `TinyASR`.

2. **Universal Span F1 (Stage 1 Quality):**
   Exact match on `(tag_type, normalized_span_text)`:
   $$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
   * **Gate:** $\text{F1} \ge 0.85$.

3. **End-to-End Slot-Filling Accuracy (Stage 2 + 3 Quality):**
   Compare each schema field in `pred["data"]` against `gold["data"]` (exact match for numbers/booleans/enums; normalized string match or token F1 $\ge 0.8$ for free-text strings).
   * **Gate:** Slot Accuracy $\ge 0.80$ on unseen schemas.

4. **JSON Schema Validity Rate:**
   Validate every output against the input schema using `jsonschema.validate()`.
   * **Gate:** `100.0%` valid.

5. **Latency & Memory:**
   Measure p50 and p95 wall-clock latency (`asr_ms + bind_ms`) and peak RSS memory on a standard CPU (no GPU).
   * **Gate:** p95 `< 500 ms` per 10s audio clip; peak RAM `< 150 MB`.

---

## 5. Actionable TODO Checklist

- [ ] **TODO 4.1:** Build `dkaraush/tinyasr` from the Apache 2.0 GitHub source and expose the C-API / Python `ctypes` wrapper.
- [ ] **TODO 4.2:** Implement `VoiceToJsonEngine` combining audio resampling, TinyASR decoding, and `VoiceSchemaExtractor`.
- [ ] **TODO 4.3:** Add `jsonschema` validation wrapper and structured `meta` timing telemetry.
- [ ] **TODO 4.4:** Assemble `dist/voice2json_bundle/` and run the `< 50 MB` automated size gate.
- [ ] **TODO 4.5:** Curate the 500-utterance held-out real-voice test set across 5 unseen JSON schemas.
- [ ] **TODO 4.6:** Run `eval_harness.py` and generate the final PoC benchmark report (WER, Span F1, Slot Accuracy, p95 Latency, Peak RAM).