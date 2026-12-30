# High-Level Design (HLD): Sub-50 MB On-Device Voice-to-JSON Extraction PoC

## 1. Executive Summary

This document defines the High-Level Design (HLD) for a lightweight, fully on-device **Voice-to-JSON** Proof of Concept (PoC) built on top of `TelegramMessenger/TinyASR`. The system accepts raw speech audio and an arbitrary runtime **JSON Schema**, and returns a strictly validated JSON object populated with entities extracted from the speech—all within a **hard total storage budget of under 50 MB** and **zero cloud or LLM dependencies**.

### 1.1 Core Design Constraints & Targets
| Constraint | Target Specification |
| :--- | :--- |
| **Total Model Footprint (Disk)** | `< 50 MB` (Target: **40–44 MB**) |
| **Compute Target** | 100% CPU / Edge (Mobile, Desktop, WebAssembly, Embedded Linux) |
| **Runtime Flexibility** | Arbitrary user-supplied JSON Schema at inference time |
| **Output Reliability** | 100% syntactically valid JSON conforming to schema types |
| **ASR Runtime Compatibility** | Native `dkaraush/tinyasr` `.tzf.gz` format (no custom C++/Rust kernel rewrites) |
| **End-to-End Latency** | `< 0.5s` for a 10-second audio clip on modern CPU |

### 1.2 Architectural Philosophy
Small neural models (`< 50 MB`) fail when asked to generate raw JSON syntax (`{`, `"`, `:`, `}`) directly—they waste capacity on structural tokens and frequently hallucinate malformed schemas. Furthermore, `TinyASR` is an audio-only Zipformer/Zapformer RNN-T transducer with no text prompt encoder to ingest a runtime schema.

To solve both problems cleanly under 50 MB, this PoC decouples **Acoustic Entity Detection** from **Dynamic Schema Binding**:
1. **Stage 1 (Acoustic + Universal NER):** Fine-tune `TinyASR` once with inline special entity boundary tokens (Option 1) using a **Universal 12-Tag Ontology**. It outputs a punctuated transcript with inline entity spans in a single pass (`~32–36 MB`).
2. **Stage 2 (Dynamic Schema Binder):** Use an INT8-quantized **Model2Vec** static embedding lookup table (`minishlab/potion-base-8M`, `~7.6 MB`) to semantically map the extracted contextual spans to any runtime JSON Schema field in `< 1 ms`.
3. **Stage 3 (Deterministic Coercer & Validator):** Apply rule-based normalization (spoken numbers, enums, booleans) and emit guaranteed-valid JSON (`~0 MB`).

---

## 2. High-Level System Architecture

### 2.1 System Flow Diagram

```text
+-------------------+       +-------------------------------------------------------+
|   Raw Audio PCM   |       |              Runtime JSON Schema                      |
| (16kHz, Mono)     |       |  (field names, descriptions, types, formats, enums)   |
+---------+---------+       +---------------------------+---------------------------+
          |                                             |
          v                                             |
+-------------------------------------------+           |
|  STAGE 1: Fine-Tuned TinyASR (.tzf.gz)    |           |
|  - Zipformer/Zapformer RNN-T (INT4)       |           |
|  - Extended SentencePiece (+24 tags)      |           |
|  - Footprint: ~32-36 MB                   |           |
+---------------------+---------------------+           |
                      |                                 |
                      v (Inline-Tagged Transcript)      |
+-------------------------------------------+           |
|  STAGE 2A: Deterministic Tag Parser       |           |
|  - Strips tags -> Clean Transcript        |           |
|  - Extracts Spans + Local Word Context    |           |
+---------------------+---------------------+           |
                      |                                 |
                      v (Spans + Context Windows)       v (Field Prompts + Types)
+-----------------------------------------------------------------------------------+
|  STAGE 2B: INT8 Static Embedding Schema Binder (Model2Vec potion-base-8M)         |
|  - Footprint: ~7.6 MB (.npz INT8 table + tokenizer.json)                          |
|  - Zero-transformer lookup + mean pool + L2 norm (< 1 ms CPU)                     |
|  - Computes [Fields x Spans] Cosine Similarity + Schema Type Compatibility Prior  |
|  - Global Assignment (Scalar 1-to-1 / Array 1-to-Many)                            |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v (Bound Field -> Raw Span Text)
+-----------------------------------------------------------------------------------+
|  STAGE 3: Deterministic Type Coercer, Fallback & JSON Validator                   |
|  - Spoken number parser (English + Indian Lakh/Crore)                             |
|  - Semantic Enum matcher & Boolean normalizer                                     |
|  - Optional untagged n-gram fallback for unfilled (null) fields                   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
                              +-----------------------+
                              |  Strict Validated JSON|
                              |  {transcript, data}   |
                              +-----------------------+
```

### 2.2 Storage & Latency Budget

| Component | Artifact Format | Disk Size | Peak RAM | CPU Latency (10s Audio) |
| :--- | :--- | :--- | :--- | :--- |
| **Fine-Tuned TinyASR** | `.tzf.gz` (INT4 weights) | ~32–36 MB | ~80–120 MB | ~200–350 ms |
| **Schema Binder Embedder** | `embeddings_int8.npz` + `tokenizer.json` | ~7.6 MB | ~15 MB | < 1 ms |
| **Parser, Coercer & Validator** | Pure Python / Rust logic | < 0.1 MB | < 5 MB | < 1 ms |
| **Total System** | **Self-contained Edge Bundle** | **~40–44 MB** | **~100–140 MB** | **~200–355 ms** |

---

## 3. Component 1: Inline-Tagged TinyASR (Acoustic & Universal NER)

### 3.1 Why Inline Special Tokens?
Alternative architectures—such as attaching an auxiliary BIO-tagging neural head to the Zipformer encoder—require modifying the `dkaraush/tinyasr` Rust/C runtime and `.tzf.gz` binary format. By encoding entities directly as **inline special tokens** in the SentencePiece vocabulary:
* **Zero runtime modifications** are needed; the fine-tuned model exports directly back to `.tzf.gz`.
* **Negligible size increase:** Adding 24 special tokens to the predictor embedding and joiner output matrices adds `< 50 KB` after INT4 quantization.
* **Acoustic-semantic synergy:** The transducer leverages prosody, pauses, and speaking rate directly when deciding entity boundaries.

### 3.2 Universal 12-Tag Ontology
Because `TinyASR` is fine-tuned once and must support *arbitrary* downstream schemas, it is trained on a domain-agnostic **Universal 12-Tag Ontology** (24 open/close tokens):

| Tag Pair | Semantic Coverage | Example Spans |
| :--- | :--- | :--- |
| `[PER] ... [/PER]` | People, titles, roles | `Priya Mehta`, `Dr. Verma` |
| `[ORG] ... [/ORG]` | Companies, banks, hospitals, institutions | `HDFC Bank`, `Apollo Clinic` |
| `[LOC] ... [/LOC]` | Cities, addresses, landmarks, rooms | `Indore`, `MG Road` |
| `[DATE] ... [/DATE]` | Absolute & relative dates | `next Friday`, `12th March` |
| `[TIME] ... [/TIME]` | Clock times, durations | `4 PM`, `30 minutes` |
| `[MONEY] ... [/MONEY]` | Currency amounts, prices, budgets | `two thousand rupees`, `$50` |
| `[NUM] ... [/NUM]` | Quantities, counts, IDs, ages | `three`, `order 402` |
| `[PHONE] ... [/PHONE]` | Phone numbers, extensions | `98260 12345` |
| `[EMAIL] ... [/EMAIL]` | Spoken email addresses | `rahul at gmail dot com` |
| `[ITEM] ... [/ITEM]` | Products, medicines, food, assets | `paracetamol`, `veg biryani` |
| `[ACTION] ... [/ACTION]` | User intents, verbs, operations | `appointment`, `transfer`, `cancel` |
| `[MISC] ... [/MISC]` | Symptoms, reasons, notes, other nouns | `skin allergy`, `urgent delivery` |

### 3.3 Surgical Vocabulary & Checkpoint Expansion
Training a new SentencePiece model from scratch invalidates pretrained decoder/joiner weights. Instead, the PoC uses **surgical expansion**:
1. Load the pretrained `bpe.model` protobuf from `TelegramMessenger/TinyASR` (`checkpoints/float32/<lang>/tokenizer/`).
2. Append the 24 tag strings as `USER_DEFINED` pieces so the tokenizer never splits them into subwords.
3. Regenerate `tokens.txt` and `tokens.json` and update `vocab_size` in `config.json`.
4. Load `model.safetensors`, locate vocabulary-indexed tensors (`embedding`, `output_linear`, `lm_proj`, `ctc_output`, `classifier`), and append 24 newly initialized rows (Gaussian noise scaled to `0.5 * std` of existing weights; zeros for bias vectors) while preserving all original token weights.

### 3.4 Training Data Strategy & Catastrophic Forgetting Prevention
* **Target Scale:** 10,000–30,000 tagged utterances (~15–40 hours of audio) for PoC viability.
* **Synthetic Bootstrapping (80%):** Generate diverse domain transcripts (healthcare, banking, e-commerce, scheduling, logistics) with inline tags using an LLM, then synthesize audio using multi-speaker TTS with speed perturbation, background noise, and room impulse responses (RIR).
* **Real Speech Anchoring (20%):** Take existing real speech datasets (e.g., LibriSpeech, CommonVoice, or internal mic recordings), run an offline teacher LLM to inject the same 12 universal tags into their transcripts, and mix them in `mix.json`. Tagging 100% of the training mixture ensures the model never gets conflicting supervision on when to emit tags.
* **Training & Export Pipeline:**
  1. Run `train/finetune.sh` starting from the surgically resized float32 checkpoint using Lhotse `.jsonl.gz` cut manifests.
  2. Average the best validation checkpoints (`averaged.safetensors`).
  3. Run `train/qat_and_export.sh` for Quantization-Aware Training (QAT) and INT4 export to `.tzf.gz`.

---

## 4. Component 2: INT8 Static Embedding Schema Binder

### 4.1 Model Selection: Why Model2Vec (`potion-base-8M`)?
A standard transformer encoder (even MiniLM or DistilBERT) requires 20–90 MB and incurs significant CPU latency. `minishlab/potion-base-8M` is a **Model2Vec** static embedding table distilled from a sentence transformer:
* **Architecture:** Pure token-ID lookup table (`29,528 tokens × 256 dimensions`) with mean pooling and L2 normalization. No attention layers, no matrix multiplications during encoding.
* **Quantization Math:**
  * Original FP32 size: $29,528 \times 256 \times 4\text{ bytes} \approx 30.2\text{ MB}$.
  * Per-row symmetric INT8 quantization: Store weights as `int8` ($1\text{ byte}$) plus a `float16` scale factor per row ($2\text{ bytes}$).
  * Compressed `.npz` size: **~7.6 MB** with virtually lossless cosine similarity.

### 4.2 Contextual Span Representation
A single transcript often contains multiple spans of the same universal tag (e.g., two `[PER]` spans: `Priya Mehta` and `Dr. Verma`). Matching only the raw span text cannot distinguish `patient_name` from `doctor_name`.

To resolve ambiguity, the Tag Parser extracts a **local context window** ($\pm 4$ words around each span):
* **Span 1 Context:** `"per appointment for Priya Mehta next Friday"`
* **Span 2 Context:** `"per 4 PM with Dr. Verma for a"`

Each schema field is converted into a descriptive prompt:
* **Field Prompt:** `"{field_name_with_spaces} {description} {format}"`
  * Example: `"patient name Name of the patient booking the visit"`

### 4.3 Scoring Matrix & Type Compatibility Prior
Let $F$ be the number of schema fields and $S$ be the number of extracted spans. The binder computes the normalized embedding matrices $\mathbf{E}_F \in \mathbb{R}^{F \times 256}$ and $\mathbf{E}_S \in \mathbb{R}^{S \times 256}$, then calculates the base cosine similarity matrix:

$$\mathbf{M}_{\text{sim}} = \mathbf{E}_F \mathbf{E}_S^T$$

To enforce schema type discipline, a **Type Compatibility Prior** $\mathbf{P}_{f,s}$ is added:

$$\mathbf{M}_{\text{score}}[f, s] = \mathbf{M}_{\text{sim}}[f, s] + \mathbf{P}_{f,s}$$

| Target JSON Schema Type / Format | Compatible TinyASR Tags | Match Bonus | Mismatch Penalty |
| :--- | :--- | :---: | :---: |
| `number`, `integer` | `MONEY`, `NUM` | `+0.25` | `-0.35` |
| `format: "date"` | `DATE` | `+0.25` | `-0.35` |
| `format: "time"` | `TIME` | `+0.25` | `-0.35` |
| `format: "email"` | `EMAIL` | `+0.25` | `-0.35` |
| `format: "phone"` | `PHONE` | `+0.25` | `-0.35` |
| `string` (generic) | All semantic tags | `0.00` | `0.00` |

### 4.4 Global Assignment Strategy
* Candidate pairs $(f, s)$ are filtered by a minimum confidence threshold ($\tau = 0.28$) and sorted by descending score (or solved optimally via the Hungarian algorithm / `linear_sum_assignment` for scalar fields).
* **Scalar Fields (`string`, `number`, `integer`, `boolean`):** Assigned 1-to-1; once a span is consumed, it cannot be reused by another field.
* **Array Fields (`type: "array"`):** Allowed to collect multiple matching spans above $\tau$.

---

## 5. Component 3: Deterministic Coercer, Fallback & Validator

### 5.1 Value Normalization & Coercion
Before populating the final JSON object, each bound span text is deterministically coerced to match its JSON Schema specification:
* **Numbers & Integers:** Strips currency symbols and commas; parses both digits (`"2,500"`) and spoken words—including English and Indian numbering units (`"two thousand rupees"` $\rightarrow$ `2000`, `"one lakh fifty thousand"` $\rightarrow$ `150000`).
* **Enums:** Embeds the raw span text and all allowed `enum` strings using the same INT8 embedder, selecting the highest-cosine option.
* **Booleans:** Maps affirmative/negative lexical cues (`yes/confirm/enable` $\rightarrow$ `true`, `no/cancel/disable` $\rightarrow$ `false`).

### 5.2 Zero-Shot Unseen Entity Fallback
If a user's schema requests a niche field that `TinyASR` did not wrap in any tag (leaving the field `null`), the system runs an optional **Fallback Pass**:
1. Extract untagged noun-phrase candidates (1-gram to 3-gram windows) from the clean transcript.
2. Score them against the remaining `null` schema fields using the INT8 embedder with a stricter threshold ($\tau_{\text{fallback}} = 0.45$).
3. Populate any high-confidence matches.

---

## 6. End-to-End Data Flow Walkthrough

### Input
* **Audio:** *"Book an appointment for Priya Mehta next Friday at 4 PM with Dr. Verma for a skin allergy, budget around two thousand rupees."*
* **Runtime Schema:**
  ```json
  {
    "type": "object",
    "properties": {
      "patient_name": {"type": "string", "description": "Name of the patient booking the visit"},
      "doctor_name": {"type": "string", "description": "Doctor or specialist to consult"},
      "appointment_date": {"type": "string", "format": "date", "description": "Scheduled date"},
      "appointment_time": {"type": "string", "format": "time", "description": "Scheduled time"},
      "reason": {"type": "string", "description": "Medical symptom, illness, or reason for visit"},
      "max_fee": {"type": "integer", "description": "Maximum budget or consultation fee"}
    }
  }
  ```

### Stage 1 Output (Fine-Tuned TinyASR `.tzf.gz`)
```text
Book an [ACTION] appointment [/ACTION] for [PER] Priya Mehta [/PER] [DATE] next Friday [/DATE] at [TIME] 4 PM [/TIME] with [PER] Dr. Verma [/PER] for a [MISC] skin allergy [/MISC], budget around [MONEY] two thousand rupees [/MONEY].
```

### Stage 2 Output (Tag Parser + INT8 Schema Binder)
* `patient_name` $\leftarrow$ `"Priya Mehta"` (matched via context `"appointment for Priya Mehta"`)
* `doctor_name` $\leftarrow$ `"Dr. Verma"` (matched via context `"with Dr. Verma"`)
* `appointment_date` $\leftarrow$ `"next Friday"` (boosted by `format: "date"` + `[DATE]`)
* `appointment_time` $\leftarrow$ `"4 PM"` (boosted by `format: "time"` + `[TIME]`)
* `reason` $\leftarrow$ `"skin allergy"` (matched via semantic similarity to `"medical symptom"`)
* `max_fee` $\leftarrow$ `"two thousand rupees"` (boosted by `type: "integer"` + `[MONEY]`)

### Stage 3 Output (Final Validated JSON)
```json
{
  "transcript": "Book an appointment for Priya Mehta next Friday at 4 PM with Dr. Verma for a skin allergy, budget around two thousand rupees.",
  "data": {
    "patient_name": "Priya Mehta",
    "doctor_name": "Dr. Verma",
    "appointment_date": "next Friday",
    "appointment_time": "4 PM",
    "reason": "skin allergy",
    "max_fee": 2000
  }
}
```

---

## 7. Multilingual & Regional Extensibility (Hindi / Hinglish)

`potion-base-8M` is English-only. To support Hindi, Hinglish, or other regional languages under the same 50 MB cap:
1. **Acoustic Layer:** Start from a multilingual `TinyASR` checkpoint (or fine-tune on Romanized Hinglish / Devanagari transcripts with the same ASCII `[TAG]` markers).
2. **Schema Binder Layer:** Use `model2vec.distill.distill()` on `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, pruned to a 15,000-token domain vocabulary at 128 dimensions, then quantize to INT8.
   * Resulting size: $15,000 \times 128 \times 1\text{ byte} \approx \mathbf{1.9\text{ MB}}$—well within the budget.

---

## 8. Non-Functional Requirements, Risks & Mitigations

| Risk / Limitation | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **ASR WER Degradation** after adding 24 special tokens | Slightly worse base transcription | Mix 20–30% real general-domain speech into `mix.json`; use low learning rate during fine-tuning. |
| **Malformed/Unclosed Tags** from RNN-T decoding | Regex misses an entity span | Add a forgiving parser fallback that auto-closes dangling `[TAG]` tokens at punctuation boundaries. |
| **Nested JSON Schemas** (e.g., array of objects) | Flat binder only maps top-level fields | Flatten dot-notation paths (`user.name`, `user.phone`) before binding and reconstruct nested objects afterward. |
| **Licensing Compliance** | Commercial distribution risk | `TelegramMessenger/TinyASR` is **Apache 2.0** on GitHub, whereas the older `crates.io` release is GPL-3.0. Build directly from the Apache 2.0 GitHub source. |

---

## 9. PoC Implementation Roadmap & Verification Plan

### 9.1 Execution Phases
* **Phase 1 (Data & Vocab Prep):** Build synthetic TTS + LLM tagging pipeline (10K utterances across 3 test domains); run `extend_tinyasr_vocab.py` to generate `ner_init/model.safetensors`.
* **Phase 2 (Model Training & QAT):** Run `train/finetune.sh` and `train/qat_and_export.sh`; verify exported `.tzf.gz` loads cleanly in `dkaraush/tinyasr` and weighs `< 38 MB`.
* **Phase 3 (Binder & Coercer Integration):** Export `potion-base-8M` to INT8 `.npz` (`~7.6 MB`); integrate `VoiceSchemaExtractor` with TinyASR C-API / Rust bindings.
* **Phase 4 (Evaluation & Optimization):** Benchmark on 500 held-out real-voice test utterances across 5 unseen JSON schemas.

### 9.2 Success Criteria (KPIs)
* **Total Bundle Size:** `< 45 MB` (strictly `< 50 MB`).
* **JSON Schema Validity Rate:** `100%`.
* **Clean Transcript WER Delta:** `< +1.5%` absolute compared to base `TinyASR`.
* **Universal Span F1 Score:** `>= 0.85` on held-out real audio.
* **End-to-End Slot-Filling Accuracy (Unseen Schemas):** `>= 0.80` exact/coerced match.