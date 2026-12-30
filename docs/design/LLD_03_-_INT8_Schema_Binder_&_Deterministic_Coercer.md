# LLD 03: INT8 Static Embedding Schema Binder & Deterministic Coercer

## 1. Scope & Objectives
This LLD covers **Phase 3** of the PoC:
1. Quantizing `minishlab/potion-base-8M` from 30.2 MB FP32 to a **~7.6 MB INT8** lookup table.
2. Implementing a **forgiving tag parser** that handles both well-formed and malformed RNN-T tag emissions.
3. Implementing the **Contextual Span-to-Schema Binder**, **Type Compatibility Prior**, **Deterministic Coercer**, and **Untagged N-Gram Fallback**.

---

## 2. Artifact Layout (`potion_int8/`)

```text
potion_int8/
├── embeddings_int8.npz    # Compressed INT8 matrix [29528, 256] + float16 scales [29528, 1] (~7.4 MB)
└── tokenizer.json         # HuggingFace fast tokenizer JSON (~0.2 MB)
```

---

## 3. Per-Row Symmetric INT8 Quantization Spec

For each token row vector $\mathbf{v}_i \in \mathbb{R}^{256}$ in `model.safetensors`:
1. Compute scale:
   $$s_i = \frac{\max(|\mathbf{v}_i|)}{127.0}$$
   (If $s_i = 0$, set $s_i = 1.0$ to prevent division by zero.)
2. Quantize:
   $$\mathbf{q}_i = \text{clip}\left(\text{round}\left(\frac{\mathbf{v}_i}{s_i}\right), -127, 127\right) \in \mathbb{Z}_8^{256}$$
3. Store `emb_int8` (`int8`) and `scales` (`float16`).
4. **Inference Dequantization:** For input token IDs $T = \{t_1, \dots, t_k\}$:
   $$\mathbf{e} = \frac{1}{|T|} \sum_{t \in T} \left(\text{float32}(\mathbf{q}_t) \cdot \text{float32}(s_t)\right), \quad \hat{\mathbf{e}} = \frac{\mathbf{e}}{\max(\|\mathbf{e}\|_2, 10^{-8})}$$

---

## 4. Forgiving Tag Parser Specification

Because RNN-T decoding can occasionally drop a closing tag (`[/PER]`) under heavy noise, the parser MUST implement a two-step sanitization pass:
1. **Auto-Close Dangling Tags:** If an opening tag `[TAG]` is encountered without a matching `[/TAG]` before the next `[` or sentence punctuation (`.`, `,`, `?`), automatically insert `[/TAG]` right before that boundary.
2. **Strip Orphan Closing Tags:** Remove any stray `[/TAG]` that has no preceding opening tag.
3. **Context Extraction:** For each valid `ExtractedSpan(tag, text, start_char, end_char)`, extract $\pm 4$ words from the clean transcript to populate `span.context`.

---

## 5. Schema Flattening & Binder Algorithm

### 5.1 Nested Schema Flattening
To support nested JSON Schemas (e.g., `{"user": {"name": ..., "phone": ...}}`):
* Recursively flatten `properties` into dot-notation paths (`user.name`, `user.phone`) before scoring.
* Reconstruct the nested dictionary structure after coercion.

### 5.2 Scoring Matrix & Assignment
1. **Field Prompt Construction:**
   `prompt(f) = f"{f.path.replace('.', ' ').replace('_', ' ')} {f.description} {f.format}"`
2. **Span Prompt Construction:**
   `prompt(s) = f"{s.tag.lower()} {s.context}"`
3. **Similarity + Type Prior:**
   $$\mathbf{M}_{\text{score}}[f, s] = (\hat{\mathbf{E}}_F \hat{\mathbf{E}}_S^T)[f, s] + \mathbf{P}_{f,s}$$
   where $\mathbf{P}_{f,s} \in \{+0.25, 0.0, -0.35\}$ based on the HLD Type Compatibility Table.
4. **Assignment:**
   * Filter pairs where $\mathbf{M}_{\text{score}}[f, s] \ge \tau$ ($\tau = 0.28$).
   * Sort descending by score (or use `scipy.optimize.linear_sum_assignment` for optimal 1-to-1 scalar matching).
   * Scalar fields consume 1 span; `array` fields accumulate all matching spans above $\tau$.

---

## 6. Deterministic Type Coercer & Fallback

### 6.1 Coercion Rules
| Schema Type | Logic |
| :--- | :--- |
| `integer` / `number` | Regex extract digits (`-?\d+(?:\.\d+)?`); if none, run spoken-number parser supporting English (`hundred`, `thousand`, `million`) and Indian (`lakh`, `crore`) units. Cast to `int` or `float`. |
| `enum` | Encode `[raw_span, *enum_values]` with `Int8StaticEmbedder`; return `enum_values[argmax(cosine_sim)]`. |
| `boolean` | Match affirmative (`yes`, `true`, `confirm`, `enable`) $\rightarrow$ `True`; negative (`no`, `false`, `cancel`, `disable`) $\rightarrow$ `False`. |
| `string` | Return trimmed `raw_span`. |

### 6.2 Zero-Shot Untagged N-Gram Fallback
For any schema field that remains `null` after Stage 2:
1. Identify untagged token regions in `clean_text`.
2. Generate 1-gram, 2-gram, and 3-gram candidate phrases (excluding stopwords).
3. Score candidates against remaining `null` field prompts using `Int8StaticEmbedder`.
4. Accept the highest-scoring candidate if cosine similarity $\ge \tau_{\text{fallback}}$ (`0.45`).

---

## 7. Actionable TODO Checklist

- [ ] **TODO 3.1:** Run `export_int8_potion()` and verify `potion_int8/` total size is `<= 8.0 MB`.
- [ ] **TODO 3.2:** Implement `ForgivingTagParser` with unit tests for valid tags, unclosed tags, and orphan closing tags.
- [ ] **TODO 3.3:** Implement nested JSON Schema flattener and reconstructor.
- [ ] **TODO 3.4:** Implement `VoiceSchemaExtractor` (scoring matrix, type prior, scalar/array assignment).
- [ ] **TODO 3.5:** Implement `parse_spoken_number()` with unit tests covering digits, decimals, `"two thousand"`, and `"one lakh fifty thousand"`.
- [ ] **TODO 3.6:** Implement the untagged n-gram fallback pass and tune $\tau$ (`0.28`) and $\tau_{\text{fallback}}$ (`0.45`) on a dev set of 50 schemas.