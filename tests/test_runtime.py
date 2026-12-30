"""Unit tests for LLD 04 runtime integration, packaging, and evaluation harness."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.binder.extractor import VoiceSchemaExtractor
from src.runtime.audio import (
    DEFAULT_MAX_CHUNK_SEC,
    TARGET_SAMPLE_RATE,
    chunk_audio_vad,
    preprocess_audio,
)
from src.runtime.engine import VALIDATION_MODE, VoiceToJsonEngine, validate_output
from src.runtime.eval_harness import (
    compute_slot_accuracy,
    compute_span_f1,
    compute_wer,
    evaluate_dataset,
    render_markdown_report,
    token_f1,
    validate_json_schema,
)
from src.runtime.tinyasr_ffi import (
    DEFAULT_LIB_PATH,
    EXPECTED_C_API_VERSION,
    ASRBackend,
    MockASRBackend,
    TinyASRFFI,
    _join_words,
    _resolve_vad_path,
    load_tinyasr_library,
    probe_library_version,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


# ---------------------------------------------------------------------------
# Audio preprocessing & VAD chunking
# ---------------------------------------------------------------------------


def test_preprocess_audio_downmix_and_normalize_int16() -> None:
    samples = 1600
    left = np.full(samples, 16384, dtype=np.int16)   # +0.5
    right = np.full(samples, -16384, dtype=np.int16)  # -0.5
    stereo_ch_last = np.stack([left, right], axis=-1)
    out = preprocess_audio(stereo_ch_last, sample_rate=16000)
    assert out.dtype == np.float32
    assert out.shape == (samples,)
    assert out.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out, 0.0, atol=1e-6)

    # Channels-first (2, samples)
    stereo_ch_first = np.stack([left, left], axis=0)
    out_cf = preprocess_audio(stereo_ch_first, sample_rate=16000)
    assert out_cf.shape == (samples,)
    np.testing.assert_allclose(out_cf, 0.5, atol=1e-4)

    # Full-scale int16 range
    extrema = np.array([-32768, 0, 32767], dtype=np.int16)
    norm16 = preprocess_audio(extrema, sample_rate=16000)
    assert norm16.dtype == np.float32
    assert norm16[0] == pytest.approx(-1.0, abs=1e-6)
    assert norm16[1] == pytest.approx(0.0, abs=1e-6)
    assert norm16[2] == pytest.approx(32767 / 32768, abs=1e-5)


def test_preprocess_audio_normalize_int32() -> None:
    arr = np.array([-2147483648, 0, 1073741824], dtype=np.int32)
    out = preprocess_audio(arr, sample_rate=16000)
    assert out.dtype == np.float32
    assert out[0] == pytest.approx(-1.0, abs=1e-6)
    assert out[1] == pytest.approx(0.0, abs=1e-6)
    assert out[2] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("src_sr", [48000, 44100])
def test_preprocess_audio_resamples_to_16khz(src_sr: int) -> None:
    duration_sec = 0.5
    t = np.arange(int(src_sr * duration_sec), dtype=np.float32) / src_sr
    sine = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    out = preprocess_audio(sine, sample_rate=src_sr)
    assert out.dtype == np.float32
    assert out.ndim == 1
    expected_len = round(duration_sec * TARGET_SAMPLE_RATE)
    assert abs(out.shape[0] - expected_len) <= 1


def test_preprocess_audio_edge_cases() -> None:
    empty = preprocess_audio(np.zeros((0, 2), dtype=np.float32), sample_rate=48000)
    assert empty.shape == (0,)
    assert empty.dtype == np.float32

    with pytest.raises(ValueError):
        preprocess_audio(np.zeros(10, dtype=np.float32), sample_rate=0)
    with pytest.raises(ValueError):
        preprocess_audio(np.zeros((2, 2, 10), dtype=np.float32), sample_rate=16000)


def test_chunk_audio_vad_short_returns_single_chunk() -> None:
    audio = np.ones(16000 * 10, dtype=np.float32) * 0.1
    chunks = chunk_audio_vad(audio, max_chunk_sec=DEFAULT_MAX_CHUNK_SEC)
    assert len(chunks) == 1
    np.testing.assert_array_equal(chunks[0], audio)

    exact = np.ones(16000 * 30, dtype=np.float32) * 0.1
    exact_chunks = chunk_audio_vad(exact, max_chunk_sec=30.0)
    assert len(exact_chunks) == 1


def test_chunk_audio_vad_splits_at_silence_and_respects_max() -> None:
    sr = 16000
    max_sec = 30.0
    max_samples = int(max_sec * sr)
    rng = np.random.default_rng(42)

    # 65s of speech-like noise with explicit silence pockets near 28s and 56s
    audio = (rng.standard_normal(sr * 65) * 0.25).astype(np.float32)
    sil1_start, sil1_end = int(27.5 * sr), int(28.5 * sr)
    sil2_start, sil2_end = int(55.5 * sr), int(56.5 * sr)
    audio[sil1_start:sil1_end] = 0.0
    audio[sil2_start:sil2_end] = 0.0

    chunks = chunk_audio_vad(audio, max_chunk_sec=max_sec, sample_rate=sr)
    assert len(chunks) == 3
    for chunk in chunks:
        assert 0 < chunk.shape[0] <= max_samples

    # First boundary should fall inside the first silence window [27.5s, 28.5s]
    assert sil1_start <= chunks[0].shape[0] <= sil1_end
    # Second cumulative boundary should fall inside [55.5s, 56.5s]
    cum2 = chunks[0].shape[0] + chunks[1].shape[0]
    assert sil2_start <= cum2 <= sil2_end
    # Exact lossless partition
    np.testing.assert_array_equal(np.concatenate(chunks), audio)


# ---------------------------------------------------------------------------
# Bundle size check & packaging scripts
# ---------------------------------------------------------------------------


def test_check_bundle_size_pass_and_fail(tmp_path: Path) -> None:
    script = SCRIPTS_DIR / "check_bundle_size.sh"
    assert script.is_file()

    small_dir = tmp_path / "small"
    small_dir.mkdir()
    (small_dir / "tiny.bin").write_bytes(b"a" * 1024)
    res_ok = subprocess.run(
        [str(script), str(small_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert "PASS" in res_ok.stdout

    big_dir = tmp_path / "big"
    big_dir.mkdir()
    big_file = big_dir / "huge.bin"
    with big_file.open("wb") as fh:
        fh.truncate(52428800)  # Exact 50 MiB limit -> must FAIL strictly < 50 MB
    res_fail = subprocess.run(
        [str(script), str(big_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_fail.returncode != 0
    assert "FAIL" in res_fail.stderr


def test_package_bundle_manifest_checksums_and_gate(tmp_path: Path) -> None:
    script = SCRIPTS_DIR / "package_bundle.sh"
    assert script.is_file()

    tzf = tmp_path / "model.tzf.gz"
    tzf.write_bytes(b"fake-int4-tzf-payload")

    potion_dir = tmp_path / "potion_src"
    potion_dir.mkdir()
    emb_bytes = b"fake-embeddings-npz"
    tok_bytes = b'{"version":"1.0"}'
    (potion_dir / "embeddings_int8.npz").write_bytes(emb_bytes)
    (potion_dir / "tokenizer.json").write_bytes(tok_bytes)

    vad = tmp_path / "silero_vad.onnx.gz"
    vad.write_bytes(b"fake-silero-vad-payload")

    out_dir = tmp_path / "dist" / "voice2json_bundle"
    res = subprocess.run(
        [
            str(script),
            "--tzf",
            str(tzf),
            "--potion-dir",
            str(potion_dir),
            "--vad",
            str(vad),
            "--out-dir",
            str(out_dir),
            "--version",
            "0.2.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    assert (out_dir / "tinyasr_ner_int4.tzf.gz").is_file()
    assert (out_dir / "potion_int8" / "embeddings_int8.npz").is_file()
    assert (out_dir / "potion_int8" / "tokenizer.json").is_file()
    assert (out_dir / "silero_vad.onnx.gz").is_file()
    assert (
        _resolve_vad_path(out_dir / "tinyasr_ner_int4.tzf.gz", None)
        == out_dir / "silero_vad.onnx.gz"
    )

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == "0.2.0"
    assert manifest["license"] == "Apache-2.0"
    assert "Apache License 2.0" in manifest["license_notice"]
    assert "MIT License" in manifest["license_notice"]
    assert manifest["third_party_licenses"] == {"silero_vad.onnx.gz": "MIT"}
    assert manifest["size_limit_bytes"] == 52428800
    assert manifest["components"]["silero_vad.onnx.gz"]["license"] == "MIT"

    for rel, meta in manifest["components"].items():
        data = (out_dir / rel).read_bytes()
        assert meta["size_bytes"] == len(data)
        assert meta["sha256"] == hashlib.sha256(data).hexdigest()

    # Auto-discovery mode when --vad is omitted
    default_vad = REPO_ROOT / "tinyasr_work" / "tinyasr_native" / "models" / "silero_vad.onnx.gz"
    if default_vad.is_file():
        auto_out = tmp_path / "dist" / "auto_bundle"
        res_auto = subprocess.run(
            [
                str(script),
                "--tzf",
                str(tzf),
                "--potion-dir",
                str(potion_dir),
                "--out-dir",
                str(auto_out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_auto.returncode == 0, res_auto.stdout + res_auto.stderr
        assert (auto_out / "silero_vad.onnx.gz").is_file()
        auto_manifest = json.loads((auto_out / "manifest.json").read_text(encoding="utf-8"))
        assert auto_manifest["components"]["silero_vad.onnx.gz"]["sha256"] == hashlib.sha256(
            default_vad.read_bytes()
        ).hexdigest()

    # Over-limit bundle fails size gate
    oversized_tzf = tmp_path / "big.tzf.gz"
    with oversized_tzf.open("wb") as fh:
        fh.truncate(52428801)
    bad_out = tmp_path / "bad_bundle"
    res_bad = subprocess.run(
        [
            str(script),
            "--tzf",
            str(oversized_tzf),
            "--potion-dir",
            str(potion_dir),
            "--vad",
            str(vad),
            "--out-dir",
            str(bad_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0


# ---------------------------------------------------------------------------
# TinyASR FFI wrapper & MockASRBackend
# ---------------------------------------------------------------------------


def test_tinyasr_ffi_error_handling(tmp_path: Path) -> None:
    missing_lib = tmp_path / "nope.so"
    with pytest.raises(FileNotFoundError, match="build_tinyasr_native.sh"):
        load_tinyasr_library(missing_lib)

    missing_model = tmp_path / "missing.tzf.gz"
    with pytest.raises(FileNotFoundError, match="model file not found"):
        TinyASRFFI(missing_model)

    fake_model = tmp_path / "fake.tzf"
    fake_model.write_bytes(b"not-a-valid-tzf")
    with pytest.raises(FileNotFoundError, match="Silero VAD"):
        TinyASRFFI(fake_model, vad_path=tmp_path / "no_vad.onnx")


def test_tinyasr_real_shared_library_loads_and_rejects_corrupt_model(tmp_path: Path) -> None:
    if not DEFAULT_LIB_PATH.is_file():
        pytest.skip("libtinyasr.so not built in tinyasr_work/tinyasr_native/build/")

    assert probe_library_version(DEFAULT_LIB_PATH) == EXPECTED_C_API_VERSION

    # Confirm invalid model fails cleanly with RuntimeError instead of crashing
    bad_model = tmp_path / "corrupt.tzf"
    bad_vad = tmp_path / "corrupt.onnx"
    bad_model.write_bytes(b"not-a-tzf")
    bad_vad.write_bytes(b"not-an-onnx")
    with pytest.raises(RuntimeError, match="tinyasr_load failed"):
        TinyASRFFI(bad_model, lib_path=DEFAULT_LIB_PATH, vad_path=bad_vad)


def test_mock_asr_backend_and_join_words() -> None:
    backend = MockASRBackend(["first [PER] Alice [/PER]", "second [LOC] Paris [/LOC]"])
    assert isinstance(backend, ASRBackend)
    assert backend.transcribe(np.zeros(160, dtype=np.float32)) == "first [PER] Alice [/PER]"
    assert backend.transcribe(np.zeros(320, dtype=np.float32)) == "second [LOC] Paris [/LOC]"
    assert backend.calls == 2
    assert backend.chunk_lengths == [160, 320]

    cb_backend = MockASRBackend(lambda pcm: f"len={len(pcm)}")
    assert cb_backend.transcribe(np.zeros(50, dtype=np.float32)) == "len=50"

    assert _join_words([
        {"text": "Hello,"},
        {"text": "world"},
        {"text": "!", "join": True},
    ]) == "Hello, world!"


# ---------------------------------------------------------------------------
# VoiceToJsonEngine
# ---------------------------------------------------------------------------


class _KeywordStubEmbedder:
    """Deterministic unit-vector stub embedder for testing real VoiceSchemaExtractor."""

    _GROUPS = (
        ("name", "person", "per"),
        ("amount", "money"),
        ("city", "location", "loc"),
        ("date",),
        ("email",),
        ("phone",),
        ("item",),
    )

    def encode(self, texts: list[str]) -> np.ndarray:
        dim = len(self._GROUPS) + 1
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = set((text or "").lower().replace("_", " ").split())
            hit = False
            for j, group in enumerate(self._GROUPS):
                if any(kw in tokens for kw in group):
                    mat[i, j] = 1.0
                    hit = True
            if not hit:
                mat[i, -1] = 1.0
            norm = float(np.linalg.norm(mat[i]))
            if norm > 0:
                mat[i] /= norm
        return mat


def test_validate_output_optional_nulls_vs_required() -> None:
    schema = {
        "type": "object",
        "properties": {
            "person_name": {"type": "string"},
            "notes": {"type": "string"},
            "nullable_tag": {"type": ["string", "null"]},
        },
        "required": ["person_name"],
    }

    ok, strict_ok, errs = validate_output(
        {"person_name": "Alice", "notes": None, "nullable_tag": None}, schema
    )
    assert ok is True
    assert strict_ok is False  # notes is non-nullable string in raw schema
    assert errs == []

    bad_req, _, req_errs = validate_output(
        {"person_name": None, "notes": None, "nullable_tag": None}, schema
    )
    assert bad_req is False
    assert any("person_name" in e for e in req_errs)

    both_ok, both_strict, both_errs = validate_output(
        {"person_name": "Alice", "nullable_tag": None}, schema
    )
    assert both_ok is True
    assert both_strict is True
    assert both_errs == []


def test_engine_end_to_end_with_real_extractor_and_chunking(tmp_path: Path) -> None:
    schema = {
        "type": "object",
        "properties": {
            "person_name": {"type": "string", "description": "person name"},
            "city": {"type": "string", "description": "city location"},
        },
        "required": ["person_name"],
    }

    mock_asr = MockASRBackend(
        [
            "Book for [PER] Alice Smith [/PER]",
            "heading to [LOC] Berlin [/LOC]",
        ]
    )
    extractor = VoiceSchemaExtractor(_KeywordStubEmbedder(), threshold=0.2, fallback_threshold=0.5)
    engine = VoiceToJsonEngine(
        tmp_path / "unused.tzf.gz",
        tmp_path / "unused_potion",
        asr_backend=mock_asr,
        extractor=extractor,
    )

    # Create 40s audio at 48 kHz (stereo int16) -> downmixed, resampled, split into 2 chunks
    sr = 48000
    stereo_int16 = np.full((sr * 40, 2), 1000, dtype=np.int16)
    stereo_int16[sr * 27 : sr * 28, :] = 0

    result = engine.extract(stereo_int16, schema, sample_rate=sr, enable_fallback=False)
    assert set(result.keys()) == {"transcript", "data", "meta"}
    assert "Alice Smith" in result["transcript"]
    assert "Berlin" in result["transcript"]
    assert "[" not in result["transcript"]
    assert result["data"]["person_name"] == "Alice Smith"
    assert result["data"]["city"] == "Berlin"

    meta = result["meta"]
    assert meta["num_chunks"] == 2
    assert mock_asr.calls == 2
    assert meta["asr_ms"] >= 0.0
    assert meta["bind_ms"] >= 0.0
    assert meta["total_ms"] >= meta["asr_ms"]
    assert len(meta["raw_spans"]) == 2
    assert meta["schema_valid"] is True
    assert meta["strict_schema_valid"] is True
    assert meta["validation_mode"] == VALIDATION_MODE
    assert meta["validation_errors"] == []


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------


def test_eval_metrics_unit() -> None:
    # WER strips universal tags cleanly
    assert compute_wer("Send 50 dollars to Alice", "Send [MONEY] 50 dollars [/MONEY] to [PER] Alice [/PER]") == 0.0
    assert compute_wer("one two three four", "one two X four") == pytest.approx(0.25)

    # Span F1 exact match on (tag_type, normalized_text) with multiset duplicates
    ref = "Pay [PER] Alice [/PER] and [PER] Alice [/PER] at [LOC] Paris, [/LOC]"
    hyp = "Pay [PER] alice [/PER] at [LOC] Paris [/LOC]"
    # tp=2 (1x PER alice, 1x LOC paris), fp=0, fn=1 -> F1 = 4/5 = 0.8
    assert compute_span_f1(ref, hyp) == pytest.approx(0.8)

    # Token F1 & Slot Accuracy (recursive nested dicts, bool vs int, float tol, enum)
    assert token_f1("New York City", "new york city hall") == pytest.approx(6 / 7)
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "active": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["fast", "slow"]},
            "nested": {
                "type": "object",
                "properties": {
                    "note": {"type": "string"},
                },
            },
        },
    }
    expected = {"count": 3, "active": True, "mode": "fast", "nested": {"note": "pay Alice tomorrow morning"}}
    predicted = {"count": 3, "active": 1, "mode": "fast", "nested": {"note": "pay alice tomorrow morning please"}}
    # count matches (1), active bool!=int (0), mode enum matches (1), note token F1=8/9>=0.8 (1) -> 3/4
    assert compute_slot_accuracy(expected, predicted, schema) == pytest.approx(0.75)

    valid_ok, errs_ok = validate_json_schema({"count": 3}, schema)
    assert valid_ok is True and errs_ok == []
    valid_bad, errs_bad = validate_json_schema({"count": "three"}, schema)
    assert valid_bad is False and errs_bad


def test_eval_harness_tagged_transcript_and_engine_modes(tmp_path: Path) -> None:
    schema = {
        "type": "object",
        "properties": {
            "person_name": {"type": "string", "description": "person name"},
            "city": {"type": "string", "description": "city location"},
        },
        "required": ["person_name", "city"],
    }
    extractor = VoiceSchemaExtractor(_KeywordStubEmbedder(), threshold=0.2, fallback_threshold=0.5)

    records = [
        {
            "id": "s1",
            "schema": schema,
            "reference_tagged_transcript": "Book [PER] Alice [/PER] to [LOC] Paris [/LOC]",
            "tagged_transcript": "Book [PER] Alice [/PER] to [LOC] Paris [/LOC]",
            "base_asr_transcript": "Book Alice to Paris",
            "expected_data": {"person_name": "Alice", "city": "Paris"},
            "audio": np.zeros(16000, dtype=np.float32),
            "sample_rate": 16000,
        }
    ]

    rep_tt = evaluate_dataset(records, mode="tagged-transcript", extractor=extractor, enable_fallback=False)
    assert rep_tt["metrics"]["wer"] == 0.0
    assert rep_tt["metrics"]["wer_delta"] == 0.0
    assert rep_tt["metrics"]["span_f1"] == 1.0
    assert rep_tt["metrics"]["slot_accuracy"] == 1.0
    assert rep_tt["metrics"]["schema_validity_rate"] == 1.0
    assert rep_tt["metrics"]["peak_rss_mb"] > 0.0
    assert rep_tt["gates"]["span_f1"]["status"] == "PASS"

    md = render_markdown_report(rep_tt)
    assert "| Metric | Value | KPI Gate | Status |" in md
    assert "Universal Span F1" in md
    assert "Peak RSS" in md

    # Engine mode
    mock_asr = MockASRBackend("Book [PER] Alice [/PER] to [LOC] Paris [/LOC]")
    engine = VoiceToJsonEngine(
        tmp_path / "unused.tzf.gz",
        tmp_path / "unused_potion",
        asr_backend=mock_asr,
        extractor=extractor,
    )
    rep_eng = evaluate_dataset(records, mode="engine", engine=engine, enable_fallback=False)
    assert rep_eng["metrics"]["mode"] == "engine"
    assert rep_eng["metrics"]["span_f1"] == 1.0
    assert rep_eng["metrics"]["slot_accuracy"] == 1.0
    assert rep_eng["metrics"]["schema_validity_rate"] == 1.0
    assert rep_eng["metrics"]["latency"]["total_ms"]["p95"] >= 0.0


def test_eval_harness_cli_outputs_json_and_md(tmp_path: Path) -> None:
    # Create a tiny valid INT8 potion dir using tokenizers WordLevel
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from src.runtime import eval_harness

    potion_dir = tmp_path / "potion_int8"
    potion_dir.mkdir()
    vocab = {"[UNK]": 0, "person": 1, "name": 2, "per": 3, "alice": 4, "city": 5, "loc": 6, "paris": 7}
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(potion_dir / "tokenizer.json"))

    emb = np.zeros((len(vocab), 4), dtype=np.int8)
    emb[vocab["person"]] = [100, 0, 0, 0]
    emb[vocab["name"]] = [100, 0, 0, 0]
    emb[vocab["per"]] = [100, 0, 0, 0]
    emb[vocab["city"]] = [0, 100, 0, 0]
    emb[vocab["loc"]] = [0, 100, 0, 0]
    emb[vocab["alice"]] = [10, 0, 50, 0]
    emb[vocab["paris"]] = [0, 10, 0, 50]
    scales = np.full((len(vocab), 1), 0.01, dtype=np.float32)
    np.savez(potion_dir / "embeddings_int8.npz", emb_int8=emb, scales=scales)

    schema = {
        "type": "object",
        "properties": {
            "person_name": {"type": "string", "description": "person name"},
            "city": {"type": "string", "description": "city"},
        },
        "required": ["person_name", "city"],
    }
    dataset_path = tmp_path / "bench.jsonl"
    dataset_path.write_text(
        json.dumps(
            {
                "id": "cli1",
                "schema": schema,
                "reference_tagged_transcript": "[PER] alice [/PER] [LOC] paris [/LOC]",
                "tagged_transcript": "[PER] alice [/PER] [LOC] paris [/LOC]",
                "base_asr_transcript": "alice paris",
                "expected_data": {"person_name": "alice", "city": "paris"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    rc = eval_harness.main(
        [
            "--dataset",
            str(dataset_path),
            "--mode",
            "tagged-transcript",
            "--potion-dir",
            str(potion_dir),
            "--threshold",
            "0.2",
            "--disable-fallback",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert out_json.is_file()
    assert out_md.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["metrics"]["span_f1"] == 1.0
    assert report["metrics"]["slot_accuracy"] == 1.0
    assert report["metrics"]["schema_validity_rate"] == 1.0
    assert report["metrics"]["wer"] == 0.0
    assert "TinyASRJSON Evaluation Report" in out_md.read_text(encoding="utf-8")
    # rc is 0 if Peak RSS < 150 MB (or 1 if pytest + scipy/torch pushed RSS over 150 MB)
    assert rc in (0, 1)
