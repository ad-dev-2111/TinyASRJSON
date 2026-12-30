"""Unit tests for audio synthesis, augmentation, and Lhotse manifest building."""

from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from lhotse import CutSet

from src.data.build_manifests import build_manifests
from src.data.synthesize_audio import (
    MAX_PEAK,
    TARGET_SAMPLE_RATE,
    AugmentationConfig,
    CommandTTSBackend,
    EspeakNgBackend,
    SineStubBackend,
    add_noise_at_snr,
    apply_synthetic_rir,
    augment_audio,
    normalize_peak,
    perturb_speed,
    synthesize_dataset,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_wav(
    path: Path,
    duration_sec: float,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = round(duration_sec * sample_rate)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    data = sig if channels == 1 else np.stack([sig, sig * 0.8], axis=1)
    sf.write(str(path), data, sample_rate, format="WAV", subtype="PCM_16")


class TestSynthesizeAudio(unittest.TestCase):
    def test_stub_backend_writes_valid_pcm16_mono_16k_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_jsonl = root / "in.jsonl"
            out_dir = root / "wavs"
            meta_out = root / "meta.jsonl"
            _write_jsonl(
                in_jsonl,
                [
                    {
                        "id": "synth_000001",
                        "domain": "banking",
                        "text": "Send [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].",
                        "clean_text": "Send 500 rupees to Rahul.",
                        "split": "train",
                    },
                    {
                        "id": "synth_000002",
                        "domain": "reminders",
                        "text": "Call [PER] Priya [/PER] at [TIME] 5 PM [/TIME].",
                        "split": "valid",
                    },
                ],
            )

            summary = synthesize_dataset(
                input_jsonl=in_jsonl,
                out_dir=out_dir,
                metadata_out=meta_out,
                backend=SineStubBackend(),
                seed=123,
                aug_config=AugmentationConfig(enabled=False),
            )
            self.assertEqual(summary["written"], 2)
            self.assertEqual(summary["skipped"], 0)
            self.assertEqual(summary["backend"], "stub")

            rows = _read_jsonl(meta_out)
            self.assertEqual(len(rows), 2)
            expected_keys = {
                "audio_path",
                "sample_rate",
                "num_samples",
                "duration",
                "voice",
                "speed",
                "snr_db",
                "rir_applied",
                "tts_backend",
            }
            voices = set()
            for row in rows:
                self.assertTrue(expected_keys.issubset(row.keys()))
                self.assertEqual(row["sample_rate"], 16000)
                self.assertEqual(row["speed"], 1.0)
                self.assertIsNone(row["snr_db"])
                self.assertFalse(row["rir_applied"])
                self.assertEqual(row["tts_backend"], "stub")
                voices.add(row["voice"])

                wav_path = Path(row["audio_path"])
                self.assertTrue(wav_path.is_absolute())
                info = sf.info(str(wav_path))
                self.assertEqual(info.samplerate, 16000)
                self.assertEqual(info.channels, 1)
                self.assertEqual(info.subtype, "PCM_16")
                self.assertEqual(info.frames, row["num_samples"])

                samples, sr = sf.read(str(wav_path), dtype="float32")
                self.assertEqual(sr, 16000)
                self.assertLessEqual(float(np.max(np.abs(samples))), MAX_PEAK)
            self.assertEqual(len(voices), 2)

    def test_speed_perturbation_changes_duration_and_stays_normalized(self) -> None:
        n = 2 * TARGET_SAMPLE_RATE
        t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        audio = 0.9 * np.sin(2.0 * np.pi * 180.0 * t)

        slow = perturb_speed(audio, 0.9)
        same = perturb_speed(audio, 1.0)
        fast = perturb_speed(audio, 1.1)

        self.assertGreater(slow.size, audio.size)
        self.assertEqual(same.size, audio.size)
        self.assertLess(fast.size, audio.size)
        self.assertAlmostEqual(slow.size / audio.size, 1.0 / 0.9, places=2)
        self.assertAlmostEqual(fast.size / audio.size, 1.0 / 1.1, places=2)

        loud = audio * 2.5
        normed = normalize_peak(loud, max_peak=MAX_PEAK)
        self.assertLessEqual(float(np.max(np.abs(normed))), MAX_PEAK)

    def test_noise_snr_and_rir(self) -> None:
        rng = np.random.default_rng(7)
        n = 2 * TARGET_SAMPLE_RATE
        t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        clean = 0.3 * np.sin(2.0 * np.pi * 240.0 * t)

        for noise_type in ("white", "pink", "babble"):
            noisy = add_noise_at_snr(clean, snr_db=15.0, noise_type=noise_type, rng=rng)
            added = noisy - clean
            sig_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2)))
            noise_rms = float(np.sqrt(np.mean(added.astype(np.float64) ** 2)))
            measured_snr = 20.0 * np.log10(sig_rms / noise_rms)
            self.assertAlmostEqual(measured_snr, 15.0, delta=0.5)

        wet = apply_synthetic_rir(clean, rng=np.random.default_rng(11))
        self.assertEqual(wet.shape, clean.shape)
        self.assertTrue(np.all(np.isfinite(wet)))
        self.assertFalse(np.allclose(wet, clean))

    def test_augmentation_is_deterministic_with_same_seed(self) -> None:
        n = 2 * TARGET_SAMPLE_RATE
        t = np.arange(n, dtype=np.float32) / float(TARGET_SAMPLE_RATE)
        audio = 0.8 * np.sin(2.0 * np.pi * 200.0 * t)
        cfg = AugmentationConfig(enabled=True, rir_prob=0.5, noise_prob=1.0)

        res1 = augment_audio(audio, np.random.default_rng(42), cfg)
        res2 = augment_audio(audio, np.random.default_rng(42), cfg)
        self.assertEqual(res1.speed, res2.speed)
        self.assertEqual(res1.snr_db, res2.snr_db)
        self.assertEqual(res1.noise_type, res2.noise_type)
        self.assertEqual(res1.rir_applied, res2.rir_applied)
        np.testing.assert_allclose(res1.audio, res2.audio)
        self.assertIn(res1.speed, (0.9, 1.0, 1.1))
        self.assertIsNotNone(res1.snr_db)
        self.assertGreaterEqual(res1.snr_db, 10.0)
        self.assertLessEqual(res1.snr_db, 25.0)
        self.assertLessEqual(float(np.max(np.abs(res1.audio))), MAX_PEAK)

    def test_command_backend_no_shell_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            marker = root / "pwned"
            script = root / "fake_tts.py"
            script.write_text(
                (
                    "import sys, numpy as np, soundfile as sf\n"
                    "text, out_wav = sys.argv[1], sys.argv[2]\n"
                    "assert 'touch' in text\n"
                    "sf.write(out_wav, np.zeros(16000, dtype=np.float32), 16000, subtype='PCM_16')\n"
                ),
                encoding="utf-8",
            )
            backend = CommandTTSBackend(
                command_template=[sys.executable, str(script), "{text}", "{out_wav}"]
            )
            audio, sr, voice = backend.synthesize(f"hello; touch {marker}")
            self.assertFalse(marker.exists())
            self.assertEqual(sr, 16000)
            self.assertEqual(audio.shape, (16000,))
            self.assertEqual(voice, "default")

    @unittest.skipIf(shutil.which("espeak-ng") is None, "espeak-ng not installed")
    def test_espeak_ng_backend_real_tts(self) -> None:
        backend = EspeakNgBackend(voices=("en-us", "en-gb+f2"))
        audio1, sr1, v1 = backend.synthesize("Send 500 rupees to Rahul.")
        audio2, sr2, v2 = backend.synthesize("Book a flight to Bengaluru tomorrow.")
        self.assertEqual((sr1, sr2), (16000, 16000))
        self.assertEqual((v1, v2), ("en-us", "en-gb+f2"))
        self.assertGreater(audio1.size, 8000)
        self.assertGreater(audio2.size, 8000)
        self.assertGreater(float(np.max(np.abs(audio1))), 0.01)
        self.assertLessEqual(float(np.max(np.abs(audio1))), 1.0)

    def test_synthesize_cli_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_jsonl = root / "in.jsonl"
            out_dir = root / "wavs"
            meta_out = root / "meta.jsonl"
            _write_jsonl(
                in_jsonl,
                [
                    {
                        "id": f"utt_{i}",
                        "domain": "travel",
                        "text": f"Go to [LOC] Delhi [/LOC] on [DATE] Monday [/DATE] #{i}.",
                        "clean_text": f"Go to Delhi on Monday #{i}.",
                        "split": "train",
                    }
                    for i in range(4)
                ],
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data.synthesize_audio",
                    "--input",
                    str(in_jsonl),
                    "--out-dir",
                    str(out_dir),
                    "--metadata-out",
                    str(meta_out),
                    "--backend",
                    "stub",
                    "--seed",
                    "42",
                    "--augment",
                    "--limit",
                    "2",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["written"], 2)
            self.assertTrue(summary["augment"])


class TestBuildManifests(unittest.TestCase):
    def test_build_manifests_filters_invalid_and_matches_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wavs = root / "wavs"

            good_synth_train = wavs / "s_ok.wav"
            good_synth_valid = wavs / "s_val.wav"
            too_short = wavs / "short.wav"
            too_long = wavs / "long.wav"
            wrong_sr = wavs / "sr22k.wav"
            stereo = wavs / "stereo.wav"
            bad_tag_wav = wavs / "bad_tag.wav"
            bad_rt_wav = wavs / "bad_rt.wav"
            good_real_train = wavs / "r_ok.wav"
            good_real_valid = wavs / "r_val.wav"

            _write_wav(good_synth_train, 2.5)
            _write_wav(good_synth_valid, 3.0)
            _write_wav(too_short, 0.8)
            _write_wav(too_long, 20.5)
            _write_wav(wrong_sr, 2.0, sample_rate=22050)
            _write_wav(stereo, 2.0, channels=2)
            _write_wav(bad_tag_wav, 2.0)
            _write_wav(bad_rt_wav, 2.0)
            _write_wav(good_real_train, 4.0)
            _write_wav(good_real_valid, 1.5)

            synth_meta = root / "synth_meta.jsonl"
            _write_jsonl(
                synth_meta,
                [
                    {
                        "id": "s_ok",
                        "audio_path": str(good_synth_train),
                        "text": "Send [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].",
                        "clean_text": "Send 500 rupees to Rahul.",
                        "split": "train",
                    },
                    {
                        "id": "s_ok",  # duplicate
                        "audio_path": str(good_synth_train),
                        "text": "Send [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].",
                        "split": "train",
                    },
                    {
                        "id": "s_val",
                        "audio_path": "wavs/s_val.wav",  # relative path resolved against meta dir
                        "text": "Call [PER] Ananya [/PER].",
                        "clean_text": "Call Ananya.",
                        "split": "valid",
                    },
                    {
                        "id": "s_short",
                        "audio_path": str(too_short),
                        "text": "Hi [PER] Sam [/PER].",
                        "split": "train",
                    },
                    {
                        "id": "s_long",
                        "audio_path": str(too_long),
                        "text": "Meet [PER] Sam [/PER] today.",
                        "split": "train",
                    },
                    {
                        "id": "s_sr",
                        "audio_path": str(wrong_sr),
                        "text": "Meet [PER] Sam [/PER].",
                        "split": "train",
                    },
                    {
                        "id": "s_stereo",
                        "audio_path": str(stereo),
                        "text": "Meet [PER] Sam [/PER].",
                        "split": "train",
                    },
                    {
                        "id": "s_bad_tag",
                        "audio_path": str(bad_tag_wav),
                        "text": "Meet [UNKNOWN] Sam [/UNKNOWN].",
                        "split": "train",
                    },
                    {
                        "id": "s_bad_rt",
                        "audio_path": str(bad_rt_wav),
                        "text": "Meet [PER] Sam [/PER].",
                        "clean_text": "Meet Samuel.",
                        "split": "train",
                    },
                    {
                        "id": "s_missing",
                        "audio_path": str(wavs / "does_not_exist.wav"),
                        "text": "Meet [PER] Sam [/PER].",
                        "split": "train",
                    },
                ],
            )

            real_meta = root / "real_meta.jsonl"
            _write_jsonl(
                real_meta,
                [
                    {
                        "id": "r_ok",
                        "audio_path": str(good_real_train),
                        "text": "Book [ITEM] pizza [/ITEM] from [ORG] Dominos [/ORG].",
                        "clean_text": "Book pizza from Dominos.",
                        "split": "train",
                    },
                    {
                        "id": "r_val",
                        "audio_path": str(good_real_valid),
                        "text": "Email [EMAIL] a@b.com [/EMAIL].",
                        "split": "dev",
                    },
                ],
            )

            out_dir = root / "manifests"
            mix_out = root / "mix.json"
            summary = build_manifests(
                synth_meta=synth_meta,
                real_meta=real_meta,
                out_dir=out_dir,
                mix_out=mix_out,
                synth_weight=0.75,
                min_duration=1.0,
                max_duration=20.0,
            )

            self.assertEqual(summary["counts"], {"train_synth": 1, "train_real": 1, "valid": 2})
            rejected = summary["synth_stats"]["rejected_by_reason"]
            self.assertEqual(rejected["duplicate_id"], 1)
            self.assertEqual(rejected["too_short"], 1)
            self.assertEqual(rejected["too_long"], 1)
            self.assertEqual(rejected["wrong_sample_rate"], 1)
            self.assertEqual(rejected["wrong_channels"], 1)
            self.assertEqual(rejected["invalid_tags"], 2)
            self.assertEqual(rejected["missing_audio_file"], 1)

            synth_cuts_path = out_dir / "train_synth_cuts.jsonl.gz"
            real_cuts_path = out_dir / "train_real_cuts.jsonl.gz"
            valid_cuts_path = out_dir / "valid_cuts.jsonl.gz"

            synth_cuts = CutSet.from_file(synth_cuts_path)
            real_cuts = CutSet.from_file(real_cuts_path)
            valid_cuts = CutSet.from_file(valid_cuts_path)
            self.assertEqual(len(synth_cuts), 1)
            self.assertEqual(len(real_cuts), 1)
            self.assertEqual(len(valid_cuts), 2)

            # Verify exact LLD 01 Section 4.3 schema fields on raw JSONL line.
            with gzip.open(synth_cuts_path, "rt", encoding="utf-8") as f:
                raw_cut = json.loads(f.readline())
            for key in ("id", "start", "duration", "channel", "recording", "supervisions"):
                self.assertIn(key, raw_cut)
            self.assertEqual(raw_cut["id"], "s_ok")
            self.assertEqual(raw_cut["start"], 0.0)
            self.assertEqual(raw_cut["channel"], 0)
            src_path = raw_cut["recording"]["sources"][0]["source"]
            self.assertEqual(src_path, str(good_synth_train.resolve()))
            sup = raw_cut["supervisions"][0]
            for key in ("id", "recording_id", "start", "duration", "text"):
                self.assertIn(key, sup)
            self.assertEqual(sup["id"], "s_ok")
            self.assertEqual(sup["recording_id"], "s_ok")
            self.assertEqual(sup["text"], "Send [MONEY] 500 rupees [/MONEY] to [PER] Rahul [/PER].")

            # Verify flat dict mix.json schema consumed by upstream zipformer_v9a/train.py.
            mix = json.loads(mix_out.read_text(encoding="utf-8"))
            self.assertEqual(
                mix,
                {
                    str(synth_cuts_path.resolve()): 0.75,
                    str(real_cuts_path.resolve()): 0.25,
                },
            )

    def test_empty_real_manifest_adjusts_mix_weight_to_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "s1.wav"
            _write_wav(wav, 2.0)
            synth_meta = root / "synth.jsonl"
            _write_jsonl(
                synth_meta,
                [
                    {
                        "id": "s1",
                        "audio_path": str(wav),
                        "text": "Call [PER] Neha [/PER].",
                        "split": "train",
                    }
                ],
            )
            out_dir = root / "manifests"
            mix_out = root / "mix.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.data.build_manifests",
                    "--synth-meta",
                    str(synth_meta),
                    "--out-dir",
                    str(out_dir),
                    "--mix-out",
                    str(mix_out),
                    "--synth-weight",
                    "0.75",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            mix = json.loads(mix_out.read_text(encoding="utf-8"))
            self.assertEqual(
                mix,
                {str((out_dir / "train_synth_cuts.jsonl.gz").resolve()): 1.0},
            )
            # Empty real manifest exists and is readable as empty CutSet via from_jsonl.
            real_empty = CutSet.from_jsonl(out_dir / "train_real_cuts.jsonl.gz")
            self.assertEqual(len(real_empty), 0)


if __name__ == "__main__":
    unittest.main()
