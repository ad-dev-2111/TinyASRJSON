"""Offline TTS synthesis and acoustic augmentation pipeline for LLD 1.

Reads JSONL utterances produced by ``src.data.generate_synthetic`` (using
``clean_text`` when present, otherwise ``strip_tags(text)`` from
``src.common.tags``), synthesizes 16 kHz mono 16-bit PCM WAV files via a
pluggable TTS backend, optionally applies reproducible acoustic augmentation
(speed perturbation, synthetic RIR convolution, shaped background noise, peak
normalization), and writes an augmented metadata JSONL.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from src.common.tags import strip_tags

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
MAX_PEAK = 0.98
SAFE_PEAK_TARGET = 0.95
DEFAULT_SPEED_CHOICES: tuple[float, ...] = (0.9, 1.0, 1.1)
DEFAULT_SNR_RANGE_DB: tuple[float, float] = (10.0, 25.0)
DEFAULT_NOISE_TYPES: tuple[str, ...] = ("white", "pink", "babble")
DEFAULT_ESPEAK_VOICES: tuple[str, ...] = (
    "en-us",
    "en-gb",
    "en-us+f3",
    "en-gb+f2",
    "en-us+m3",
    "en-gb+m2",
    "en-us+f1",
    "en-gb-scotland",
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXACT_SPEED_RATIOS: dict[float, tuple[int, int]] = {
    0.9: (10, 9),
    1.0: (1, 1),
    1.1: (10, 11),
}


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Convert waveform array to contiguous 1D float32 mono."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float32)
    elif arr.ndim != 1:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def resample_audio(audio: np.ndarray, src_sr: int, dst_sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    """Resample mono audio to ``dst_sr`` using polyphase filtering."""
    mono = _to_mono_float32(audio)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Sample rates must be positive, got src={src_sr}, dst={dst_sr}")
    if src_sr == dst_sr or mono.size == 0:
        return mono
    gcd = math.gcd(src_sr, dst_sr)
    up = dst_sr // gcd
    down = src_sr // gcd
    return resample_poly(mono, up, down).astype(np.float32, copy=False)


def normalize_peak(
    audio: np.ndarray,
    max_peak: float = MAX_PEAK,
    target_peak: float = SAFE_PEAK_TARGET,
) -> np.ndarray:
    """Clamp/scale waveform so ``max(abs(audio)) <= max_peak`` without clipping."""
    mono = _to_mono_float32(audio)
    if mono.size == 0:
        return mono
    if not (0.0 < target_peak <= max_peak <= 1.0):
        raise ValueError(
            f"Expected 0 < target_peak <= max_peak <= 1.0, got target={target_peak}, max={max_peak}"
        )
    peak = float(np.max(np.abs(mono)))
    if peak > max_peak:
        mono = (mono * (target_peak / peak)).astype(np.float32, copy=False)
    return mono


def perturb_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    """Apply speed perturbation via polyphase resampling.

    ``speed > 1.0`` produces faster (shorter) audio; ``speed < 1.0`` produces
    slower (longer) audio.
    """
    mono = _to_mono_float32(audio)
    if speed <= 0.0:
        raise ValueError(f"Speed must be positive, got {speed}")
    if mono.size == 0 or math.isclose(speed, 1.0, rel_tol=0.0, abs_tol=1e-9):
        return mono

    ratio = _EXACT_SPEED_RATIOS.get(round(speed, 6))
    if ratio is None:
        frac = Fraction(1.0 / speed).limit_denominator(1000)
        up, down = frac.numerator, frac.denominator
    else:
        up, down = ratio
    return resample_poly(mono, up, down).astype(np.float32, copy=False)


def generate_background_noise(
    num_samples: int,
    noise_type: str,
    rng: np.random.Generator,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Generate zero-mean, unit-RMS synthetic background noise."""
    if num_samples <= 0:
        return np.zeros(0, dtype=np.float32)

    white = rng.standard_normal(num_samples).astype(np.float64)
    if noise_type == "white":
        noise = white
    elif noise_type == "pink":
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
        # 1/sqrt(f) amplitude shaping gives ~1/f power spectrum.
        scale = np.ones_like(freqs)
        nonzero = freqs > 0.0
        scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
        scale[0] = 0.0
        noise = np.fft.irfft(spec * scale, n=num_samples)
    elif noise_type == "babble":
        # Approximate multi-talker babble via speech-band shaped noise with
        # overlapping slow amplitude modulations.
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)
        band = np.exp(-0.5 * ((np.clip(freqs, 1.0, None) - 900.0) / 700.0) ** 2)
        band[freqs < 150.0] *= freqs[freqs < 150.0] / 150.0
        band[freqs > 3800.0] *= np.exp(-((freqs[freqs > 3800.0] - 3800.0) / 600.0) ** 2)
        band[0] = 0.0
        shaped = np.fft.irfft(spec * band, n=num_samples)

        t = np.arange(num_samples, dtype=np.float64) / float(sample_rate)
        env = np.zeros(num_samples, dtype=np.float64)
        for _ in range(4):
            mod_hz = rng.uniform(0.8, 3.8)
            phase = rng.uniform(0.0, 2.0 * math.pi)
            env += 0.5 * (1.0 + np.sin(2.0 * math.pi * mod_hz * t + phase))
        env = 0.35 + 0.65 * (env / 4.0)
        noise = shaped * env
    else:
        raise ValueError(f"Unsupported noise_type={noise_type!r}; expected {DEFAULT_NOISE_TYPES}")

    noise = noise - float(np.mean(noise))
    rms = float(np.sqrt(np.mean(noise * noise)))
    if rms > 1e-12:
        noise = noise / rms
    return noise.astype(np.float32, copy=False)


def add_noise_at_snr(
    audio: np.ndarray,
    snr_db: float,
    noise_type: str,
    rng: np.random.Generator,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Add shaped background noise to ``audio`` at the specified SNR in dB."""
    mono = _to_mono_float32(audio)
    if mono.size == 0:
        return mono
    sig_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if sig_rms < 1e-8:
        return mono

    noise = generate_background_noise(mono.size, noise_type, rng, sample_rate=sample_rate)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (mono + noise * np.float32(target_noise_rms)).astype(np.float32, copy=False)


def generate_synthetic_rir(
    rng: np.random.Generator,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Synthesize a lightweight room impulse response (direct + early + late tail)."""
    rt60 = float(rng.uniform(0.15, 0.45))
    rir_len = max(int(sample_rate * min(rt60, 0.35)), 256)
    rir = np.zeros(rir_len, dtype=np.float64)

    # Direct path arrival.
    rir[0] = 1.0

    # Sparse early reflections (5 ms to 60 ms).
    min_delay = max(1, int(0.005 * sample_rate))
    max_delay = min(rir_len - 1, int(0.060 * sample_rate))
    if max_delay > min_delay:
        num_reflections = int(rng.integers(4, 10))
        delays = rng.integers(min_delay, max_delay, size=num_reflections)
        for d in delays:
            decay = math.exp(-3.0 * (float(d) / sample_rate) / max(rt60, 0.05))
            sign = -1.0 if rng.random() < 0.5 else 1.0
            rir[int(d)] += sign * decay * float(rng.uniform(0.12, 0.38))

    # Exponentially decaying low-pass filtered late diffuse tail.
    tail_start = min(rir_len - 1, int(0.015 * sample_rate))
    tail_len = rir_len - tail_start
    if tail_len > 0:
        t = np.arange(tail_len, dtype=np.float64) / float(sample_rate)
        late = rng.standard_normal(tail_len) * np.exp(-6.9078 * t / max(rt60, 0.05))
        # Mild frequency-dependent absorption damping (one-pole smoothing).
        alpha = float(rng.uniform(0.25, 0.55))
        smooth = np.empty_like(late)
        acc = 0.0
        for i in range(tail_len):
            acc = alpha * late[i] + (1.0 - alpha) * acc
            smooth[i] = acc
        rir[tail_start:] += smooth * float(rng.uniform(0.08, 0.22))

    # Unit-energy normalization.
    norm = float(np.sqrt(np.sum(rir * rir)))
    if norm > 1e-12:
        rir /= norm
    return rir.astype(np.float32, copy=False)


def apply_synthetic_rir(
    audio: np.ndarray,
    rng: np.random.Generator,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convolve audio with a synthetic RIR via FFT convolution and match RMS."""
    mono = _to_mono_float32(audio)
    if mono.size == 0:
        return mono
    orig_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    rir = generate_synthetic_rir(rng, sample_rate=sample_rate)
    # Trim to original length to keep speed-perturbed durations strictly bounded.
    wet = fftconvolve(mono, rir, mode="full")[: mono.size].astype(np.float32, copy=False)
    wet_rms = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2)))
    if orig_rms > 1e-8 and wet_rms > 1e-8:
        wet = (wet * (orig_rms / wet_rms)).astype(np.float32, copy=False)
    return wet


@dataclass
class AugmentationConfig:
    """Configurable seeded acoustic augmentation parameters."""

    enabled: bool = True
    speed_choices: tuple[float, ...] = DEFAULT_SPEED_CHOICES
    snr_range_db: tuple[float, float] = DEFAULT_SNR_RANGE_DB
    noise_types: tuple[str, ...] = DEFAULT_NOISE_TYPES
    noise_prob: float = 1.0
    rir_prob: float = 0.5
    max_peak: float = MAX_PEAK
    target_peak: float = SAFE_PEAK_TARGET


@dataclass
class AugmentationResult:
    """Augmented waveform and metadata describing applied transforms."""

    audio: np.ndarray
    speed: float
    snr_db: float | None
    noise_type: str | None
    rir_applied: bool


def augment_audio(
    audio: np.ndarray,
    rng: np.random.Generator,
    config: AugmentationConfig,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> AugmentationResult:
    """Apply configured acoustic augmentations and peak normalization."""
    out = _to_mono_float32(audio)
    speed = 1.0
    snr_db: float | None = None
    noise_type: str | None = None
    rir_applied = False

    if config.enabled:
        if config.speed_choices:
            speed = float(config.speed_choices[int(rng.integers(0, len(config.speed_choices)))])
            out = perturb_speed(out, speed)

        if config.rir_prob > 0.0 and float(rng.random()) < config.rir_prob:
            out = apply_synthetic_rir(out, rng, sample_rate=sample_rate)
            rir_applied = True

        if config.noise_types and config.noise_prob > 0.0 and float(rng.random()) < config.noise_prob:
            low_snr, high_snr = config.snr_range_db
            if low_snr > high_snr:
                raise ValueError(f"Invalid SNR range: {config.snr_range_db}")
            snr_db = round(float(rng.uniform(low_snr, high_snr)), 2)
            noise_type = config.noise_types[int(rng.integers(0, len(config.noise_types)))]
            out = add_noise_at_snr(out, snr_db, noise_type, rng, sample_rate=sample_rate)

    out = normalize_peak(out, max_peak=config.max_peak, target_peak=config.target_peak)
    return AugmentationResult(
        audio=out,
        speed=speed,
        snr_db=snr_db,
        noise_type=noise_type,
        rir_applied=rir_applied,
    )


class TTSBackend(ABC):
    """Abstract pluggable TTS backend returning 16 kHz mono float32 waveforms."""

    name: str
    voices: tuple[str, ...]

    def __init__(self, target_sr: int = TARGET_SAMPLE_RATE) -> None:
        self.target_sr = target_sr
        self._voice_cursor = 0

    def _next_voice(self, voice: str | None = None) -> str:
        if voice is not None:
            return voice
        selected = self.voices[self._voice_cursor % len(self.voices)]
        self._voice_cursor += 1
        return selected

    @abstractmethod
    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, str]:
        """Synthesize ``text`` and return ``(mono_float32_audio, sample_rate, voice_used)``."""


class EspeakNgBackend(TTSBackend):
    """Multi-voice offline CPU TTS backend wrapping ``espeak-ng``."""

    name = "espeak-ng"

    def __init__(
        self,
        voices: Sequence[str] = DEFAULT_ESPEAK_VOICES,
        binary: str = "espeak-ng",
        speech_rate_wpm: int = 160,
        target_sr: int = TARGET_SAMPLE_RATE,
    ) -> None:
        super().__init__(target_sr=target_sr)
        if not voices:
            raise ValueError("EspeakNgBackend requires at least one voice")
        resolved = shutil.which(binary)
        if resolved is None:
            raise RuntimeError(
                f"TTS backend 'espeak' requires '{binary}' on PATH, but it was not found. "
                "Install espeak-ng (e.g. `sudo apt-get install -y espeak-ng`) or pass an "
                "explicit alternative backend."
            )
        self.binary = resolved
        self.voices = tuple(voices)
        self.speech_rate_wpm = speech_rate_wpm

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, str]:
        selected_voice = self._next_voice(voice)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                self.binary,
                "-v",
                selected_voice,
                "-s",
                str(self.speech_rate_wpm),
                "-w",
                tmp.name,
                "--",
                text,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"espeak-ng failed (rc={proc.returncode}) for voice={selected_voice!r}: "
                    f"{proc.stderr.strip()}"
                )
            audio, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
        resampled = resample_audio(audio, sr, self.target_sr)
        return resampled, self.target_sr, selected_voice


class PiperBackend(TTSBackend):
    """Optional CLI adapter invoking ``piper --model <onnx>`` via stdin."""

    name = "piper"

    def __init__(
        self,
        model_path: str | Path,
        binary: str = "piper",
        config_path: str | Path | None = None,
        speakers: Sequence[str] | None = None,
        length_scale: float | None = None,
        target_sr: int = TARGET_SAMPLE_RATE,
    ) -> None:
        super().__init__(target_sr=target_sr)
        resolved = shutil.which(binary)
        if resolved is None:
            raise RuntimeError(
                f"TTS backend 'piper' requires '{binary}' on PATH, but it was not found."
            )
        model = Path(model_path).expanduser().resolve()
        if not model.is_file():
            raise FileNotFoundError(f"Piper model file not found: {model}")
        self.binary = resolved
        self.model_path = model
        self.config_path = Path(config_path).expanduser().resolve() if config_path else None
        if self.config_path is not None and not self.config_path.is_file():
            raise FileNotFoundError(f"Piper config file not found: {self.config_path}")
        self.voices = tuple(speakers) if speakers else (model.stem,)
        self.length_scale = length_scale

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, str]:
        selected_voice = self._next_voice(voice)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            cmd = [
                self.binary,
                "--model",
                str(self.model_path),
                "--output_file",
                tmp.name,
            ]
            if self.config_path is not None:
                cmd.extend(["--config", str(self.config_path)])
            if selected_voice.isdigit():
                cmd.extend(["--speaker", selected_voice])
            if self.length_scale is not None:
                cmd.extend(["--length_scale", str(self.length_scale)])

            proc = subprocess.run(
                cmd,
                input=text,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"piper failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            audio, sr = sf.read(tmp.name, dtype="float32", always_2d=False)
        resampled = resample_audio(audio, sr, self.target_sr)
        return resampled, self.target_sr, selected_voice


class CommandTTSBackend(TTSBackend):
    """Generic safe argv-list command adapter for external TTS tools.

    Supports placeholders ``{text}``, ``{text_file}``, ``{out_wav}``, and
    ``{voice}`` inside individual command tokens. Never invokes a shell.
    """

    name = "command"

    def __init__(
        self,
        command_template: str | Sequence[str],
        voices: Sequence[str] = ("default",),
        target_sr: int = TARGET_SAMPLE_RATE,
    ) -> None:
        super().__init__(target_sr=target_sr)
        if isinstance(command_template, str):
            tokens = shlex.split(command_template)
        else:
            tokens = [str(tok) for tok in command_template]
        if not tokens:
            raise ValueError("command_template must not be empty")
        if not any("{out_wav}" in tok for tok in tokens):
            raise ValueError("command_template must contain an '{out_wav}' placeholder")
        self.template = tuple(tokens)
        self.voices = tuple(voices) if voices else ("default",)

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, str]:
        selected_voice = self._next_voice(voice)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            text_file = tmp_dir / "input.txt"
            out_wav = tmp_dir / "output.wav"
            text_file.write_text(text, encoding="utf-8")

            mapping = {
                "{text}": text,
                "{text_file}": str(text_file),
                "{out_wav}": str(out_wav),
                "{voice}": selected_voice,
            }
            cmd: list[str] = []
            for tok in self.template:
                rendered = tok
                for key, val in mapping.items():
                    if key in rendered:
                        rendered = rendered.replace(key, val)
                cmd.append(rendered)

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Command TTS backend failed (rc={proc.returncode}): {proc.stderr.strip()}"
                )
            if not out_wav.is_file():
                raise RuntimeError(
                    f"Command TTS backend did not create expected WAV file: {out_wav}"
                )
            audio, sr = sf.read(out_wav, dtype="float32", always_2d=False)
        resampled = resample_audio(audio, sr, self.target_sr)
        return resampled, self.target_sr, selected_voice


class SineStubBackend(TTSBackend):
    """Deterministic harmonic-tone stub backend strictly for unit tests / dry runs.

    WARNING: Produces synthetic speech-envelope harmonic waveforms, NOT
    intelligible speech. Never selected automatically.
    """

    name = "stub"

    def __init__(
        self,
        voices: Sequence[str] = ("stub-v1", "stub-v2", "stub-v3", "stub-v4"),
        min_duration: float = 1.2,
        max_duration: float = 6.0,
        chars_per_sec: float = 16.0,
        target_sr: int = TARGET_SAMPLE_RATE,
    ) -> None:
        super().__init__(target_sr=target_sr)
        self.voices = tuple(voices) if voices else ("stub-v1",)
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.chars_per_sec = chars_per_sec

    def synthesize(
        self,
        text: str,
        voice: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, int, str]:
        selected_voice = self._next_voice(voice)
        duration = max(
            self.min_duration,
            min(self.max_duration, max(1, len(text)) / self.chars_per_sec),
        )
        num_samples = round(duration * self.target_sr)
        t = np.arange(num_samples, dtype=np.float64) / float(self.target_sr)

        voice_idx = self.voices.index(selected_voice) if selected_voice in self.voices else 0
        base_hz = 135.0 + 35.0 * voice_idx
        wave = (
            0.55 * np.sin(2.0 * math.pi * base_hz * t)
            + 0.25 * np.sin(2.0 * math.pi * (2.0 * base_hz) * t + 0.3)
            + 0.12 * np.sin(2.0 * math.pi * (3.0 * base_hz) * t + 0.7)
        )
        # Syllable-like envelope so augmentation/SNR tests resemble modulated audio.
        envelope = 0.55 + 0.45 * np.sin(2.0 * math.pi * 3.5 * t) ** 2
        fade = min(int(0.02 * self.target_sr), num_samples // 4)
        if fade > 0:
            envelope[:fade] *= np.linspace(0.0, 1.0, fade)
            envelope[-fade:] *= np.linspace(1.0, 0.0, fade)
        audio = (0.65 * wave * envelope).astype(np.float32)
        return audio, self.target_sr, selected_voice


def build_backend(
    backend_name: str,
    *,
    voices: Sequence[str] | None = None,
    piper_model: str | Path | None = None,
    piper_config: str | Path | None = None,
    command_template: str | None = None,
    speech_rate_wpm: int = 160,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> TTSBackend:
    """Instantiate a TTS backend by CLI name (never falls back silently)."""
    if backend_name == "espeak":
        return EspeakNgBackend(
            voices=voices if voices else DEFAULT_ESPEAK_VOICES,
            speech_rate_wpm=speech_rate_wpm,
            target_sr=target_sr,
        )
    if backend_name == "piper":
        if not piper_model:
            raise ValueError("--piper-model is required when --backend piper")
        return PiperBackend(
            model_path=piper_model,
            config_path=piper_config,
            speakers=voices,
            target_sr=target_sr,
        )
    if backend_name == "command":
        if not command_template:
            raise ValueError("--command-template is required when --backend command")
        return CommandTTSBackend(
            command_template=command_template,
            voices=voices if voices else ("default",),
            target_sr=target_sr,
        )
    if backend_name == "stub":
        return SineStubBackend(
            voices=voices if voices else ("stub-v1", "stub-v2", "stub-v3", "stub-v4"),
            target_sr=target_sr,
        )
    raise ValueError(f"Unknown backend: {backend_name!r}")


def _sanitize_utt_id(utt_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", utt_id.strip()).strip("._")
    if not cleaned:
        raise ValueError(f"Record id {utt_id!r} cannot be converted to a safe filename")
    return cleaned


def _extract_spoken_text(record: dict[str, Any]) -> str:
    """Extract clean spoken text for TTS from a metadata record."""
    clean = record.get("clean_text")
    if isinstance(clean, str) and clean.strip():
        return clean.strip()
    raw_text = record.get("text")
    if isinstance(raw_text, str) and raw_text.strip():
        return strip_tags(raw_text).strip()
    raise ValueError("Record has neither non-empty 'clean_text' nor 'text'")


def synthesize_dataset(
    input_jsonl: Path,
    out_dir: Path,
    metadata_out: Path,
    backend: TTSBackend,
    *,
    seed: int = 42,
    aug_config: AugmentationConfig | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Synthesize WAV files for all records in ``input_jsonl`` and write metadata."""
    if not input_jsonl.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {input_jsonl}")
    if limit is not None and limit < 0:
        raise ValueError(f"--limit must be non-negative, got {limit}")

    out_dir.mkdir(parents=True, exist_ok=True)
    metadata_out.parent.mkdir(parents=True, exist_ok=True)

    cfg = aug_config if aug_config is not None else AugmentationConfig(enabled=False)
    rng = np.random.default_rng(seed)

    total = 0
    written = 0
    skipped = 0
    total_duration = 0.0
    seen_filenames: set[str] = set()

    with (
        input_jsonl.open("r", encoding="utf-8") as fin,
        metadata_out.open("w", encoding="utf-8") as fout,
    ):
        for line_no, raw_line in enumerate(fin, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if limit is not None and total >= limit:
                break
            total += 1

            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise TypeError(f"Expected JSON object, got {type(record).__name__}")
                utt_id = str(record.get("id") or f"utt_{line_no:06d}")
                spoken_text = _extract_spoken_text(record)
                if not spoken_text:
                    raise ValueError("Spoken text is empty after stripping tags")
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                logger.warning("Skipping line %d: %s", line_no, exc)
                skipped += 1
                continue

            safe_name = _sanitize_utt_id(utt_id)
            if safe_name in seen_filenames:
                safe_name = f"{safe_name}_{line_no:06d}"
            seen_filenames.add(safe_name)
            wav_path = (out_dir / f"{safe_name}.wav").resolve()

            audio, sr, voice_used = backend.synthesize(spoken_text, rng=rng)
            if sr != TARGET_SAMPLE_RATE:
                audio = resample_audio(audio, sr, TARGET_SAMPLE_RATE)
                sr = TARGET_SAMPLE_RATE

            aug_res = augment_audio(audio, rng, cfg, sample_rate=sr)
            sf.write(
                str(wav_path),
                aug_res.audio,
                TARGET_SAMPLE_RATE,
                format="WAV",
                subtype="PCM_16",
            )

            num_samples = int(aug_res.audio.shape[0])
            duration = round(num_samples / float(TARGET_SAMPLE_RATE), 6)
            total_duration += duration
            written += 1

            out_record = dict(record)
            out_record.update(
                {
                    "id": utt_id,
                    "audio_path": str(wav_path),
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "num_samples": num_samples,
                    "duration": duration,
                    "voice": voice_used,
                    "speed": aug_res.speed,
                    "snr_db": aug_res.snr_db,
                    "noise_type": aug_res.noise_type,
                    "rir_applied": aug_res.rir_applied,
                    "tts_backend": backend.name,
                }
            )
            fout.write(json.dumps(out_record, ensure_ascii=False) + "\n")

    return {
        "input": str(input_jsonl),
        "out_dir": str(out_dir.resolve()),
        "metadata_out": str(metadata_out.resolve()),
        "backend": backend.name,
        "seed": seed,
        "augment": cfg.enabled,
        "total": total,
        "written": written,
        "skipped": skipped,
        "total_duration_sec": round(total_duration, 3),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.synthesize_audio",
        description="Synthesize 16 kHz mono PCM16 WAV audio from tagged JSONL metadata.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input metadata JSONL.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for WAV files.")
    parser.add_argument(
        "--metadata-out",
        type=Path,
        required=True,
        help="Output metadata JSONL with audio paths and synthesis metadata.",
    )
    parser.add_argument(
        "--backend",
        choices=("espeak", "piper", "command", "stub"),
        default="espeak",
        help="TTS backend to use (default: espeak; stub is for unit tests only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible augmentation (default: 42).",
    )
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable/disable speed, noise, and synthetic RIR augmentation (default: disabled).",
    )
    parser.add_argument(
        "--rir-prob",
        type=float,
        default=0.5,
        help="Probability of applying synthetic RIR when --augment is enabled (default: 0.5).",
    )
    parser.add_argument(
        "--noise-prob",
        type=float,
        default=1.0,
        help="Probability of adding background noise when --augment is enabled (default: 1.0).",
    )
    parser.add_argument(
        "--min-snr-db",
        type=float,
        default=10.0,
        help="Minimum SNR in dB for additive background noise (default: 10.0).",
    )
    parser.add_argument(
        "--max-snr-db",
        type=float,
        default=25.0,
        help="Maximum SNR in dB for additive background noise (default: 25.0).",
    )
    parser.add_argument(
        "--voices",
        type=str,
        default=None,
        help="Comma-separated voice/speaker override list.",
    )
    parser.add_argument(
        "--speech-rate",
        type=int,
        default=160,
        help="Speech rate in WPM for espeak-ng (default: 160).",
    )
    parser.add_argument(
        "--piper-model",
        type=Path,
        default=None,
        help="Path to Piper ONNX voice model (required when --backend piper).",
    )
    parser.add_argument(
        "--piper-config",
        type=Path,
        default=None,
        help="Optional path to Piper model JSON config.",
    )
    parser.add_argument(
        "--command-template",
        type=str,
        default=None,
        help="External TTS command template with {text}/{text_file}/{out_wav}/{voice} placeholders.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of input records to synthesize.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)

    voices = (
        [v.strip() for v in args.voices.split(",") if v.strip()]
        if args.voices
        else None
    )

    try:
        backend = build_backend(
            args.backend,
            voices=voices,
            piper_model=args.piper_model,
            piper_config=args.piper_config,
            command_template=args.command_template,
            speech_rate_wpm=args.speech_rate,
        )
        aug_cfg = AugmentationConfig(
            enabled=args.augment,
            snr_range_db=(args.min_snr_db, args.max_snr_db),
            noise_prob=args.noise_prob,
            rir_prob=args.rir_prob,
        )
        summary = synthesize_dataset(
            input_jsonl=args.input,
            out_dir=args.out_dir,
            metadata_out=args.metadata_out,
            backend=backend,
            seed=args.seed,
            aug_config=aug_cfg,
            limit=args.limit,
        )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
