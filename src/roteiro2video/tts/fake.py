"""Backend falso para testes/CI sem GPU: gera um tom senoidal com duracao
proporcional ao numero de palavras do texto (mesma heuristica de
scenes.estimate_seconds), em vez de sintetizar voz de verdade."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from ..scenes import estimate_seconds
from .base import AudioResult, TTSBackend

SAMPLE_RATE = 22050


class FakeTTSBackend(TTSBackend):
    def __init__(self, frequency_hz: float = 440.0, min_seconds: float = 0.5):
        self.frequency_hz = frequency_hz
        self.min_seconds = min_seconds
        self.calls: list[str] = []

    def synthesize(self, text: str, out_path: Path) -> AudioResult:
        self.calls.append(text)
        duration = max(estimate_seconds(text), self.min_seconds)
        n_samples = int(duration * SAMPLE_RATE)
        t = np.arange(n_samples) / SAMPLE_RATE
        tone = 0.2 * np.sin(2 * np.pi * self.frequency_hz * t)
        pcm = (tone * 32767).astype(np.int16)

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(SAMPLE_RATE)
            wav_file.writeframes(pcm.tobytes())

        return AudioResult(path=out_path, duration_seconds=duration, sample_rate=SAMPLE_RATE)
