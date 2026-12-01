"""Modo voice.mode="uploaded": o usuario envia uma narracao ja pronta
(wav/mp3/m4a) em vez de gerar voz. Transcrevemos com faster-whisper
(word_timestamps=True) e alinhamos as palavras transcritas as cenas pela
contagem de palavras do roteiro, para obter o tempo real de cada cena e
recortar o audio por cena (via FFmpeg)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from ..captions import Word, transcribe_with_timestamps
from ..scenes import Scene
from .base import AudioResult


def align_uploaded_audio(
    audio_path: str | Path,
    scenes: list[Scene],
    out_dir: str | Path,
    model_size: str = "small",
    device: str = "cuda",
    compute_type: str = "float16",
) -> tuple[list[AudioResult], list[Word]]:
    """Transcreve audio_path e corta um trecho de audio por cena.

    Retorna (lista de AudioResult, lista de Word com timestamps no audio
    ORIGINAL -- usada depois em captions.py para gerar srt/ass finais).
    """
    words = transcribe_with_timestamps(
        audio_path, model_size=model_size, device=device, compute_type=compute_type
    )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[AudioResult] = []
    cursor = 0
    for scene in scenes:
        n_words = max(1, len(scene.narration_text.split()))
        scene_words = words[cursor : cursor + n_words]
        cursor += n_words
        if scene_words:
            start = scene_words[0].start
            end = scene_words[-1].end
        else:
            # roteiro mais longo que a transcricao (ex.: silencio no fim do audio)
            start = end = words[-1].end if words else 0.0
        out_path = out_dir / f"scene_{scene.index:04d}.wav"
        _extract_segment(audio_path, start, end, out_path)
        results.append(AudioResult(path=out_path, duration_seconds=max(0.0, end - start), sample_rate=0))
    return results, words


def _extract_segment(src: str | Path, start: float, end: float, out_path: Path) -> None:
    duration = max(0.05, end - start)
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-t",
        f"{duration:.3f}",
        "-i",
        str(src),
        "-ac",
        "1",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
