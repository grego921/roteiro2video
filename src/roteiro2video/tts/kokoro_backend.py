"""Backend de voz padrao (nao clonada): Kokoro-82M, licenca Apache-2.0.

pip install "kokoro>=0.9.4" soundfile  (+ apt install espeak-ng)
Doc: https://huggingface.co/hexgrad/Kokoro-82M e https://github.com/hexgrad/kokoro

KPipeline(lang_code=...) -- "p" = portugues do Brasil. Vozes pt-BR conhecidas:
pf_dora (feminina), pm_alex / pm_santa (masculinas). Confirme a lista atual em
VOICES.md do repositorio antes de usar uma voz diferente.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import AudioResult, TTSBackend

KOKORO_SAMPLE_RATE = 24000


class KokoroBackend(TTSBackend):
    def __init__(self, voice_id: str = "pf_dora", lang_code: str = "p"):
        from kokoro import KPipeline  # import tardio: so precisa existir no Colab

        self._pipeline = KPipeline(lang_code=lang_code)
        self.voice_id = voice_id

    def synthesize(self, text: str, out_path: Path) -> AudioResult:
        import soundfile as sf

        chunks = [audio for _, _, audio in self._pipeline(text, voice=self.voice_id)]
        audio = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), audio, KOKORO_SAMPLE_RATE)
        duration = len(audio) / KOKORO_SAMPLE_RATE
        return AudioResult(path=out_path, duration_seconds=duration, sample_rate=KOKORO_SAMPLE_RATE)

    def unload(self) -> None:
        import gc

        del self._pipeline
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
