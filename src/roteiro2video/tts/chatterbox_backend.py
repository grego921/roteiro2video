"""Backend de voz clonada: Chatterbox Multilingual, licenca MIT.

pip install chatterbox-tts
Doc: https://github.com/resemble-ai/chatterbox

Clona a partir de ~10s de audio de referencia (audio_prompt_path) e marca a
saida com uma marca d'agua (watermark) inaudivel, conforme o projeto.

So deve ser instanciado se o usuario confirmou ter permissao para clonar a
voz de referencia (job.voice.consent_confirmed=True); essa validacao ja
acontece em config.VoiceConfig.validate(), e e repetida aqui por seguranca,
caso o backend seja usado fora do pipeline.
"""
from __future__ import annotations

from pathlib import Path

from ..config import ConfigError
from .base import AudioResult, TTSBackend


class ChatterboxBackend(TTSBackend):
    def __init__(self, language_id: str, audio_prompt_path: str, consent_confirmed: bool):
        if not consent_confirmed:
            raise ConfigError(
                "Clonagem de voz requer consent_confirmed=True. Clone apenas vozes "
                "que voce tem permissao para usar."
            )
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # import tardio

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = ChatterboxMultilingualTTS.from_pretrained(device=device)
        self.language_id = language_id
        self.audio_prompt_path = audio_prompt_path

    def synthesize(self, text: str, out_path: Path) -> AudioResult:
        import torchaudio

        wav = self._model.generate(
            text, language_id=self.language_id, audio_prompt_path=self.audio_prompt_path
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torchaudio.save(str(out_path), wav, self._model.sr)
        duration = wav.shape[-1] / self._model.sr
        return AudioResult(path=out_path, duration_seconds=duration, sample_rate=self._model.sr)

    def unload(self) -> None:
        import gc

        del self._model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
