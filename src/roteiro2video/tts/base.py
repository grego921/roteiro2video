from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AudioResult:
    path: Path
    duration_seconds: float
    sample_rate: int


class TTSBackend(ABC):
    """Gera a narracao de UMA cena por chamada. Backends de clonagem/Kokoro
    implementam isso; narracao enviada pelo usuario (mode="uploaded") usa
    roteiro2video.tts.uploaded.align_uploaded_audio em vez disso, pois nao
    sintetiza -- apenas alinha um audio ja existente."""

    @abstractmethod
    def synthesize(self, text: str, out_path: Path) -> AudioResult:
        ...

    def unload(self) -> None:
        """Libera a GPU (chamado entre etapas; default no-op)."""
        return None
