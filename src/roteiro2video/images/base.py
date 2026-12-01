from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ImageResult:
    path: Path
    width: int
    height: int


class ImageBackend(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        seed: int,
        width: int,
        height: int,
        out_path: Path,
        lora_path: Optional[str] = None,
    ) -> ImageResult:
        ...

    def unload(self) -> None:
        """Libera a GPU (chamado entre etapas; default no-op)."""
        return None
