"""Backend falso para testes/CI sem GPU: gera uma imagem solida com o numero
da cena desenhado, em vez de rodar um modelo de difusao."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

from .base import ImageBackend, ImageResult

_PALETTE = [
    (220, 90, 90),
    (90, 150, 220),
    (110, 190, 110),
    (220, 190, 90),
    (170, 110, 200),
]


class FakeImageBackend(ImageBackend):
    def __init__(self) -> None:
        self.calls: list[str] = []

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
        self.calls.append(prompt)
        color = _PALETTE[seed % len(_PALETTE)]
        image = Image.new("RGB", (width, height), color)
        draw = ImageDraw.Draw(image)
        label = f"seed {seed}"
        draw.text((width // 2 - 40, height // 2 - 10), label, fill=(255, 255, 255))
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)
        return ImageResult(path=out_path, width=width, height=height)
