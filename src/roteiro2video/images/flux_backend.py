"""Backend de imagem para o perfil A100: FLUX.1-schnell via diffusers, bf16.

Doc: https://huggingface.co/black-forest-labs/FLUX.1-schnell (Apache-2.0).

IMPORTANTE: so usamos FLUX.1-schnell, nunca FLUX.1-dev (licenca nao
comercial) -- ver DECISIONS.md sobre a opcao "FLUX quantizado (NF4) na T4"
mencionada no briefing original, que foi descartada por depender de
checkpoints NF4 publicados apenas para FLUX.1-dev.

schnell e distilado para poucos passos: guidance_scale deve ser 0.0 e
num_inference_steps tipicamente 4.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import ImageBackend, ImageResult

DEFAULT_MODEL_ID = "black-forest-labs/FLUX.1-schnell"


class FluxBackend(ImageBackend):
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        max_sequence_length: int = 256,
    ):
        import torch
        from diffusers import FluxPipeline  # import tardio

        self._pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.max_sequence_length = max_sequence_length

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
        import torch

        generator = torch.Generator(device="cpu").manual_seed(seed)
        image = self._pipe(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            max_sequence_length=self.max_sequence_length,
            generator=generator,
        ).images[0]
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(out_path)
        return ImageResult(path=out_path, width=width, height=height)

    def unload(self) -> None:
        import gc

        import torch

        del self._pipe
        gc.collect()
        torch.cuda.empty_cache()
