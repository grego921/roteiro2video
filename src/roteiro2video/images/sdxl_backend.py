"""Backend de imagem para o perfil T4: SDXL via diffusers, em fp16.

Doc: https://huggingface.co/docs/diffusers/using-diffusers/sdxl
Checkpoint: stabilityai/stable-diffusion-xl-base-1.0 (licenca CreativeML Open
RAIL++-M -- permite uso comercial, com restricoes de uso indevido; ver
LICENSES.md).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import ImageBackend, ImageResult

DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"


class SDXLBackend(ImageBackend):
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        num_inference_steps: int = 30,
        guidance_scale: float = 6.0,
        lora_path: Optional[str] = None,
    ):
        import torch
        from diffusers import StableDiffusionXLPipeline  # import tardio

        self._pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
        ).to("cuda")
        # pipe.enable_vae_slicing() nao existe mais no diffusers>=0.32
        # (StableDiffusionXLPipeline perdeu esse atalho) -- chamar direto
        # no VAE, que sempre implementa enable_slicing()/disable_slicing().
        self._pipe.vae.enable_slicing()
        if lora_path:
            self._pipe.load_lora_weights(lora_path)
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale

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

        generator = torch.Generator(device="cuda").manual_seed(seed)
        image = self._pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            width=width,
            height=height,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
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
