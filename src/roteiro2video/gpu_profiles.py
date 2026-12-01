"""Deteccao de GPU e perfis (T4 / A100), incluindo resolucao e parametros de
geracao de imagem por perfil.

O Colab nao garante qual GPU (T4 ou A100) sera atribuida, entao o codigo nunca
assume uma das duas: o perfil e sempre detectado em tempo de execucao
(gpu_profile="auto") ou escolhido explicitamente pelo usuario no formulario do
notebook.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class NoGPUError(RuntimeError):
    """Nenhuma GPU CUDA foi detectada. Este pipeline nao gera imagens na CPU."""


@dataclass
class GPUProfile:
    name: str  # "t4" | "a100"
    image_backend: str  # "sdxl" | "flux"
    dtype: str  # "fp16" | "bf16"
    num_inference_steps: int
    guidance_scale: float
    batch_size: int
    # resolucoes (largura, altura) por aspect_ratio, multiplas de 8 (SDXL) / 16 (FLUX)
    resolutions: dict[str, tuple[int, int]] = field(default_factory=dict)

    def resolution_for(self, aspect_ratio: str) -> tuple[int, int]:
        try:
            return self.resolutions[aspect_ratio]
        except KeyError as exc:
            raise ValueError(f"aspect_ratio nao suportado no perfil {self.name!r}: {aspect_ratio!r}") from exc


T4_PROFILE = GPUProfile(
    name="t4",
    image_backend="sdxl",
    dtype="fp16",
    num_inference_steps=30,
    guidance_scale=6.0,
    batch_size=1,
    resolutions={
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "1:1": (1024, 1024),
    },
)

A100_PROFILE = GPUProfile(
    name="a100",
    image_backend="flux",
    dtype="bf16",
    num_inference_steps=4,  # FLUX.1-schnell e distilado p/ poucos passos
    guidance_scale=0.0,  # schnell exige guidance_scale=0
    batch_size=2,
    resolutions={
        "16:9": (1360, 768),
        "9:16": (768, 1360),
        "1:1": (1024, 1024),
    },
)

PROFILES = {"t4": T4_PROFILE, "a100": A100_PROFILE}


def _torch_cuda_device_name() -> str | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_name(0)


def detect_gpu_profile(requested: str = "auto") -> GPUProfile:
    """Detecta (ou valida) o perfil de GPU a usar.

    requested="auto": inspeciona a GPU via torch.cuda. Se nenhuma GPU CUDA for
    encontrada, levanta NoGPUError com uma mensagem clara -- este pipeline
    nunca tenta gerar imagens na CPU.
    requested="t4"/"a100": usa o perfil pedido explicitamente (ainda exige que
    exista uma GPU CUDA disponivel).
    """
    device_name = _torch_cuda_device_name()
    if device_name is None:
        raise NoGPUError(
            "Nenhuma GPU CUDA foi detectada. Em Runtime > Change runtime type, "
            "selecione um acelerador de hardware (T4 GPU ou A100 GPU) e "
            "reconecte o runtime. Este pipeline nao gera imagens na CPU."
        )

    if requested in PROFILES:
        return PROFILES[requested]
    if requested != "auto":
        raise ValueError(f"gpu_profile invalido: {requested!r}")

    name_upper = device_name.upper()
    if "A100" in name_upper:
        return A100_PROFILE
    if "T4" in name_upper:
        return T4_PROFILE

    # GPU desconhecida (ex.: L4, V100): usa a memoria total para decidir entre
    # o perfil mais leve (SDXL/fp16) e o mais pesado (FLUX/bf16).
    try:
        import torch

        total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        total_mem_gb = 16.0
    return A100_PROFILE if total_mem_gb >= 35 else T4_PROFILE
