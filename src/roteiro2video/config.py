"""JobSpec: configuracao serializavel (JSON) que guia o pipeline inteiro.

Nao importa nada especifico de Colab/Drive -- isso fica em storage.py, para que
JobSpec possa um dia ser enviado por uma API (Fase 2) sem alteracao.
"""
from __future__ import annotations

import dataclasses
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


class ConfigError(ValueError):
    """Configuracao invalida (ex.: clonagem de voz sem consentimento)."""


# Resolucao final de EXPORTACAO por aspect_ratio, usada pela montagem
# (assemble.py) quando JobSpec.video.width/height nao e definido
# explicitamente. Sao os dois formatos pedidos para distribuicao: YouTube
# (16:9, 1280x720) e TikTok/Reels/Shorts (9:16, 1080x1920) -- independente da
# resolucao usada para GERAR as imagens (essa vem do perfil de GPU, ver
# gpu_profiles.py). "1:1" cobre feeds quadrados (Instagram, por exemplo).
EXPORT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),  # YouTube
    "9:16": (1080, 1920),  # TikTok / Reels / Shorts
    "1:1": (1080, 1080),
}


@dataclass
class VoiceConfig:
    mode: str = "kokoro"  # "kokoro" | "clone" | "uploaded"
    voice_id: Optional[str] = "pf_dora"  # usado em mode="kokoro"
    lang_code: str = "p"  # codigo de idioma do Kokoro ("p" = portugues do Brasil)
    reference_audio: Optional[str] = None  # usado em mode="clone"
    consent_confirmed: bool = False  # obrigatorio em mode="clone"
    audio_path: Optional[str] = None  # usado em mode="uploaded"

    def validate(self) -> None:
        if self.mode not in {"kokoro", "clone", "uploaded"}:
            raise ConfigError(f"voice.mode invalido: {self.mode!r}")
        if self.mode == "clone":
            if not self.consent_confirmed:
                raise ConfigError(
                    "Clonagem de voz requer voice.consent_confirmed=true. "
                    "Clone apenas vozes que voce tem permissao para usar."
                )
            if not self.reference_audio:
                raise ConfigError("voice.reference_audio e obrigatorio em mode='clone'")
        if self.mode == "uploaded" and not self.audio_path:
            raise ConfigError("voice.audio_path e obrigatorio em mode='uploaded'")
        if self.mode == "kokoro" and not self.voice_id:
            raise ConfigError("voice.voice_id e obrigatorio em mode='kokoro'")


@dataclass
class CaptionsConfig:
    enabled: bool = True
    style: str = "word_highlight"  # "word_highlight" | "classic"
    burn_in: bool = True
    export_srt: bool = True

    def validate(self) -> None:
        if self.style not in {"word_highlight", "classic"}:
            raise ConfigError(f"captions.style invalido: {self.style!r}")


@dataclass
class MusicConfig:
    path: Optional[str] = None
    volume: float = 0.12


@dataclass
class VideoConfig:
    # Resolucao final do video EXPORTADO (final.mp4). None = usa o padrao de
    # EXPORT_RESOLUTIONS para o aspect_ratio do job (1280x720 p/ 16:9 --
    # YouTube --, 1080x1920 p/ 9:16 -- TikTok/Reels/Shorts). Independente da
    # resolucao de GERACAO das imagens (ver JobSpec.image_resolution).
    width: Optional[int] = None
    height: Optional[int] = None
    fps: int = 30
    crossfade_seconds: float = 0.6
    ken_burns: bool = True


@dataclass
class JobSpec:
    script_text: Optional[str] = None
    script_path: Optional[str] = None
    language: str = "pt-BR"
    aspect_ratio: str = "16:9"  # "16:9" | "9:16" | "1:1"
    scene_seconds_min: float = 5.0
    scene_seconds_max: float = 10.0
    style_prefix: str = ""
    negative_prompt: str = ""
    seed_base: int = 0
    lora_path: Optional[str] = None
    # Resolucao usada para GERAR as imagens (SDXL/FLUX) -- normalmente
    # preenchida pelo notebook a partir de gpu_profiles.resolution_for(),
    # otimizada para o modelo/GPU. None = usa a mesma resolucao do video
    # final (video.width/height ou EXPORT_RESOLUTIONS) tambem para gerar.
    image_resolution: Optional[tuple[int, int]] = None
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    captions: CaptionsConfig = field(default_factory=CaptionsConfig)
    music: MusicConfig = field(default_factory=MusicConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    gpu_profile: str = "auto"  # "auto" | "t4" | "a100"
    project_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def validate(self) -> None:
        if not self.script_text and not self.script_path:
            raise ConfigError("informe script_text ou script_path")
        if self.aspect_ratio not in {"16:9", "9:16", "1:1"}:
            raise ConfigError(f"aspect_ratio invalido: {self.aspect_ratio!r}")
        if self.scene_seconds_min <= 0 or self.scene_seconds_min > self.scene_seconds_max:
            raise ConfigError("scene_seconds_min deve ser > 0 e <= scene_seconds_max")
        if self.gpu_profile not in {"auto", "t4", "a100"}:
            raise ConfigError(f"gpu_profile invalido: {self.gpu_profile!r}")
        self.voice.validate()
        self.captions.validate()

    def resolved_script_text(self) -> str:
        if self.script_text:
            return self.script_text
        if self.script_path:
            return Path(self.script_path).read_text(encoding="utf-8")
        raise ConfigError("nenhum script_text/script_path definido")

    def export_resolution(self) -> tuple[int, int]:
        """Resolucao do video final (final.mp4): video.width/height se
        definidos explicitamente, senao o padrao de EXPORT_RESOLUTIONS para
        o aspect_ratio do job (YouTube 1280x720 p/ 16:9, TikTok/Reels/Shorts
        1080x1920 p/ 9:16)."""
        if self.video.width and self.video.height:
            return self.video.width, self.video.height
        return EXPORT_RESOLUTIONS[self.aspect_ratio]

    def generation_resolution(self) -> tuple[int, int]:
        """Resolucao usada para GERAR as imagens: image_resolution se
        definido, senao a mesma resolucao de exportacao."""
        if self.image_resolution:
            return self.image_resolution
        return self.export_resolution()

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobSpec":
        data = dict(data)
        voice = VoiceConfig(**data.pop("voice", {}))
        captions = CaptionsConfig(**data.pop("captions", {}))
        music = MusicConfig(**data.pop("music", {}))
        image_resolution = data.pop("image_resolution", None)
        if image_resolution is not None:
            image_resolution = tuple(image_resolution)
        video = VideoConfig(**data.pop("video", {}))
        return cls(
            voice=voice, captions=captions, music=music, video=video, image_resolution=image_resolution, **data
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "JobSpec":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
