"""run_job: orquestra o pipeline inteiro, com checkpoint/retomada via manifest.

Nao importa nada especifico de Colab -- recebe os backends (TTS, imagem, LLM
opcional) e o storage (LocalStorage, apontando para uma pasta local ou para o
Google Drive montado) ja construidos pelo notebook. Isso deixa run_job()
reutilizavel por uma futura API (Fase 2) sem alteracao.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .assemble import SceneAsset, assemble_video, concat_audio, probe
from .captions import Word, transcribe_with_timestamps, write_ass, write_srt
from .config import JobSpec
from .images.base import ImageBackend
from .manifest import DONE, FAILED, Manifest, hash_inputs
from .scenes import PromptLLM, Scene, split_into_scenes
from .storage import LocalStorage
from .tts.base import TTSBackend
from .tts.uploaded import align_uploaded_audio

ProgressCallback = Callable[[str, int, int], None]


@dataclass
class Backends:
    image: ImageBackend
    tts: Optional[TTSBackend] = None  # None quando voice.mode == "uploaded"
    llm: Optional[PromptLLM] = None


@dataclass
class PipelineResult:
    project_dir: Path
    final_video_path: Optional[Path]
    scenes: list[Scene]
    failed_scenes: list[int] = field(default_factory=list)


def _progress(cb: Optional[ProgressCallback], stage: str, current: int, total: int) -> None:
    if cb is not None:
        cb(stage, current, total)


def _export_resolution(job: JobSpec) -> tuple[int, int]:
    """Resolucao do video final (final.mp4): ver JobSpec.export_resolution()
    -- video.width/height se definidos, senao o padrao por aspect_ratio
    (YouTube 1280x720 p/ 16:9, TikTok/Reels/Shorts 1080x1920 p/ 9:16)."""
    return job.export_resolution()


def _generation_resolution(job: JobSpec) -> tuple[int, int]:
    """Resolucao usada para GERAR as imagens: ver JobSpec.generation_resolution()
    -- normalmente vem de gpu_profiles.resolution_for(), otimizada para o
    modelo/GPU; pode ser diferente da resolucao final exportada."""
    return job.generation_resolution()


def run_job(
    job: JobSpec,
    backends: Backends,
    storage: LocalStorage,
    progress_cb: Optional[ProgressCallback] = None,
) -> PipelineResult:
    job.validate()
    manifest_path = storage.path("manifest.json")
    manifest = Manifest.load_or_create(manifest_path)
    storage.write_json(job.to_dict(), "job.json")

    scenes = _step_scenes(job, backends, storage, manifest, manifest_path, progress_cb)
    _step_audio(job, backends, storage, manifest, manifest_path, scenes, progress_cb)
    _step_images(job, backends, storage, manifest, manifest_path, scenes, progress_cb)

    usable = [s for s in scenes if _scene_ok(manifest, s.index)]
    failed = sorted(set(range(len(scenes))) - {s.index for s in usable})

    narration_path = None
    if usable:
        narration_path = _step_captions(job, storage, manifest, manifest_path, usable, progress_cb)

    final_video_path = None
    if usable:
        final_video_path = _step_assemble(
            job, storage, manifest, manifest_path, usable, narration_path, progress_cb
        )

    return PipelineResult(
        project_dir=storage.root, final_video_path=final_video_path, scenes=scenes, failed_scenes=failed
    )


def _scene_ok(manifest: Manifest, index: int) -> bool:
    stages = manifest.scenes.get(str(index), {})
    required = {"audio", "image"}
    return required.issubset(stages.keys()) and all(
        stages[s].status == DONE for s in required
    )


# ---------------------------------------------------------------------------
# Etapa 1: cenas
# ---------------------------------------------------------------------------
def _step_scenes(
    job: JobSpec,
    backends: Backends,
    storage: LocalStorage,
    manifest: Manifest,
    manifest_path: Path,
    progress_cb: Optional[ProgressCallback],
) -> list[Scene]:
    script_text = job.resolved_script_text()
    input_hash = hash_inputs(
        script_text, job.scene_seconds_min, job.scene_seconds_max, job.style_prefix
    )
    if manifest.is_step_done("scenes", input_hash) and storage.exists("scenes.json"):
        scenes = [Scene.from_dict(d) for d in storage.read_json("scenes.json")]
    else:
        scenes = split_into_scenes(
            script_text,
            scene_seconds_min=job.scene_seconds_min,
            scene_seconds_max=job.scene_seconds_max,
            style_prefix=job.style_prefix,
            llm=backends.llm,
        )
        storage.write_json([s.to_dict() for s in scenes], "scenes.json")
        manifest.mark_step("scenes", input_hash, DONE)
        manifest.save(manifest_path)
    _progress(progress_cb, "scenes", 1, 1)
    return scenes


# ---------------------------------------------------------------------------
# Etapa 2: audio (narracao por cena)
# ---------------------------------------------------------------------------
def _step_audio(
    job: JobSpec,
    backends: Backends,
    storage: LocalStorage,
    manifest: Manifest,
    manifest_path: Path,
    scenes: list[Scene],
    progress_cb: Optional[ProgressCallback],
) -> None:
    audio_dir = storage.ensure_dir("audio")

    if job.voice.mode == "uploaded":
        pending = [
            s
            for s in scenes
            if not manifest.is_scene_stage_done(
                s.index, "audio", hash_inputs(s.narration_text, "uploaded", job.voice.audio_path)
            )
        ]
        if pending:
            results, _words = align_uploaded_audio(job.voice.audio_path, scenes, audio_dir)
            for scene, result in zip(scenes, results):
                scene.estimated_seconds = round(result.duration_seconds, 2)
                manifest.mark_scene_stage(
                    scene.index,
                    "audio",
                    hash_inputs(scene.narration_text, "uploaded", job.voice.audio_path),
                    DONE,
                )
            manifest.save(manifest_path)
        _progress(progress_cb, "audio", len(scenes), len(scenes))
        storage.write_json([s.to_dict() for s in scenes], "scenes.json")
        return

    assert backends.tts is not None, "backends.tts e obrigatorio quando voice.mode != 'uploaded'"
    voice_fingerprint = hash_inputs(job.voice.mode, job.voice.voice_id, job.voice.reference_audio)
    for i, scene in enumerate(scenes):
        input_hash = hash_inputs(scene.narration_text, voice_fingerprint)
        out_path = audio_dir / f"scene_{scene.index:04d}.wav"
        if manifest.is_scene_stage_done(scene.index, "audio", input_hash) and out_path.exists():
            _progress(progress_cb, "audio", i + 1, len(scenes))
            continue
        try:
            result = backends.tts.synthesize(scene.narration_text, out_path)
            scene.estimated_seconds = round(result.duration_seconds, 2)
            manifest.mark_scene_stage(scene.index, "audio", input_hash, DONE)
        except Exception as exc:  # falha numa cena nao derruba as outras
            manifest.mark_scene_stage(scene.index, "audio", input_hash, FAILED, error=str(exc))
        manifest.save(manifest_path)
        _progress(progress_cb, "audio", i + 1, len(scenes))

    backends.tts.unload()
    storage.write_json([s.to_dict() for s in scenes], "scenes.json")


# ---------------------------------------------------------------------------
# Etapa 3: imagens
# ---------------------------------------------------------------------------
def _step_images(
    job: JobSpec,
    backends: Backends,
    storage: LocalStorage,
    manifest: Manifest,
    manifest_path: Path,
    scenes: list[Scene],
    progress_cb: Optional[ProgressCallback],
) -> None:
    images_dir = storage.ensure_dir("images")
    width, height = _generation_resolution(job)

    for i, scene in enumerate(scenes):
        seed = job.seed_base + scene.index
        input_hash = hash_inputs(
            scene.image_prompt, job.negative_prompt, seed, width, height, job.lora_path
        )
        out_path = images_dir / f"scene_{scene.index:04d}.png"
        if manifest.is_scene_stage_done(scene.index, "image", input_hash) and out_path.exists():
            _progress(progress_cb, "images", i + 1, len(scenes))
            continue
        try:
            backends.image.generate(
                prompt=scene.image_prompt,
                negative_prompt=job.negative_prompt,
                seed=seed,
                width=width,
                height=height,
                out_path=out_path,
                lora_path=job.lora_path,
            )
            manifest.mark_scene_stage(scene.index, "image", input_hash, DONE)
        except Exception as exc:
            manifest.mark_scene_stage(scene.index, "image", input_hash, FAILED, error=str(exc))
        manifest.save(manifest_path)
        _progress(progress_cb, "images", i + 1, len(scenes))

    backends.image.unload()


# ---------------------------------------------------------------------------
# Etapa 4: legendas
# ---------------------------------------------------------------------------
def _step_captions(
    job: JobSpec,
    storage: LocalStorage,
    manifest: Manifest,
    manifest_path: Path,
    usable_scenes: list[Scene],
    progress_cb: Optional[ProgressCallback],
) -> Path:
    audio_dir = storage.path("audio")
    narration_path = audio_dir / "narration_full.wav"
    scene_audio_paths = [audio_dir / f"scene_{s.index:04d}.wav" for s in usable_scenes]

    concat_hash = hash_inputs([str(p) for p in scene_audio_paths])
    if not (manifest.is_step_done("narration_concat", concat_hash) and narration_path.exists()):
        concat_audio(scene_audio_paths, narration_path)
        manifest.mark_step("narration_concat", concat_hash, DONE)
        manifest.save(manifest_path)
    _progress(progress_cb, "captions", 1, 3)

    if not job.captions.enabled:
        return narration_path

    width, height = _export_resolution(job)
    captions_dir = storage.ensure_dir("captions")
    transcribe_hash = hash_inputs(concat_hash, "transcribe")
    words_json_path = captions_dir / "words.json"
    if manifest.is_step_done("captions_transcribe", transcribe_hash) and words_json_path.exists():
        words = [Word(**d) for d in storage.read_json("captions", "words.json")]
    else:
        words = transcribe_with_timestamps(narration_path)
        storage.write_json([w.__dict__ for w in words], "captions", "words.json")
        manifest.mark_step("captions_transcribe", transcribe_hash, DONE)
        manifest.save(manifest_path)
    _progress(progress_cb, "captions", 2, 3)

    if job.captions.export_srt:
        write_srt(words, captions_dir / "captions.srt")
    write_ass(words, captions_dir / "captions.ass", style=job.captions.style, width=width, height=height)
    manifest.mark_step("captions_export", transcribe_hash, DONE)
    manifest.save(manifest_path)
    _progress(progress_cb, "captions", 3, 3)
    return narration_path


# ---------------------------------------------------------------------------
# Etapa 5: montagem final
# ---------------------------------------------------------------------------
def _step_assemble(
    job: JobSpec,
    storage: LocalStorage,
    manifest: Manifest,
    manifest_path: Path,
    usable_scenes: list[Scene],
    narration_path: Path,
    progress_cb: Optional[ProgressCallback],
) -> Path:
    width, height = _export_resolution(job)
    images_dir = storage.path("images")
    audio_dir = storage.path("audio")
    captions_dir = storage.path("captions")

    scene_assets = [
        SceneAsset(
            index=s.index,
            image_path=images_dir / f"scene_{s.index:04d}.png",
            audio_path=audio_dir / f"scene_{s.index:04d}.wav",
            duration_seconds=s.estimated_seconds,
        )
        for s in usable_scenes
    ]

    ass_path = captions_dir / "captions.ass"
    use_ass = job.captions.enabled and job.captions.burn_in and ass_path.exists()

    input_hash = hash_inputs(
        [(sa.index, sa.duration_seconds) for sa in scene_assets],
        width,
        height,
        job.video.fps,
        job.video.crossfade_seconds,
        job.video.ken_burns,
        use_ass,
        job.music.path,
        job.music.volume,
    )
    final_path = storage.path("final.mp4")
    if manifest.is_step_done("assemble", input_hash) and final_path.exists():
        _progress(progress_cb, "assemble", 1, 1)
        return final_path

    assemble_video(
        scene_assets,
        final_path,
        width=width,
        height=height,
        fps=job.video.fps,
        crossfade_seconds=job.video.crossfade_seconds,
        ken_burns=job.video.ken_burns,
        ass_path=ass_path if use_ass else None,
        music_path=job.music.path,
        music_volume=job.music.volume,
    )
    manifest.mark_step("assemble", input_hash, DONE)
    manifest.save(manifest_path)
    _progress(progress_cb, "assemble", 1, 1)
    return final_path


__all__ = ["Backends", "PipelineResult", "run_job", "probe"]
