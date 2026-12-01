import pytest

from roteiro2video.config import ConfigError, JobSpec, VideoConfig, VoiceConfig


def test_export_resolution_defaults_to_platform_standard():
    # 16:9 sem video.width/height explicito -> padrao YouTube (1280x720)
    youtube_job = JobSpec(script_text="ola", aspect_ratio="16:9")
    assert youtube_job.export_resolution() == (1280, 720)

    # 9:16 sem video.width/height explicito -> padrao TikTok/Reels/Shorts
    tiktok_job = JobSpec(script_text="ola", aspect_ratio="9:16")
    assert tiktok_job.export_resolution() == (1080, 1920)


def test_export_resolution_respects_explicit_override():
    job = JobSpec(script_text="ola", aspect_ratio="16:9", video=VideoConfig(width=320, height=180))
    assert job.export_resolution() == (320, 180)


def test_generation_resolution_defaults_to_export_resolution():
    job = JobSpec(script_text="ola", aspect_ratio="9:16")
    assert job.generation_resolution() == job.export_resolution() == (1080, 1920)


def test_generation_resolution_independent_of_export_when_set():
    # image_resolution (geracao, ex.: SDXL na T4) pode ser diferente da
    # resolucao final exportada (ex.: TikTok 1080x1920).
    job = JobSpec(script_text="ola", aspect_ratio="9:16", image_resolution=(768, 1344))
    assert job.generation_resolution() == (768, 1344)
    assert job.export_resolution() == (1080, 1920)


def test_clone_without_consent_raises():
    job = JobSpec(
        script_text="ola mundo",
        voice=VoiceConfig(mode="clone", reference_audio="ref.wav", consent_confirmed=False),
    )
    with pytest.raises(ConfigError):
        job.validate()


def test_clone_with_consent_ok():
    job = JobSpec(
        script_text="ola mundo",
        voice=VoiceConfig(mode="clone", reference_audio="ref.wav", consent_confirmed=True),
    )
    job.validate()  # nao deve levantar


def test_roundtrip_save_load(tmp_path):
    job = JobSpec(script_text="ola mundo", style_prefix="cinematic")
    path = tmp_path / "job.json"
    job.save(path)
    loaded = JobSpec.load(path)
    assert loaded.script_text == "ola mundo"
    assert loaded.style_prefix == "cinematic"
    assert loaded.voice.mode == "kokoro"


def test_missing_script_raises():
    job = JobSpec()
    with pytest.raises(ConfigError):
        job.validate()
