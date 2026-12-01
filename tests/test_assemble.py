from pathlib import Path

from roteiro2video.assemble import SceneAsset, assemble_video, probe
from roteiro2video.images.fake import FakeImageBackend
from roteiro2video.tts.fake import FakeTTSBackend

from conftest import requires_ffmpeg


def _build_scene_assets(tmp_path: Path, n: int, seconds_each: float) -> list[SceneAsset]:
    image_backend = FakeImageBackend()
    tts_backend = FakeTTSBackend(min_seconds=seconds_each)
    assets = []
    for i in range(n):
        img_path = tmp_path / f"img_{i}.png"
        audio_path = tmp_path / f"audio_{i}.wav"
        image_backend.generate("prompt", "", seed=i, width=320, height=180, out_path=img_path)
        # texto vazio + min_seconds garante exatamente `seconds_each` de audio
        tts_backend.synthesize("", audio_path)
        assets.append(SceneAsset(index=i, image_path=img_path, audio_path=audio_path, duration_seconds=seconds_each))
    return assets


@requires_ffmpeg
def test_assemble_duration_resolution_and_audio(tmp_path):
    n, seconds_each, crossfade = 3, 2.0, 0.5
    assets = _build_scene_assets(tmp_path, n, seconds_each)
    out_path = tmp_path / "final.mp4"

    assemble_video(
        assets,
        out_path,
        width=320,
        height=180,
        fps=15,
        crossfade_seconds=crossfade,
        ken_burns=True,
    )

    assert out_path.exists()
    info = probe(out_path)
    # A duracao total bate com a soma das cenas (nao com soma - crossfades):
    # cada clipe de imagem e renderizado com um pouco mais de tempo (o
    # crossfade "doado"), para que a transicao nao roube tempo de tela da
    # narracao de cada cena -- ver _rendered_clip_durations() em assemble.py.
    expected_duration = n * seconds_each
    assert abs(info["duration"] - expected_duration) < 0.6
    assert info["width"] == 320
    assert info["height"] == 180
    assert info["has_audio"] is True


@requires_ffmpeg
def test_assemble_without_ken_burns(tmp_path):
    assets = _build_scene_assets(tmp_path, 2, 1.5)
    out_path = tmp_path / "final.mp4"
    assemble_video(assets, out_path, width=320, height=180, fps=15, crossfade_seconds=0.3, ken_burns=False)
    assert out_path.exists()
    info = probe(out_path)
    assert info["has_audio"] is True
