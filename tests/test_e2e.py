"""Teste de ponta a ponta com backends falsos (sem GPU): roda o pipeline
inteiro e valida o final.mp4 com ffprobe, alem de verificar que reexecutar
(checkpoint) nao refaz nada e que a falha isolada de uma cena nao impede as
outras de aparecerem no video final."""
from roteiro2video.assemble import probe
from roteiro2video.config import CaptionsConfig, JobSpec, VideoConfig
from roteiro2video.images.fake import FakeImageBackend
from roteiro2video.pipeline import Backends, run_job
from roteiro2video.scenes import split_into_scenes
from roteiro2video.storage import LocalStorage
from roteiro2video.tts.fake import FakeTTSBackend

from conftest import requires_ffmpeg

ROTEIRO = """
A floresta amazonica e o maior bioma tropical do planeta. Ela abriga milhoes
de especies de plantas e animais. Rios gigantescos cortam a regiao.

Nos ultimos anos o desmatamento avancou bastante. Organizacoes monitoram a
floresta por satelite. A fiscalizacao enfrenta desafios logisticos grandes.

Pesquisadores acreditam que a preservacao e essencial para o clima global.
""".strip()


def _job(tmp_path):
    return JobSpec(
        script_text=ROTEIRO,
        scene_seconds_min=2,
        scene_seconds_max=4,
        captions=CaptionsConfig(enabled=False),
        video=VideoConfig(width=320, height=180, fps=15, crossfade_seconds=0.3),
    )


class FlakyTTSBackend(FakeTTSBackend):
    """Falha uma unica vez para um texto especifico, depois funciona normal
    -- simula uma cena que falhou por falta de memoria de GPU e e refeita
    com sucesso na reexecucao seguinte."""

    def __init__(self, fail_once_for_text: str, **kwargs):
        super().__init__(**kwargs)
        self._fail_once_for_text = fail_once_for_text
        self._already_failed = False

    def synthesize(self, text, out_path):
        if text == self._fail_once_for_text and not self._already_failed:
            self._already_failed = True
            raise RuntimeError("falha simulada (ex.: GPU sem memoria)")
        return super().synthesize(text, out_path)


@requires_ffmpeg
def test_e2e_pipeline_with_fake_backends(tmp_path):
    storage = LocalStorage(tmp_path / "project")
    job = _job(tmp_path)
    backends = Backends(image=FakeImageBackend(), tts=FakeTTSBackend(min_seconds=1.0))

    result = run_job(job, backends, storage)

    assert result.failed_scenes == []
    assert len(result.scenes) >= 3
    assert result.final_video_path is not None
    assert result.final_video_path.exists()

    info = probe(result.final_video_path)
    assert info["width"] == 320
    assert info["height"] == 180
    assert info["has_audio"] is True
    assert info["duration"] > 0


@requires_ffmpeg
def test_e2e_resume_skips_completed_work(tmp_path):
    storage = LocalStorage(tmp_path / "project")
    job = _job(tmp_path)

    first_backends = Backends(image=FakeImageBackend(), tts=FakeTTSBackend(min_seconds=1.0))
    first_result = run_job(job, first_backends, storage)

    second_backends = Backends(image=FakeImageBackend(), tts=FakeTTSBackend(min_seconds=1.0))
    second_result = run_job(job, second_backends, storage)

    # Reexecutar nao deve chamar os backends de novo: tudo ja estava "done"
    # no manifest, com o mesmo hash de input.
    assert second_backends.image.calls == []
    assert second_backends.tts.calls == []
    assert second_result.final_video_path == first_result.final_video_path
    assert second_result.failed_scenes == []


@requires_ffmpeg
def test_e2e_scene_failure_does_not_block_others_and_resume_fixes_it(tmp_path):
    storage = LocalStorage(tmp_path / "project")
    job = _job(tmp_path)

    preview_scenes = split_into_scenes(
        job.script_text, job.scene_seconds_min, job.scene_seconds_max, job.style_prefix
    )
    assert len(preview_scenes) >= 3
    failing_text = preview_scenes[1].narration_text

    backends = Backends(
        image=FakeImageBackend(),
        tts=FlakyTTSBackend(fail_once_for_text=failing_text, min_seconds=1.0),
    )
    result = run_job(job, backends, storage)

    assert result.failed_scenes == [1]
    # as outras cenas (que nao falharam) ainda devem compor um video.
    assert result.final_video_path is not None
    assert result.final_video_path.exists()

    # reexecuta: a cena 1 nao falha mais e deve ser incorporada ao video.
    backends2 = Backends(
        image=FakeImageBackend(),
        tts=FlakyTTSBackend(fail_once_for_text="texto que nunca ocorre", min_seconds=1.0),
    )
    result2 = run_job(job, backends2, storage)
    assert result2.failed_scenes == []
