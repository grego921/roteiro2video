"""Montagem final com FFmpeg (subprocess direto -- sem MoviePy).

Cada cena vira um clipe de imagem com zoom suave (Ken Burns, filtro zoompan),
encadeado ao proximo com crossfade (filtro xfade). A narracao de cada cena e
concatenada; a musica de fundo (se houver) e misturada por baixo, em volume
baixo; a legenda e "queimada" (burn-in) se configurado, via filtro `ass`.

Cada clipe de imagem, exceto o ultimo, e renderizado com `crossfade_seconds`
extras no final (ver _rendered_clip_durations): esse tempo extra alimenta a
transicao xfade com o proximo clipe, em vez de ser roubado do tempo de tela
da cena. Por telescopagem dos xfades sucessivos, a duracao final do video
bate exatamente com soma(scene.duration_seconds) -- a mesma duracao da
narracao concatenada (concat simples, sem overlap) -- o que os testes
verificam com ffprobe.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class SceneAsset:
    index: int
    image_path: Path
    audio_path: Path
    duration_seconds: float


def _ffmpeg_path_escape(path: str | Path) -> str:
    """Escapa um caminho para uso dentro de um valor de filtro FFmpeg
    (ex.: ass=..., subtitles=...), onde ':' e '\\' precisam de escape."""
    p = str(Path(path).resolve()).replace("\\", "/")
    p = p.replace(":", "\\:")
    return p


def _rendered_clip_durations(scenes: list[SceneAsset], crossfade_seconds: float) -> list[float]:
    """Duracao de cada clipe de imagem tal como renderizado pelo zoompan.

    Cada clipe, exceto o ultimo, e renderizado com `crossfade_seconds` extras
    no final: esse tempo extra e "doado" para a transicao xfade com o
    proximo clipe, em vez de ser roubado do tempo de tela de cada cena. O
    efeito (por telescopagem dos xfades sucessivos) e que a duracao final do
    video bate exatamente com soma(scene.duration_seconds) -- a mesma duracao
    da narracao concatenada (simples concat, sem overlap).
    """
    n = len(scenes)
    return [
        scene.duration_seconds + (crossfade_seconds if i < n - 1 else 0.0)
        for i, scene in enumerate(scenes)
    ]


def build_filter_complex(
    scenes: list[SceneAsset],
    width: int,
    height: int,
    fps: int,
    crossfade_seconds: float,
    ken_burns: bool,
    ass_path: Optional[Path],
) -> tuple[str, str, str]:
    """Retorna (filter_complex, video_out_label, audio_out_label)."""
    n = len(scenes)
    if n == 0:
        raise ValueError("nenhuma cena para montar")

    clip_durations = _rendered_clip_durations(scenes, crossfade_seconds)
    parts: list[str] = []

    for i, duration in enumerate(clip_durations):
        frames = max(1, round(duration * fps))
        # Cada entrada de imagem fornece exatamente 1 frame (-framerate 1 -t 1,
        # ver build_ffmpeg_command): o parametro `d` do zoompan e "frames de
        # saida por frame de ENTRADA", nao um total -- com um input incerto
        # (ex.: -loop 1 -t X, que gera X*framerate_padrao frames identicos),
        # zoompan multiplicaria `d` por cada um deles.
        if ken_burns:
            zoom_expr = "min(zoom+0.0008,1.12)"
            parts.append(
                f"[{i}:v]scale={width * 2}:{height * 2},"
                f"zoompan=z='{zoom_expr}':d={frames}:"
                f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps},"
                f"setsar=1,format=yuv420p[v{i}]"
            )
        else:
            # Sem zoompan: repete o unico frame de entrada (filtro `loop`) e
            # corta no tamanho exato (`trim`), ja no fps de saida.
            parts.append(
                f"[{i}:v]scale={width}:{height},setsar=1,format=yuv420p,fps={fps},"
                f"loop=loop=-1:size=1:start=0,trim=duration={duration:.3f}[v{i}]"
            )

    running_video = "v0"
    running_length = clip_durations[0]
    for i in range(1, n):
        offset = max(0.0, running_length - crossfade_seconds)
        out_label = f"vx{i}"
        parts.append(
            f"[{running_video}][v{i}]xfade=transition=fade:duration={crossfade_seconds}:"
            f"offset={offset:.3f}[{out_label}]"
        )
        running_video = out_label
        running_length = running_length + clip_durations[i] - crossfade_seconds

    video_label = running_video
    if ass_path is not None:
        parts.append(f"[{video_label}]ass='{_ffmpeg_path_escape(ass_path)}'[vout]")
        video_label = "vout"

    audio_inputs = "".join(f"[{n + i}:a]" for i in range(n))
    parts.append(f"{audio_inputs}concat=n={n}:v=0:a=1[narration]")
    audio_label = "narration"

    return ";".join(parts), video_label, audio_label


def build_ffmpeg_command(
    scenes: list[SceneAsset],
    out_path: Path,
    width: int,
    height: int,
    fps: int,
    crossfade_seconds: float,
    ken_burns: bool,
    ass_path: Optional[Path] = None,
    music_path: Optional[Path] = None,
    music_volume: float = 0.12,
) -> list[str]:
    n = len(scenes)
    filter_complex, video_label, audio_label = build_filter_complex(
        scenes, width, height, fps, crossfade_seconds, ken_burns, ass_path
    )

    cmd = ["ffmpeg", "-y"]
    for scene in scenes:
        # -framerate 1 -t 1 garante exatamente 1 frame de entrada por imagem
        # (ver build_filter_complex) -- a duracao real de cada clipe e
        # controlada so pelo filtro (zoompan `d` ou `loop`+`trim`).
        cmd += ["-loop", "1", "-framerate", "1", "-t", "1", "-i", str(scene.image_path)]
    for scene in scenes:
        cmd += ["-i", str(scene.audio_path)]

    final_audio_label = audio_label
    if music_path is not None:
        music_input_index = 2 * n
        cmd += ["-stream_loop", "-1", "-i", str(music_path)]
        filter_complex += (
            f";[{music_input_index}:a]volume={music_volume}[music];"
            f"[{audio_label}][music]amix=inputs=2:duration=first:dropout_transition=0[aout]"
        )
        final_audio_label = "aout"

    cmd += [
        "-filter_complex",
        filter_complex,
        "-map",
        f"[{video_label}]",
        "-map",
        f"[{final_audio_label}]",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(out_path),
    ]
    return cmd


def assemble_video(
    scenes: list[SceneAsset],
    out_path: str | Path,
    width: int,
    height: int,
    fps: int = 30,
    crossfade_seconds: float = 0.6,
    ken_burns: bool = True,
    ass_path: Optional[str | Path] = None,
    music_path: Optional[str | Path] = None,
    music_volume: float = 0.12,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ffmpeg_command(
        scenes,
        out_path,
        width,
        height,
        fps,
        crossfade_seconds,
        ken_burns,
        Path(ass_path) if ass_path else None,
        Path(music_path) if music_path else None,
        music_volume,
    )
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def concat_audio(paths: list[Path], out_path: str | Path) -> Path:
    """Concatena arquivos de audio (todos no mesmo formato/sample rate) em um
    unico arquivo, via demuxer concat do FFmpeg (sem reencodar: -c copy)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    filelist = out_path.with_suffix(".filelist.txt")
    # No demuxer concat (diferente dos filtros), ':' nao precisa de escape;
    # so normalizamos as barras para forward-slash.
    lines = [f"file '{str(Path(p).resolve()).replace(chr(92), '/')}'" for p in paths]
    filelist.write_text("\n".join(lines), encoding="utf-8")
    cmd = ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(filelist), "-c", "copy", str(out_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    filelist.unlink(missing_ok=True)
    return out_path


def probe(path: str | Path) -> dict:
    """ffprobe -> dict com duration, width, height e se ha stream de audio."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    video_streams = [s for s in data["streams"] if s["codec_type"] == "video"]
    audio_streams = [s for s in data["streams"] if s["codec_type"] == "audio"]
    return {
        "duration": float(data["format"]["duration"]),
        "width": video_streams[0]["width"] if video_streams else None,
        "height": video_streams[0]["height"] if video_streams else None,
        "has_audio": bool(audio_streams),
    }
