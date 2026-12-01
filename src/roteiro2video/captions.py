"""Legendas: transcricao com timestamps por palavra (faster-whisper) e
exportacao para .srt (legenda classica) e .ass (com estilo word_highlight,
usando karaoke \\k, para "queimar" a palavra atual destacada via FFmpeg)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MIT_LICENSE_NOTE = "faster-whisper (MIT): https://github.com/SYSTRAN/faster-whisper"


@dataclass
class Word:
    text: str
    start: float
    end: float


def transcribe_with_timestamps(
    audio_path: str | Path,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
) -> list[Word]:
    """Transcreve audio_path e retorna a lista de palavras com timestamps.

    Doc: https://github.com/SYSTRAN/faster-whisper -- word_timestamps=True e
    passado para transcribe(), nao para o construtor de WhisperModel.

    device="cpu" por padrao: o ctranslate2 (backend do faster-whisper) e
    distribuido com binarios ligados a uma versao especifica de CUDA/cuBLAS
    (cu12); no Colab o torch instalado pode trazer uma CUDA mais nova
    (ex.: cu13), e ai device="cuda" falha com RuntimeError: Library
    libcublas.so.12 is not found or cannot be loaded -- ver DECISIONS.md.
    Transcrever a narracao (poucos segundos a poucos minutos de audio) com
    o modelo "small" e rapido o bastante em CPU para nao valer a pena
    perseguir a versao exata de CUDA que o ctranslate2 quer.
    """
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel  # import tardio
    from scipy.signal import resample_poly

    # faster-whisper so chama decode_audio() (que usa av.open(..., *
    # metadata_errors="ignore")) quando `audio` NAO e um np.ndarray. Em
    # versoes recentes do pacote `av` (>=16, testado ate 19.0.2) esse kwarg
    # foi removido -- TypeError: open() got an unexpected keyword argument
    # 'metadata_errors' -- ver DECISIONS.md. Decodificamos o audio nos
    # mesmos (soundfile, ja uma dependencia) e passamos o array pronto,
    # reamostrado para os 16kHz que o feature extractor do Whisper espera,
    # para nunca exercitar esse caminho quebrado.
    data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    target_sr = 16000
    if sample_rate != target_sr:
        from math import gcd

        g = gcd(sample_rate, target_sr)
        data = resample_poly(data, target_sr // g, sample_rate // g).astype(np.float32)

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(data, word_timestamps=True)
    words: list[Word] = []
    for segment in segments:
        for w in segment.words or []:
            text = w.word.strip()
            if text:
                words.append(Word(text=text, start=w.start, end=w.end))
    return words


def _format_srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, rem = divmod(rem, 60)
    secs, frac = divmod(rem, 1)
    millis = round(frac * 1000)
    if millis == 1000:
        millis = 0
        secs += 1
    return f"{int(hours):02d}:{int(minutes):02d}:{int(secs):02d},{millis:03d}"


def _format_ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, rem = divmod(rem, 60)
    secs, frac = divmod(rem, 1)
    centis = round(frac * 100)
    if centis == 100:
        centis = 0
        secs += 1
    return f"{int(hours)}:{int(minutes):02d}:{int(secs):02d}.{centis:02d}"


def _group_words(words: list[Word], group_seconds: float, max_words: int) -> list[list[Word]]:
    groups: list[list[Word]] = []
    buf: list[Word] = []
    for word in words:
        if buf and (word.end - buf[0].start > group_seconds or len(buf) >= max_words):
            groups.append(buf)
            buf = []
        buf.append(word)
    if buf:
        groups.append(buf)
    return groups


def write_srt(words: list[Word], out_path: str | Path, group_seconds: float = 4.0, max_words: int = 10) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    groups = _group_words(words, group_seconds, max_words)
    lines = []
    for i, group in enumerate(groups, start=1):
        start = _format_srt_timestamp(group[0].start)
        end = _format_srt_timestamp(group[-1].end)
        text = " ".join(w.text for w in group)
        lines.append(f"{i}\n{start} --> {end}\n{text}\n")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


_ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,{fontsize},&H00FFFFFF,&H0000FFFF,&H00000000,&H88000000,1,0,0,0,100,100,0,0,1,2,1,2,30,30,{marginv},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def write_ass(
    words: list[Word],
    out_path: str | Path,
    style: str = "word_highlight",
    width: int = 1920,
    height: int = 1080,
    group_seconds: float = 4.0,
    max_words: int = 8,
) -> Path:
    """Gera um .ass para queimar na legenda.

    style="word_highlight": cada grupo de palavras usa tags karaoke \\k (em
    centissegundos) para que o player/ffmpeg destaque a palavra atual
    (SecondaryColour) enquanto o resto fica na cor padrao (PrimaryColour).
    style="classic": igual a um .srt, sem destaque por palavra.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fontsize = max(28, height // 20)
    marginv = max(40, height // 12)
    header = _ASS_HEADER.format(width=width, height=height, fontsize=fontsize, marginv=marginv)

    groups = _group_words(words, group_seconds, max_words)
    lines = [header]
    for group in groups:
        start = _format_ass_timestamp(group[0].start)
        end = _format_ass_timestamp(group[-1].end)
        if style == "word_highlight":
            parts = []
            for w in group:
                k_centis = max(1, round((w.end - w.start) * 100))
                parts.append(f"{{\\k{k_centis}}}{w.text} ")
            text = "".join(parts).strip()
        else:
            text = " ".join(w.text for w in group)
        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}")

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return out_path
