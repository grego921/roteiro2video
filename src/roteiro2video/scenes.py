"""Divisao do roteiro em cenas de 5-10s e geracao do prompt de imagem de cada uma.

Funciona totalmente sem LLM (heuristica por palavras/segundo + resumo simples
para o prompt de imagem). Se um `PromptLLM` (ver roteiro2video.llm) for
passado, ele e usado para refinar o image_prompt de cada cena.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Protocol

WORDS_PER_SECOND = 2.5


class PromptLLM(Protocol):
    """Interface minima que qualquer LLM opcional de apoio deve implementar."""

    def image_prompt(self, narration_text: str, style_prefix: str) -> str:
        ...


@dataclass
class Scene:
    index: int
    narration_text: str
    image_prompt: str
    estimated_seconds: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "narration_text": self.narration_text,
            "image_prompt": self.image_prompt,
            "estimated_seconds": self.estimated_seconds,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scene":
        return cls(**d)


def estimate_seconds(text: str, words_per_second: float = WORDS_PER_SECOND) -> float:
    words = len(text.split())
    return words / words_per_second if words_per_second > 0 else 0.0


_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")


def _split_sentences(paragraph: str) -> list[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(paragraph) if p.strip()]
    return parts or [paragraph]


def _split_long_sentence(sentence: str, max_words: int) -> list[str]:
    """Quebra uma frase longa demais em pedacos de ate max_words palavras,
    preferindo cortar em virgulas."""
    if len(sentence.split()) <= max_words:
        return [sentence]
    chunks = [c.strip() for c in sentence.split(",") if c.strip()]
    if len(chunks) <= 1:
        words = sentence.split()
        return [
            " ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)
        ]
    out: list[str] = []
    buf: list[str] = []
    for chunk in chunks:
        buf.append(chunk)
        if len(" ".join(buf).split()) >= max_words:
            out.append(", ".join(buf))
            buf = []
    if buf:
        out.append(", ".join(buf))
    return out


def _heuristic_image_prompt(narration_text: str, style_prefix: str) -> str:
    words = narration_text.split()
    summary = " ".join(words[:28])
    if len(words) > 28:
        summary += "..."
    return f"{style_prefix}, {summary}".strip(", ").strip()


def split_into_scenes(
    script_text: str,
    scene_seconds_min: float = 5.0,
    scene_seconds_max: float = 10.0,
    style_prefix: str = "",
    words_per_second: float = WORDS_PER_SECOND,
    llm: Optional[PromptLLM] = None,
) -> list[Scene]:
    """Divide o roteiro em cenas entre scene_seconds_min e scene_seconds_max.

    Estrategia: quebra em paragrafos -> frases; frases muito longas sao
    quebradas; frases/pedacos curtos sao agrupados ate atingir o alvo (a
    media entre min e max); se o acumulado passar do maximo, fecha a cena
    antes de incluir o pedaco que ultrapassaria.
    """
    if scene_seconds_min <= 0 or scene_seconds_min > scene_seconds_max:
        raise ValueError("scene_seconds_min deve ser > 0 e <= scene_seconds_max")

    max_words_per_chunk = int(scene_seconds_max * words_per_second)
    target_seconds = (scene_seconds_min + scene_seconds_max) / 2.0

    chunks: list[str] = []
    for paragraph in script_text.split("\n\n"):
        for sentence in _split_sentences(paragraph.replace("\n", " ")):
            chunks.extend(_split_long_sentence(sentence, max_words_per_chunk))

    scenes: list[Scene] = []
    buf: list[str] = []
    buf_seconds = 0.0

    def flush() -> None:
        nonlocal buf, buf_seconds
        if not buf:
            return
        text = " ".join(buf)
        scenes.append(
            Scene(
                index=len(scenes),
                narration_text=text,
                image_prompt="",  # preenchido abaixo
                estimated_seconds=round(estimate_seconds(text, words_per_second), 2),
            )
        )
        buf = []
        buf_seconds = 0.0

    for chunk in chunks:
        chunk_seconds = estimate_seconds(chunk, words_per_second)
        would_be = buf_seconds + chunk_seconds
        if buf and would_be > scene_seconds_max:
            flush()
        buf.append(chunk)
        buf_seconds += chunk_seconds
        if buf_seconds >= target_seconds:
            flush()
    flush()

    # Garante o minimo mesclando a ultima cena curta com a anterior, se houver
    # -- mas so se a fusao nao ultrapassar o maximo configurado (caso
    # contrario, preferimos deixar a ultima cena curta a estourar o maximo).
    if len(scenes) >= 2 and scenes[-1].estimated_seconds < scene_seconds_min:
        last = scenes.pop()
        prev = scenes[-1]
        merged_text = f"{prev.narration_text} {last.narration_text}"
        merged_seconds = round(estimate_seconds(merged_text, words_per_second), 2)
        if merged_seconds <= scene_seconds_max:
            scenes[-1] = Scene(
                index=prev.index,
                narration_text=merged_text,
                image_prompt="",
                estimated_seconds=merged_seconds,
            )
        else:
            scenes.append(last)

    for i, scene in enumerate(scenes):
        scene.index = i
        if llm is not None:
            scene.image_prompt = llm.image_prompt(scene.narration_text, style_prefix)
        else:
            scene.image_prompt = _heuristic_image_prompt(scene.narration_text, style_prefix)

    return scenes
