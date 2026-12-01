"""Checkpoint e retomada.

manifest.json guarda o status de cada etapa global e de cada cena, junto com
um hash dos inputs que a geraram. Ao reexecutar o notebook/pipeline, qualquer
etapa cujo hash de input nao mudou e que ja esta "done" e pulada; o que mudou
(ou que ficou "failed") e refeito. Toda escrita e atomica (escreve em .tmp e
troca o nome), para nao corromper o manifesto se o runtime cair no meio.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

MANIFEST_VERSION = 1

# Status possiveis de uma etapa/cena.
PENDING = "pending"
DONE = "done"
FAILED = "failed"


def hash_inputs(*parts: Any) -> str:
    """Hash estavel (sha256) de qualquer combinacao de valores serializaveis em JSON."""
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class StepRecord:
    status: str = PENDING
    input_hash: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {"status": self.status, "input_hash": self.input_hash, "error": self.error}

    @classmethod
    def from_dict(cls, d: dict) -> "StepRecord":
        return cls(status=d.get("status", PENDING), input_hash=d.get("input_hash"), error=d.get("error"))


@dataclass
class Manifest:
    version: int = MANIFEST_VERSION
    steps: dict[str, StepRecord] = field(default_factory=dict)
    # scenes[str(index)][stage] -> StepRecord ("audio", "image", "captions")
    scenes: dict[str, dict[str, StepRecord]] = field(default_factory=dict)

    # -- consulta -----------------------------------------------------
    def is_step_done(self, key: str, input_hash: str) -> bool:
        rec = self.steps.get(key)
        return bool(rec and rec.status == DONE and rec.input_hash == input_hash)

    def is_scene_stage_done(self, index: int, stage: str, input_hash: str) -> bool:
        rec = self.scenes.get(str(index), {}).get(stage)
        return bool(rec and rec.status == DONE and rec.input_hash == input_hash)

    def failed_scenes(self) -> list[int]:
        out = []
        for idx_str, stages in self.scenes.items():
            if any(rec.status == FAILED for rec in stages.values()):
                out.append(int(idx_str))
        return sorted(out)

    # -- mutacao --------------------------------------------------------
    def mark_step(self, key: str, input_hash: str, status: str, error: Optional[str] = None) -> None:
        self.steps[key] = StepRecord(status=status, input_hash=input_hash, error=error)

    def mark_scene_stage(
        self, index: int, stage: str, input_hash: str, status: str, error: Optional[str] = None
    ) -> None:
        self.scenes.setdefault(str(index), {})[stage] = StepRecord(
            status=status, input_hash=input_hash, error=error
        )

    # -- (de)serializacao -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "steps": {k: v.to_dict() for k, v in self.steps.items()},
            "scenes": {
                idx: {stage: rec.to_dict() for stage, rec in stages.items()}
                for idx, stages in self.scenes.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Manifest":
        steps = {k: StepRecord.from_dict(v) for k, v in d.get("steps", {}).items()}
        scenes = {
            idx: {stage: StepRecord.from_dict(rec) for stage, rec in stages.items()}
            for idx, stages in d.get("scenes", {}).items()
        }
        return cls(version=d.get("version", MANIFEST_VERSION), steps=steps, scenes=scenes)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load_or_create(cls, path: str | Path) -> "Manifest":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
