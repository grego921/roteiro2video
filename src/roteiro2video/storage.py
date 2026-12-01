"""Camada de armazenamento do projeto.

So existe uma implementacao concreta (LocalStorage), apontando para uma pasta
local -- no Colab essa pasta e o Google Drive montado (ex.:
"/content/drive/MyDrive/roteiro2video/<project_id>"). Nenhum codigo especifico
de Colab (montagem de drive, etc.) entra aqui nem no resto do core: isso fica
no notebook.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any


class LocalStorage:
    """Armazena os arquivos do projeto em uma pasta local (ou Drive montado)."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def ensure_dir(self, *parts: str) -> Path:
        p = self.path(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def exists(self, *parts: str) -> bool:
        return self.path(*parts).exists()

    def write_bytes(self, data: bytes, *parts: str) -> Path:
        p = self.path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(p)
        return p

    def write_text(self, text: str, *parts: str) -> Path:
        p = self.path(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(p)
        return p

    def write_json(self, obj: Any, *parts: str) -> Path:
        return self.write_text(json.dumps(obj, ensure_ascii=False, indent=2), *parts)

    def read_json(self, *parts: str) -> Any:
        return json.loads(self.path(*parts).read_text(encoding="utf-8"))

    def read_text(self, *parts: str) -> str:
        return self.path(*parts).read_text(encoding="utf-8")

    def copy_in(self, source: str | Path, *parts: str) -> Path:
        """Copia um arquivo externo (ex.: upload do usuario) para dentro do projeto."""
        dest = self.path(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(dest)
        return dest

    def list_dir(self, *parts: str) -> list[Path]:
        p = self.path(*parts)
        if not p.exists():
            return []
        return sorted(p.iterdir())
