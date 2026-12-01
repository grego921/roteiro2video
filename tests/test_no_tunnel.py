"""Garante que nenhum CODIGO do repositorio tenta expor um servico do Colab
para a internet (ngrok/cloudflared/localtunnel/Gradio share=True) nem simula
atividade para evitar a desconexao por ociosidade (keep-alive). Isso viola a
FAQ do Colab e e proibido neste projeto -- ver README.md.

So varremos codigo (.py e as celulas de CODIGO do notebook), nao a
documentacao em Markdown -- README.md e DECISIONS.md citam esses termos de
proposito, para *explicar* a regra."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_PATTERNS = [
    r"ngrok",
    r"cloudflared",
    r"localtunnel",
    r"keep[-_]?alive",
    r"share\s*=\s*True",  # gradio share=True
    r"pyautogui",  # tipico em scripts de "clique automatico" anti-ociosidade
]

EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv"}
EXCLUDED_FILES = {Path(__file__).resolve()}  # cita os termos proibidos para explicar a regra


def _iter_python_files():
    for path in ROOT.rglob("*.py"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.resolve() in EXCLUDED_FILES:
            continue
        yield path, path.read_text(encoding="utf-8", errors="ignore")


def _iter_notebook_code_cells():
    for path in ROOT.rglob("*.ipynb"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            yield f"{path.relative_to(ROOT)} (celula de codigo #{i})", source


def test_no_tunnel_or_keepalive_code():
    violations = []
    for label, text in list(_iter_python_files()) + list(_iter_notebook_code_cells()):
        for pattern in FORBIDDEN_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                violations.append(f"{label}: padrao proibido '{pattern}'")
    assert not violations, "Codigo de tunel/keep-alive encontrado:\n" + "\n".join(violations)
