"""Fail when filesystem paths are hardcoded outside src/config/paths.py.

Paths must come from src.config.paths so a data relocation is one edit.
Docstrings are ignored; temp/ and backup/ are not scanned.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOTS = ("src", "scripts")
ALLOWED_FILE = Path("src/config/paths.py").as_posix()
PREFIXES = ("dataset/", "dataset\\", "reports/", "reports\\", "mds/", "mds\\", "logs/", "logs\\")


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                if isinstance(body[0].value.value, str):
                    ids.add(id(body[0].value))
    return ids


def scan(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    skip = _docstring_nodes(tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in skip:
                continue
            if node.value.startswith(PREFIXES):
                hits.append((node.lineno, node.value))
    return hits


def main() -> int:
    violations: list[str] = []
    for root in ROOTS:
        for path in sorted(Path(root).rglob("*.py")):
            if path.resolve() in (Path(ALLOWED_FILE).resolve(), Path(__file__).resolve()):
                continue
            for lineno, value in scan(path):
                violations.append(f"{path.as_posix()}:{lineno}: {value!r}")
    if violations:
        print(f"hardcoded paths outside {ALLOWED_FILE}: {len(violations)}")
        for line in violations:
            print("  " + line)
        return 1
    print(f"path literals OK ({', '.join(ROOTS)} scanned, only {ALLOWED_FILE})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
