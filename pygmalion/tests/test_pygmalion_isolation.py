"""Pygmalion stands alone: it imports no other framework of the family."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pygmalion

PACKAGE = Path(pygmalion.__file__).resolve().parent
OTHERS = ("neuronium", "syntropy")


def imported_roots(path: Path) -> set[str]:
    """Top-level names a module imports (absolute imports and ``importlib.import_module("…")`` literals)."""
    roots: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
        elif (isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in
              ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant)):
            roots.add(str(node.args[0].value).split(".")[0])
    return roots


def test_no_module_imports_another_framework() -> None:
    files = sorted(PACKAGE.rglob("*.py"))
    assert len(files) >= 5
    for path in files:
        assert not imported_roots(path) & set(OTHERS), f"{path.name} imports another framework"


def test_importing_every_module_loads_no_other_framework() -> None:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import pygmalion, pygmalion.persona, pygmalion.simulator; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & set(sys.argv[2:])))")
    out = subprocess.run([sys.executable, "-c", code, str(PACKAGE.parent), *OTHERS], capture_output=True,
                         text=True, timeout=60, check=True)
    assert out.stdout.strip() == "[]"


def test_the_version_is_one_place() -> None:
    from pygmalion._version import __version__

    assert pygmalion.__version__ == __version__ == "0.1.0"
