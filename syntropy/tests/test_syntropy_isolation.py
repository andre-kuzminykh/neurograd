"""Syntropy stands alone: it imports no other framework of the family, and it ships the contracts it reads."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import syntropy
from syntropy.contracts import ARTIFACT, JOURNAL, schema

PACKAGE = Path(syntropy.__file__).resolve().parent
OTHERS = ("neuronium", "pygmalion")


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
    assert len(files) >= 6
    for path in files:
        assert not imported_roots(path) & set(OTHERS), f"{path.name} imports another framework"


def test_importing_every_module_loads_no_other_framework() -> None:
    code = ("import sys; sys.path.insert(0, sys.argv[1]); "
            "import syntropy, syntropy.fewshot, syntropy.datasets, syntropy.journal, syntropy.contracts, "
            "syntropy.roles, syntropy.needs, syntropy.verify, syntropy.synth, syntropy.real, syntropy.build, "
            "syntropy.recipes, syntropy.evaluate, syntropy.artifacts, syntropy.cli, syntropy.train; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & set(sys.argv[2:])))")
    out = subprocess.run([sys.executable, "-c", code, str(PACKAGE.parent), *OTHERS], capture_output=True,
                         text=True, timeout=60, check=True)
    assert out.stdout.strip() == "[]"


def test_the_core_needs_nothing_but_the_standard_library() -> None:
    """Only the trainer may use third-party packages, and only when a recipe runs: importing it loads none."""
    heavy = ("torch", "transformers", "trl", "peft", "datasets", "accelerate", "bitsandbytes")
    for path in sorted(PACKAGE.rglob("*.py")):
        top = ast.parse(path.read_text(encoding="utf-8"), str(path)).body  # module level only: train.py imports
        roots = {a.name.split(".")[0] for n in top if isinstance(n, ast.Import) for a in n.names}  # inside run()
        roots |= {n.module.split(".")[0] for n in top if isinstance(n, ast.ImportFrom) and n.level == 0 and n.module}
        assert not roots & set(heavy), f"{path.name} imports a training library at module level"
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import syntropy, syntropy.train, syntropy.cli; "
            "print(sorted({m.split('.')[0] for m in sys.modules} & set(sys.argv[2:])))")
    out = subprocess.run([sys.executable, "-c", code, str(PACKAGE.parent), *heavy], capture_output=True, text=True,
                         timeout=60, check=True)
    assert out.stdout.strip() == "[]"


def test_the_contract_copies_ship_inside_the_package() -> None:
    for name, file in ((JOURNAL, "journal-1.schema.json"), (ARTIFACT, "artifact-1.schema.json")):
        path = PACKAGE / "contracts" / file
        assert json.loads(path.read_text(encoding="utf-8")) == schema(name)
        assert schema(name)["properties"]["format"]["const"] == name


def test_the_version_is_one_place() -> None:
    from syntropy._version import __version__

    assert syntropy.__version__ == __version__ == "0.2.0"
