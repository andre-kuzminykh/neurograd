"""The family's rules, checked: contract copies do not drift, licences travel with each framework, and no
framework imports another."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from conftest import FRAMEWORKS, ROOT

CONTRACTS = sorted((ROOT / "contracts").glob("*.schema.json"))


def copies() -> list[Path]:
    """Every copy of a contract inside a framework's package (``<framework>/src/<pkg>/contracts/*.schema.json``)."""
    return sorted(p for f in FRAMEWORKS for p in (ROOT / f / "src").glob("*/contracts/*.schema.json"))


def test_the_canonical_contracts_are_there() -> None:
    assert [p.name for p in CONTRACTS] == ["artifact-1.schema.json", "journal-1.schema.json",
                                           "retrieval-1.schema.json"]


def test_every_contract_copy_is_byte_identical() -> None:
    found = copies()
    holders = {p.parents[3].name for p in found}  # <framework>/src/<pkg>/contracts/<file>
    assert {"neuronium", "syntropy"} <= holders  # the frameworks that read the contracts carry them
    for copy in found:
        canonical = ROOT / "contracts" / copy.name
        assert canonical.exists(), f"{copy} has no canonical file in contracts/"
        assert copy.read_bytes() == canonical.read_bytes(), f"{copy} drifted from contracts/{copy.name}"


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_licence_and_notice_travel_with_each_framework(framework: str) -> None:
    """The licence is the same file everywhere. Each NOTICE names its own framework, shares the family's
    copyright and licence lines, and states its own dependencies (only Neuronium has the pdf and pgvector extras;
    Syntropy's training extras are named in its own)."""
    assert (ROOT / framework / "LICENSE").read_bytes() == (ROOT / "LICENSE").read_bytes()
    notice = (ROOT / framework / "NOTICE").read_text(encoding="utf-8").splitlines()
    root = (ROOT / "NOTICE").read_text(encoding="utf-8").splitlines()
    assert notice[0] == framework.capitalize(), f"{framework}/NOTICE does not name {framework}"
    assert notice[1:4] == root[1:4], f"{framework}/NOTICE differs from the family's copyright and licence lines"
    assert ("pypdf" in "\n".join(notice)) == (framework == "neuronium"), "only Neuronium has the pdf extra"
    assert ("psycopg" in "\n".join(notice)) == (framework == "neuronium"), "only Neuronium has the pgvector extra"


def imported_roots(path: Path) -> set[str]:
    """Top-level names a module imports: ``import x``, ``from x import y`` and ``import_module("x")`` literals."""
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


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_no_framework_imports_another(framework: str) -> None:
    others = set(FRAMEWORKS) - {framework}
    files = sorted((ROOT / framework / "src").rglob("*.py"))
    assert files
    offenders = {str(p.relative_to(ROOT)): sorted(imported_roots(p) & others) for p in files
                 if imported_roots(p) & others}
    assert offenders == {}


def test_the_scan_would_catch_an_import(tmp_path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("import os\nfrom syntropy.fewshot import FewShotCompiler\n"
                   "import importlib\nimportlib.import_module('pygmalion.simulator')\n", encoding="utf-8")
    assert imported_roots(bad) == {"os", "syntropy", "importlib", "pygmalion"}


def test_the_validators_read_the_contracts_alike() -> None:
    """Syntropy's and Pygmalion's validators are copies of the host's: on the same instances and schemas they must
    report the same problems."""
    from neuronium.contracts import ARTIFACT, JOURNAL, RETRIEVAL, schema
    from neuronium.contracts import validate as host_validate
    from pygmalion.contracts import validate as pygmalion_validate
    from syntropy.contracts import validate as syntropy_validate

    passage = {"format": RETRIEVAL, "id": "e1", "owner": "u_1", "group": "", "at": "2026-12-09T10:00:00.000000",
               "text": "A made-up record", "kind": None}
    samples = [({"format": JOURNAL}, JOURNAL),
               ({"format": JOURNAL, "id": "jr_1", "ts": "2026-12-09T10:00:00", "actor": {"kind": "person"},
                 "action": "accept", "target": {"kind": "run"}, "origin": "human", "rating": 2}, JOURNAL),
               ({"format": ARTIFACT, "id": "a1", "kind": "spell", "producer": {"framework": "x", "component": "y"},
                 "created": "2026-12-09T10:00:00", "payload": {}}, ARTIFACT),
               ({**passage, "owner": ""}, RETRIEVAL),
               ({**passage, "at": "2026-12-09"}, RETRIEVAL),
               ({k: v for k, v in passage.items() if k != "group"}, RETRIEVAL)]
    for instance, contract in samples:
        sch = schema(contract)
        assert syntropy_validate(instance, sch) == pygmalion_validate(instance, sch) == host_validate(
            instance, contract) != []
    assert pygmalion_validate(passage, RETRIEVAL) == host_validate(passage, RETRIEVAL) == []
