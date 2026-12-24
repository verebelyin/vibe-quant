"""Import layers of ``vibe_quant``: a lower layer never imports a higher one.

Function-level imports count too: they hide a wrong-direction dependency from the
import system, not from the next person who changes either side. ``TYPE_CHECKING``
imports do not count (nothing runs). ``KNOWN`` pins the violations that exist today as
``(file, imported package)``: a new one fails, and a fixed one must be deleted here.
"""

from __future__ import annotations

import ast
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[2] / "vibe_quant"

#: Lowest first. Root modules (``metrics.py``, ``bar_loader.py``, ...) are the shared
#: floor: every package may import them, and they should import no package.
_LAYERS: tuple[frozenset[str], ...] = (
    frozenset({"alerts", "data", "db", "dsl", "jobs", "logging", "risk", "strategies"}),
    frozenset({"liquidation", "overfitting", "screening", "validation"}),
    frozenset(
        {
            "bankroll",
            "discovery",
            "ethereal",
            "fast_tier",
            "paper",
            "portfolio",
            "research",
            "shadow",
        }
    ),
    frozenset({"api"}),
)
_RANK = {package: rank for rank, layer in enumerate(_LAYERS, start=1) for package in layer}

KNOWN: frozenset[tuple[str, str]] = frozenset(
    {
        ("data/indicator_compute.py", "api"),
        ("data/ingest.py", "shadow"),
        # dsl bytes are in the compiler hash: change these with the next compiler change.
        ("dsl/aux_data.py", "validation"),
        ("dsl/plugins/positioning.py", "validation"),
        ("dsl/plugins/taker.py", "validation"),
        ("engine_run.py", "data"),
        ("engine_run.py", "validation"),
        ("modeled_costs.py", "screening"),
        ("overfitting/pipeline.py", "discovery"),
        ("reconciliation.py", "logging"),
        ("screening/nt_runner.py", "discovery"),
    }
)


def _is_type_checking(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test)


def _imported_packages(tree: ast.AST) -> set[str]:
    """``vibe_quant`` packages imported anywhere outside a TYPE_CHECKING block."""
    found: set[str] = set()
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names = [f"{node.module}.{alias.name}" for alias in node.names]
        for name in names:
            parts = name.split(".")
            if parts[0] == "vibe_quant" and len(parts) > 1 and parts[1] in _RANK:
                found.add(parts[1])
        if _is_type_checking(node):
            assert isinstance(node, ast.If)
            stack.extend(node.orelse)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return found


def _violations() -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for path in _PACKAGE.rglob("*.py"):
        relative = path.relative_to(_PACKAGE)
        if relative.name == "__main__.py":
            continue  # entry points wire layers together
        rank = _RANK[relative.parts[0]] if len(relative.parts) > 1 else 0
        for package in _imported_packages(ast.parse(path.read_text(encoding="utf-8"))):
            if _RANK[package] > rank:
                out.add((relative.as_posix(), package))
    return out


def test_every_package_has_a_layer() -> None:
    packages = {p.parent.name for p in _PACKAGE.glob("*/__init__.py")}
    assert packages == set(_RANK)


def test_no_new_upward_import() -> None:
    violations = _violations()
    new = sorted(violations - KNOWN)
    fixed = sorted(KNOWN - violations)
    assert not new, f"lower layer imports a higher one; move the shared code down: {new}"
    assert not fixed, f"fixed: delete these from KNOWN: {fixed}"
