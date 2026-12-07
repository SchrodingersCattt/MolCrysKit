"""Ratchet selected mathematical/domain dependency boundaries.

This is a static import contract, not a semantic clone detector. The exact
legacy exceptions are tracked by #216. Reference/backend parity and migration
tests belong to the corresponding implementation PRs.
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = _ROOT / "molcrys_kit"

_DOMAIN_PACKAGES = frozenset({
    "analysis", "chemistry", "structures", "operations", "kinematics",
    "nets", "io", "model_building", "refinement", "cli",
})

_FORBIDDEN = {
    "periodic": _DOMAIN_PACKAGES,
    "geometry": _DOMAIN_PACKAGES | {"periodic"},
    "kinematics": frozenset({"operations"}),
}

# Exact file/import edges only. #216 will remove these while preserving the
# public adapter API; do not add a general exemption for the adapter package.
_PERIODIC_DEBT_216 = frozenset({
    ("periodic/adapters.py", "molcrys_kit.analysis.polyhedron_network"),
    ("periodic/adapters.py", "molcrys_kit.chemistry.models"),
    ("periodic/adapters.py", "molcrys_kit.structures.periodic_geometry"),
    ("periodic/algorithms.py", "molcrys_kit.chemistry.models"),
    ("periodic/algorithms.py", "molcrys_kit.chemistry.topology"),
})


def _import_targets(source: str, package: str) -> set[str]:
    """Collect absolute names of direct static imports, including local ones."""
    targets = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level:
                name = resolve_name("." * node.level + name, package)
            if node.module is None or name == "molcrys_kit":
                # 'from .. import operations' / 'from molcrys_kit import ...'
                targets.update(f"{name}.{alias.name}" for alias in node.names)
            else:
                targets.add(name)
    return targets


def _package_name(path: Path) -> str:
    # The containing directory is the package for both regular modules and
    # __init__.py. Relative imports inside function bodies count as well.
    return ".".join(path.parent.relative_to(_ROOT).parts)


def _forbidden_edges() -> set[tuple[str, str]]:
    edges = set()
    for owner, forbidden in _FORBIDDEN.items():
        for path in (_PACKAGE / owner).rglob("*.py"):
            for target in _import_targets(
                path.read_text(encoding="utf-8"), _package_name(path)
            ):
                parts = target.split(".")
                if (
                    len(parts) >= 2
                    and parts[0] == "molcrys_kit"
                    and parts[1] in forbidden
                ):
                    edges.add((path.relative_to(_PACKAGE).as_posix(), target))
    return edges


def test_import_target_resolution():
    assert _import_targets(
        """
from .. import operations
from ..analysis import something
from molcrys_kit import chemistry
from molcrys_kit.structures import crystal
from . import graph
import molcrys_kit.nets as nets

def deferred():
    from ..operations.forward import MolecularTemplate
""",
        "molcrys_kit.periodic",
    ) == {
        "molcrys_kit.operations",
        "molcrys_kit.analysis",
        "molcrys_kit.chemistry",
        "molcrys_kit.structures",
        "molcrys_kit.periodic.graph",
        "molcrys_kit.nets",
        "molcrys_kit.operations.forward",
    }


def test_no_new_reverse_dependencies_in_shared_kernels():
    edges = _forbidden_edges()
    unexpected = sorted(edges - _PERIODIC_DEBT_216)
    assert not unexpected, (
        "New reverse dependency in a shared kernel; move the domain adapter "
        f"to its consumer instead: {unexpected}"
    )


def test_remove_retired_periodic_debt_exceptions():
    stale = sorted(_PERIODIC_DEBT_216 - _forbidden_edges())
    assert not stale, (
        "Remove retired #216 edges from the architecture debt allowlist: "
        f"{stale}"
    )
