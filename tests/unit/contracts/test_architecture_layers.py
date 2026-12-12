"""Ratchet the import boundaries of the shared mathematical kernels.

This is a static import contract, not a semantic clone detector. It states what
``periodic/``, ``geometry/`` and ``kinematics/`` may import today, so a domain
dependency cannot creep back into a kernel. Reference/backend parity and
migration tests belong to the implementation PRs that move a capability.

The boundaries are listed in ``docs/architecture.md``. Each exact exception
below is a consumer-side adapter; add one only with a written reason, never to
land new code.
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = _ROOT / "molcrys_kit"

# A kernel may import itself and the foundations listed here. Anything else
# directly under ``molcrys_kit`` counts as a domain, application or adapter
# module, so a package added later is refused by default.
_ALLOWED_IMPORTS = {
    "periodic": frozenset({"constants"}),
    "geometry": frozenset({"constants", "periodic", "utils"}),
}

# Packages a kernel must not import even though it may import others.
_FORBIDDEN_IMPORTS = {
    "kinematics": frozenset({"operations"}),
}

# Exact (file, import) edges that cross a boundary on purpose, with the reason.
_ADAPTER_EXCEPTIONS = {
    (
        "periodic/adapters.py",
        "molcrys_kit.periodic_adapters",
    ): (
        "Compatibility exports for the quotient graph's domain adapters. "
        "periodic.__getattr__ loads this module on first use, and "
        "periodic_adapters imports domain types only inside adapter entry "
        "points and under TYPE_CHECKING."
    ),
    (
        "geometry/regions.py",
        "molcrys_kit._bfdh_shape",
    ): (
        "BFDH construction needs SciPy and structures. regions imports the "
        "desktop adapter inside the classmethod, and under TYPE_CHECKING for "
        "annotations, so the region primitives stay NumPy-only."
    ),
}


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


def _crosses_boundary(owner: str, target: str) -> bool:
    """Whether ``owner`` may not import the absolute name ``target``."""
    parts = target.split(".")
    if len(parts) < 2 or parts[0] != "molcrys_kit" or parts[1] == owner:
        return False
    if parts[1] in _FORBIDDEN_IMPORTS.get(owner, frozenset()):
        return True
    allowed = _ALLOWED_IMPORTS.get(owner)
    return allowed is not None and parts[1] not in allowed


def _boundary_edges() -> set[tuple[str, str]]:
    edges = set()
    for owner in _ALLOWED_IMPORTS.keys() | _FORBIDDEN_IMPORTS.keys():
        for path in (_PACKAGE / owner).rglob("*.py"):
            for target in _import_targets(
                path.read_text(encoding="utf-8"), _package_name(path)
            ):
                if _crosses_boundary(owner, target):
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


def test_boundary_rules_classify_imports():
    # Allowlisted kernels: foundations and the kernel's own modules pass.
    assert not _crosses_boundary("periodic", "molcrys_kit.constants.config")
    assert not _crosses_boundary("periodic", "molcrys_kit.periodic.graph")
    assert not _crosses_boundary("geometry", "molcrys_kit.periodic._lattice")
    assert not _crosses_boundary("geometry", "molcrys_kit.utils.lattice_mic")
    # Domain packages, top-level adapter modules and unknown names do not.
    assert _crosses_boundary("periodic", "molcrys_kit.utils.lattice_mic")
    assert _crosses_boundary("periodic", "molcrys_kit.structures.crystal")
    assert _crosses_boundary("periodic", "molcrys_kit.periodic_adapters")
    assert _crosses_boundary("geometry", "molcrys_kit.kinematics.model")
    assert _crosses_boundary("geometry", "molcrys_kit._bfdh_shape")
    assert _crosses_boundary("geometry", "molcrys_kit.a_package_added_later")
    # Third-party and standard-library imports are not package dependencies.
    assert not _crosses_boundary("periodic", "numpy")
    assert not _crosses_boundary("geometry", "scipy.spatial")
    # kinematics is a denylist: only operations is refused.
    assert _crosses_boundary("kinematics", "molcrys_kit.operations.forward")
    assert not _crosses_boundary("kinematics", "molcrys_kit.structures.molecule")
    assert not _crosses_boundary("kinematics", "molcrys_kit.kinematics.model")
    # A package with no rule is unconstrained.
    assert not _crosses_boundary("operations", "molcrys_kit.analysis.disorder")


def test_no_new_reverse_dependencies_in_shared_kernels():
    unexpected = sorted(_boundary_edges() - _ADAPTER_EXCEPTIONS.keys())
    assert not unexpected, (
        "New dependency out of a shared kernel; move the domain adapter "
        f"to its consumer instead: {unexpected}"
    )


def test_remove_retired_adapter_exceptions():
    stale = sorted(_ADAPTER_EXCEPTIONS.keys() - _boundary_edges())
    assert not stale, (
        f"Remove retired edges from the architecture exception list: {stale}"
    )
