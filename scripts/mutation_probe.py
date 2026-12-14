"""Run pytest with a deliberately broken piece of production code, in memory.

A numerical test is only worth having if it fails when the algorithm is wrong.
This script replaces one or more attributes of the installed package *inside the
pytest process*, then runs pytest. Nothing on disk changes. If the tests still
pass, either the mutation is equivalent on the scenarios they cover (say so in
the pull request) or a test is missing. See docs/numerical-testing.md, section 5.

Usage::

    python scripts/mutation_probe.py \\
        --patch "molcrys_kit.operations.kinematic_interval:_restoration_loss=lambda scanner: 0.0" \\
        -- tests/unit/kinematics/test_interval_numerical_stability.py -m numerical_stability

``--patch TARGET=EXPRESSION`` may be repeated. ``TARGET`` is
``package.module:attribute`` or ``package.module:Class.attribute``. ``EXPRESSION``
is a Python expression evaluated with ``original`` (the object being replaced),
``np`` (NumPy) and ``wrap`` (``wrap(f, g)`` is ``lambda *a, **k: g(f(*a, **k))``) in
scope. It is evaluated with ``eval``: this is a developer tool, do not pass it
text you did not write.

Examples of mutations: halve a contact threshold
(``lambda self, *a, **k: 0.5 * original(self, *a, **k)``), make a loss always
zero (``lambda scanner: 0.0``), drop a retraction
(``lambda self, chart, original_state, clipped: clipped``).
"""

from __future__ import annotations

import argparse
import importlib
import sys


def _resolve(target: str):
    module_name, _, attribute_path = target.partition(":")
    if not module_name or not attribute_path:
        raise SystemExit(f"bad target {target!r}: expected package.module:attribute")
    owner = importlib.import_module(module_name)
    *parents, name = attribute_path.split(".")
    for parent in parents:
        owner = getattr(owner, parent)
    return owner, name


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--patch",
        action="append",
        default=[],
        metavar="TARGET=EXPRESSION",
        help="replace TARGET by the value of EXPRESSION (repeatable)",
    )
    parser.add_argument(
        "pytest_args", nargs=argparse.REMAINDER, help="arguments after -- go to pytest"
    )
    options = parser.parse_args(argv)
    if not options.patch:
        raise SystemExit("give at least one --patch (use a trivial one to check the baseline)")

    import numpy as np
    import pytest

    namespace = {
        "np": np,
        "wrap": lambda inner, outer: (lambda *a, **k: outer(inner(*a, **k))),
    }
    for spec in options.patch:
        target, separator, expression = spec.partition("=")
        if not separator:
            raise SystemExit(f"bad --patch {spec!r}: expected TARGET=EXPRESSION")
        owner, name = _resolve(target)
        original = getattr(owner, name)
        replacement = eval(expression, {**namespace, "original": original})  # noqa: S307
        setattr(owner, name, replacement)
        print(f"mutation: {target} replaced by {expression}", file=sys.stderr)

    arguments = [a for a in options.pytest_args if a != "--"]
    return int(
        pytest.main(
            [
                "-p",
                "no:cacheprovider",
                "-W",
                "ignore",
                "--no-header",
                "-rf",
                "-q",
                "--tb=line",
                *arguments,
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
