"""Engine-neutral entry point for fixed-cell path-optimization input decks.

The reactive handoff contract (``docs/reactive-handoff.md``) is a list of ASE
images. A *writer* turns those images into the input files of one external
code. Writers sit behind one small interface so another code can be added
without touching the contract:

    writer(handoff, directory, **options) -> list[pathlib.Path]

``handoff`` is a :class:`~molcrys_kit.operations.ReactiveHandoff`: validated
images in one atom order and one cell, the declared total charge, the spin
multiplicity and the bookkeeping record. A writer only writes text. It must
not start a calculation, must not change coordinates, and must write the
declared charge and multiplicity explicitly.

The package contains no writer for a particular code and no engine keywords.
Register one with :func:`register_neb_input_writer`; the repository's
``examples/`` directory has a worked example writer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

NEBInputWriter = Callable[..., "list[Path]"]

_REGISTERED_WRITERS: dict[str, NEBInputWriter] = {}


def available_neb_input_writers() -> tuple[str, ...]:
    """Names accepted as ``engine`` by :func:`write_neb_input`."""
    return tuple(sorted(_REGISTERED_WRITERS))


def register_neb_input_writer(
    name: str, writer: NEBInputWriter, *, overwrite: bool = False
) -> None:
    """Register ``writer(handoff, directory, **options) -> list[Path]``."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("a writer needs a non-empty name")
    if not callable(writer):
        raise TypeError("writer must be callable")
    if not overwrite and key in available_neb_input_writers():
        raise ValueError(f"an input writer named {key!r} already exists")
    _REGISTERED_WRITERS[key] = writer


def _resolve_writer(engine: str) -> NEBInputWriter:
    key = str(engine).strip().lower()
    if key in _REGISTERED_WRITERS:
        return _REGISTERED_WRITERS[key]
    raise ValueError(
        f"no input writer named {engine!r}; registered: {list(available_neb_input_writers())}. "
        "Add one with register_neb_input_writer"
    )


def write_neb_input(
    images: Any,
    directory: str | Path,
    *,
    engine: str,
    **options: Any,
) -> list[Path]:
    """Write the input files of one external code for a fixed-cell path run.

    ``images`` is a :class:`~molcrys_kit.operations.ReactiveHandoff` or a
    sequence of ASE images that follow the handoff contract; they are
    validated first, so a deck is never written from images without a
    declared charge and multiplicity. ``options`` go to the writer. The
    returned paths start with the main input file. No calculation is run.
    """
    from ..operations.reactive_handoff import ReactiveHandoff, reactive_path_from_ase_images

    writer = _resolve_writer(engine)
    handoff = images if isinstance(images, ReactiveHandoff) else None
    if handoff is None:
        frames: Sequence[Any] = list(images)
        handoff = reactive_path_from_ase_images(frames)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    return [Path(item) for item in writer(handoff, target, **options)]


__all__ = [
    "available_neb_input_writers",
    "register_neb_input_writer",
    "write_neb_input",
]
