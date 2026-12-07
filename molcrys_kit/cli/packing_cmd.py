"""Compile a strict JSON packing specification into the public Python API."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import click

from ._common import ALLOW_LOSSY_OCCUPANCY, write_structure


def _object(value, keys, *, required=()):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    unexpected = set(value) - set(keys)
    missing = set(required) - set(value)
    if unexpected or missing:
        raise ValueError(f"unexpected fields {sorted(unexpected)}, missing fields {sorted(missing)}")
    return dict(value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"repeated JSON key {key!r}")
        result[key] = value
    return result


def _region(value):
    from molcrys_kit.geometry.regions import ImplicitShape, RegionConstraint
    from molcrys_kit.operations.packing import PackingRegion

    spec = _object(value, {"shape", "center", "inside", "image", "atom_indices"}, required={"shape"})
    shape = _object(spec.pop("shape"), {"kind", "size", "radius", "semi_axes"}, required={"kind"})
    kind = shape.pop("kind")
    presets = {"box": (ImplicitShape.box, "size"), "sphere": (ImplicitShape.sphere, "radius"),
               "ellipsoid": (ImplicitShape.ellipsoid, "semi_axes")}
    if kind not in presets:
        raise ValueError(f"unknown packing shape {kind!r}")
    factory, parameter = presets[kind]
    shape = _object(shape, {parameter}, required={parameter})
    indices = spec.pop("atom_indices", None)
    return PackingRegion(RegionConstraint(factory(shape[parameter]), **spec), indices)


def _component(value):
    import numpy as np
    from ase import Atoms

    from molcrys_kit.kinematics.decomposition import DecompositionPolicy
    from molcrys_kit.kinematics.ring import RingPolicy
    from molcrys_kit.operations.packing import ArticulatedPolicy, EnsemblePolicy, PackingComponent, RigidPolicy
    from molcrys_kit.structures.molecular_template import MolecularPose, MolecularTemplate

    data = _object(value, {"template", "count", "name", "regions", "initial_poses", "conformation"},
                   required={"template", "count"})
    raw = _object(
        data.pop("template"),
        {"symbols", "positions", "identifier", "bonds", "anchor_index", "anchor_cartesian", "arrays"},
        required={"symbols", "positions"},
    )
    atoms = Atoms(raw.pop("symbols"), positions=raw.pop("positions"))
    arrays = _object(raw.pop("arrays", {}), {
        "mck_atom_id", "isotope", "formal_charge", "formal_charge_known", "stereochemistry",
    })
    for key, values in arrays.items():
        atoms.set_array(key, np.asarray(values))
    template = MolecularTemplate(atoms, **raw)
    data["regions"] = tuple(_region(region) for region in data.get("regions", ()))
    data["initial_poses"] = tuple(
        MolecularPose(template, **_object(pose, {"anchor_fractional", "orientation", "anchor"},
                                          required={"anchor_fractional"}))
        for pose in data.get("initial_poses", ())
    )
    conformation = data.pop("conformation", {"kind": "rigid"})
    spec = _object(conformation, {
        "kind", "positions", "probabilities", "ring", "decomposition", "joint_bounds_rad", "reference_weight",
    }, required={"kind"})
    kind = spec.pop("kind")
    if kind == "rigid":
        _object(spec, ())
        policy = RigidPolicy()
    elif kind == "ensemble":
        spec = _object(spec, {"positions", "probabilities"}, required={"positions"})
        variants = []
        for positions in spec.pop("positions"):
            variant_atoms = atoms.copy()
            variant_atoms.positions = np.asarray(positions, dtype=float)
            variants.append(replace(template, atoms=variant_atoms, connectivity=()))
        policy = EnsemblePolicy(variants, **spec)
    elif kind == "articulated":
        spec = _object(spec, {"ring", "decomposition", "joint_bounds_rad", "reference_weight"})
        if "ring" in spec:
            if "decomposition" in spec:
                raise ValueError("choose ring or torsional decomposition for a component")
            spec["ring"] = RingPolicy(**spec["ring"])
        if "decomposition" in spec:
            spec["decomposition"] = DecompositionPolicy(allow_untyped_bridges=False, **spec["decomposition"])
        policy = ArticulatedPolicy(**spec)
    else:
        raise ValueError(f"unknown conformation policy {kind!r}")
    return PackingComponent(template=template, conformation=policy, **data)


def _rules(data):
    from molcrys_kit.geometry.contacts import ContactRules

    data = _object(data, {
        "default_A", "radii_A", "type_limits_A", "pair_limits_A", "image_limits_A",
        "excluded_zero_pairs", "excluded_images", "tolerance_A",
    })
    for name, size in (("type_limits_A", 3), ("pair_limits_A", 3), ("image_limits_A", 4)):
        if name not in data:
            continue
        values = {}
        for row in data[name]:
            if len(row) != size:
                raise ValueError(f"{name} entries must have {size} values")
            key = tuple(row[:-1]) if size == 3 else (*row[:2], tuple(row[2]))
            if key in values and values[key] != row[-1]:
                raise ValueError(f"conflicting thresholds for {key!r}")
            values[key] = row[-1]
        data[name] = values
    return ContactRules(**data)


def _load_spec(path):
    from ase.io import read

    from molcrys_kit.operations.packing import PackingDomain, PackingOptions, PackingProblem

    root = _object(json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object), {
        "cell", "pbc", "components", "host", "contact_policy", "region_tolerance_A", "options",
    }, required={"cell", "pbc", "components"})
    host_path = root.pop("host", None)
    host = None if host_path is None else read(path.parent / host_path, index=0)
    domain = PackingDomain(root.pop("cell"), root.pop("pbc"))
    components = tuple(_component(item) for item in root.pop("components"))
    options = PackingOptions(**root.pop("options", {}))
    if "contact_policy" in root:
        root["contact_policy"] = _rules(root["contact_policy"])
    return PackingProblem(domain, components, host=host, **root), options


@click.command("pack")
@click.argument("spec", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the full packing status and inventory as JSON.")
@ALLOW_LOSSY_OCCUPANCY
def pack(spec: Path, output: Path, as_json: bool, allow_lossy_occupancy: bool) -> None:
    """Pack molecular templates described by a JSON specification."""
    from molcrys_kit.operations.packing import pack_molecules

    try:
        problem, options = _load_spec(spec)
    except (OSError, TypeError, ValueError, KeyError) as exc:
        raise click.ClickException(f"invalid packing specification: {exc}") from exc
    result = pack_molecules(problem, options)
    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, allow_nan=False))
    if not result.accepted:
        raise click.ClickException(f"{result.status.value}: {result.message}")
    write_structure(result.crystal, output, allow_lossy_occupancy=allow_lossy_occupancy)
    if not as_json:
        click.echo(f"Wrote {output}")
