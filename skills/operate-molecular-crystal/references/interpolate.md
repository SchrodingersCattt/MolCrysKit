# Interpolation and Path Construction

The CLI interpolates crystal images between two endpoints:

```bash
mck operate interpolate start.cif end.cif -o path.extxyz \
  --method se3_screw --n-images 11 --include-endpoints
```

`--method` is only `se3_screw`, `com_so3`, or `slerp`. Require matching
chemistry, atom count, molecule mapping, and atom order. Inspect every image
for periodic jumps, overlaps, flips, and implausible cell changes. This
initializes a path; it is not a converged NEB or transition state.

The same three rigid methods are available as `interpolate_crystal`. Richer
path constructors are Python-only and are also initial guesses, not energies.

This molecule-wise interpolator is named CoFrame (Co-rotating Molecular-Frame
Interpolation). `interpolate_coframe` is its Python entry point. The default
`mode="rigid"` returns the frames of `interpolate_crystal`.
`mode="conformational"` also interpolates the change of molecular shape, so
the last frame reproduces the mapped end structure. Pass `variable_cell=True`
when the lattices differ. The conformational mode raises a `CoFrameError`
subclass instead of guessing when the atom mapping is ambiguous, the bond
graphs differ, or a four-coordinate centre is inverted:

```python
from molcrys_kit.io import read_mol_crystal
from molcrys_kit.operations import interpolate_coframe

start = read_mol_crystal("start.cif")
end = read_mol_crystal("end.cif")
frames = interpolate_coframe(start, end, mode="conformational", n_images=11)
print(frames[0].metadata["coframe"]["algorithm"])
```

Conformational interpolation mixes a rigid method with internal degrees of
freedom:

```python
from molcrys_kit.io import read_mol_crystal
from molcrys_kit.operations import (
    interpolate_crystal,
    interpolate_molecule_with_internal_dofs,
)

start = read_mol_crystal("start.cif")
end = read_mol_crystal("end.cif")
frames = interpolate_crystal(start, end, method="se3_screw", n_images=11)
conformers = interpolate_molecule_with_internal_dofs(
    start.molecules[0],
    end.molecules[0],
    n_images=11,
    rigid_method="se3_screw",
)
```

Reactive paths move independently rigid atom groups with a shared path
parameter. Indices refer to the global atom order from `reactant.to_ase()`.
If the product atom order differs, pass `product_index_by_reactant`. The
result is an initial guess for an external NEB, not a minimum-energy path:

```python
from molcrys_kit.operations import (
    BondChange,
    ReactivePathConfig,
    RigidGroup,
    interpolate_reactive_path,
)

result = interpolate_reactive_path(
    reactant,
    product,
    rigid_groups=[
        RigidGroup((0, 1, 2, 3), name="donor framework"),
        RigidGroup((5, 6, 7, 8, 9), name="acceptor"),
    ],
    bond_changes=[
        BondChange(0, 4, reactant_bonded=True, product_bonded=False),
        BondChange(4, 5, reactant_bonded=False, product_bonded=True),
    ],
    config=ReactivePathConfig(n_images=11),
)
```

Symmetry paths plan a crystallographic operation first, then generate proper
rigid motions. Planning raises `RigidReachabilityError` rather than
compressing bonds. A zero-displacement relabeling is rejected by default:

```python
from molcrys_kit.io import read_cif_symmetry, read_mol_crystal
from molcrys_kit.operations import (
    SymmetryPathConfig,
    build_symmetry_path_plan,
    interpolate_symmetry_path,
)

crystal = read_mol_crystal("input.cif")
operation = read_cif_symmetry("input.cif").operations[1]
plan = build_symmetry_path_plan(
    crystal,
    operation,
    config=SymmetryPathConfig(n_images=7, method="slerp"),
)
symmetry_frames = interpolate_symmetry_path(plan)
```

Periodic geometric candidates require an explicit product-atom map.
`PathRestraint` objects can be passed to this constructor and to IDPP
refinement. `refine_idpp_path` takes ASE `Atoms` images and keeps both
endpoints:

```python
from molcrys_kit.operations import (
    DistanceCoordinate,
    PathRestraint,
    interpolate_periodic_paths,
    refine_idpp_path,
)

restraint = PathRestraint(
    coordinate=DistanceCoordinate(atom_i=0, atom_j=1),
    targets=2.0,
    weights=1.0,
    name="bond-0-1",
)
# product_index_by_reactant is required and is not inferred.
periodic = interpolate_periodic_paths(
    reactant,
    product,
    product_index_by_reactant=product_index_by_reactant,
    restraints=(restraint,),
)
refined = refine_idpp_path(ase_images, restraints=(restraint,))
```

These are geometry operations, not electronic-state predictions. Validate
contacts before using a path to initialize a separate NEB or string
calculation.

The typical CLI product is a multi-frame ExtXYZ path. Follow the
multi-frame protocol in [verification](./verification.md): check every
frame with commands that already read all ExtXYZ frames, then inspect
adjacent-frame continuity in Python. A last-frame `mck analyze summary`
does not verify the whole path.

---
→ Return to [verification](./verification.md) after completing the edit.
