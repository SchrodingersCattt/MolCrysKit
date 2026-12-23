"""
MolCrysKit: A Python toolkit for molecular crystal analysis and manipulation.

Start here instead of reading the source::

    mck -h                                      # common tasks, ready to run
    mck skills show operate-molecular-crystal   # edit or build a structure
    mck skills show analyze-molecular-crystal   # measure or check a structure
    mck skills show query-csd-structures        # search and export from the CSD

This toolkit provides functionality for parsing, analyzing, and manipulating
molecular crystal structures, with a particular focus on molecular crystals
where well-defined molecules occupy crystallographic sites.

``annotate_chemistry`` attaches an identity-preserving provisional graph;
``infer_chemistry`` refines that graph with bond, charge, and stereo semantics.
"""

# Version is owned by setuptools_scm and derived from the git tag at build /
# install time (see pyproject.toml [tool.setuptools_scm]). The generated
# molcrys_kit/_version.py is gitignored. Both fallbacks below cover users who
# install from an sdist that did not run setuptools_scm.
try:
    from molcrys_kit._version import __version__  # type: ignore[import-not-found]
except ImportError:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("molcrys-kit")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

# ---------------------------------------------------------------------------
# Lazy public API -- heavy imports are deferred to first access so that
# lightweight entry-points (``mck -h``, tab-completion, etc.) stay fast.
# ---------------------------------------------------------------------------

# Mapping: attribute name -> (module path, object name inside that module)
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    # structures
    "MolAtom": (".structures.atom", "MolAtom"),
    "CrystalMolecule": (".structures.molecule", "CrystalMolecule"),
    "MolecularCrystal": (".structures.crystal", "MolecularCrystal"),
    "CrystalTrajectory": (".structures.trajectory", "CrystalTrajectory"),
    "BondRecord": (".structures.records", "BondRecord"),
    "SiteRecord": (".structures.records", "SiteRecord"),
    # io
    "read_mol_crystal": (".io.cif", "read_mol_crystal"),
    # deterministic forward construction (Issue #172)
    "AverageAtomSite": (".operations.forward", "AverageAtomSite"),
    "ConstructionValidationError": (
        ".operations.forward",
        "ConstructionValidationError",
    ),
    "CrystalConstructionContext": (".operations.forward", "CrystalConstructionContext"),
    "ForwardConstructionContext": (".operations.forward", "ForwardConstructionContext"),
    "IncompatibleSiteError": (".operations.forward", "IncompatibleSiteError"),
    "InvalidOrientationError": (".operations.forward", "InvalidOrientationError"),
    "InvalidSymmetryError": (".operations.forward", "InvalidSymmetryError"),
    "MolecularAlternative": (".operations.forward", "MolecularAlternative"),
    "MolecularPose": (".operations.forward", "MolecularPose"),
    "MolecularTemplate": (".operations.forward", "MolecularTemplate"),
    "SiteSymmetryAnalysis": (".operations.forward", "SiteSymmetryAnalysis"),
    "StatisticalDisorderModel": (".operations.forward", "StatisticalDisorderModel"),
    "analyze_molecular_pose": (".operations.forward", "analyze_molecular_pose"),
    "analyze_site_symmetry": (".operations.forward", "analyze_site_symmetry"),
    "build_molecular_crystal": (".operations.forward", "build_molecular_crystal"),
    "build_orientational_disorder": (
        ".operations.forward",
        "build_orientational_disorder",
    ),
    "build_symmetry_complete_crystal": (
        ".operations.forward",
        "build_symmetry_complete_crystal",
    ),
    "construct_molecular_crystal": (
        ".operations.forward",
        "construct_molecular_crystal",
    ),
    "construct_statistical_disorder": (
        ".operations.forward",
        "construct_statistical_disorder",
    ),
    "prepare_construction_context": (
        ".operations.forward",
        "prepare_construction_context",
    ),
    "prepare_context_from_cif": (".operations.forward", "prepare_context_from_cif"),
    "select_ordered_realization": (".operations.forward", "select_ordered_realization"),
    # typed chemical edits and packing transfer
    "ChemicalAtomMapping": (".operations.chemical_edit", "ChemicalAtomMapping"),
    "ChemicalEdit": (".operations.chemical_edit", "ChemicalEdit"),
    "CounterfactualResult": (".operations.chemical_edit", "CounterfactualResult"),
    "CounterfactualStatus": (".operations.chemical_edit", "CounterfactualStatus"),
    "CrystalEditSpec": (".operations.chemical_edit", "CrystalEditSpec"),
    "CrystalInventory": (".operations.chemical_edit", "CrystalInventory"),
    "MoleculeInsertion": (".operations.chemical_edit", "MoleculeInsertion"),
    "PackingTransferPlan": (".operations.chemical_edit", "PackingTransferPlan"),
    "PlacementPolicy": (".operations.chemical_edit", "PlacementPolicy"),
    "RelaxationProtocol": (".operations.chemical_edit", "RelaxationProtocol"),
    "StoichiometryPolicy": (".operations.chemical_edit", "StoichiometryPolicy"),
    "apply_chemical_edit": (".operations.chemical_edit", "apply_chemical_edit"),
    "periodic_clash_diagnostics": (
        ".operations.chemical_edit",
        "periodic_clash_diagnostics",
    ),
    "transfer_packing": (".operations.chemical_edit", "transfer_packing"),
    "write_cf0": (".operations.chemical_edit", "write_cf0"),
    # chemistry
    "ChemistryIndeterminateError": (".chemistry", "ChemistryIndeterminateError"),
    "BondOrderOptions": (".chemistry", "BondOrderOptions"),
    "BondOrderResult": (".chemistry", "BondOrderResult"),
    "CrystalChemistry": (".chemistry", "CrystalChemistry"),
    "CrystalStereoClass": (".chemistry", "CrystalStereoClass"),
    "CrystalStereoIndeterminateError": (
        ".chemistry",
        "CrystalStereoIndeterminateError",
    ),
    "CrystalStereoReport": (".chemistry", "CrystalStereoReport"),
    "EntityRelationship": (".chemistry", "EntityRelationship"),
    "LineNotation": (".chemistry", "LineNotation"),
    "LineNotationError": (".chemistry", "LineNotationError"),
    "NamingIndeterminateError": (".chemistry", "NamingIndeterminateError"),
    "NamingKind": (".chemistry", "NamingKind"),
    "NamingParseError": (".chemistry", "NamingParseError"),
    "NamingResult": (".chemistry", "NamingResult"),
    "PeriodicTopology": (".chemistry", "PeriodicTopology"),
    "StereoDescriptor": (".chemistry", "StereoDescriptor"),
    "StereoKind": (".chemistry", "StereoKind"),
    "StereoReport": (".chemistry", "StereoReport"),
    "analyze_periodic_topology": (".chemistry", "analyze_periodic_topology"),
    "analyze_crystal_stereochemistry": (
        ".chemistry",
        "analyze_crystal_stereochemistry",
    ),
    "assign_stereochemistry": (".chemistry", "assign_stereochemistry"),
    "annotate_chemistry": (".chemistry", "annotate_chemistry"),
    "infer_chemistry": (".chemistry", "infer_chemistry"),
    "infer_bond_orders": (".chemistry", "infer_bond_orders"),
    "infer_bond_orders_array": (".chemistry", "infer_bond_orders_array"),
    "infer_bond_orders_arrays": (".chemistry", "infer_bond_orders_arrays"),
    "infer_bond_orders_from_arrays": (".chemistry", "infer_bond_orders_from_arrays"),
    "infer_bond_orders_batch": (".chemistry", "infer_bond_orders_batch"),
    "from_line_notation": (".chemistry", "from_line_notation"),
    "from_iupac_name": (".chemistry", "from_iupac_name"),
    "iupac_to_smiles": (".chemistry", "iupac_to_smiles"),
    "name_crystal": (".chemistry", "name_crystal"),
    "name_entity": (".chemistry", "name_entity"),
    "smiles_to_iupac": (".chemistry", "smiles_to_iupac"),
    "classify_entity_relationship": (".chemistry", "classify_entity_relationship"),
    "to_line_notation": (".chemistry", "to_line_notation"),
    # kinematics
    "ContactPolicy": (".kinematics", "ContactPolicy"),
    "RingPolicy": (".kinematics", "RingPolicy"),
    "RingModel": (".kinematics", "RingModel"),
    "build_ring_model": (".kinematics", "build_ring_model"),
    "IKProblem": (".kinematics", "IKProblem"),
    "IKResult": (".kinematics", "IKResult"),
    "IKStatus": (".kinematics", "IKStatus"),
    "ObservableTarget": (".kinematics", "ObservableTarget"),
    "ObservableSchedule": (".kinematics", "ObservableSchedule"),
    "CremerPopleObservable": (".kinematics", "CremerPopleObservable"),
    "solve_kinematic_ik": (".kinematics", "solve_kinematic_ik"),
    "plan_kinematic_continuation": (".kinematics", "plan_kinematic_continuation"),
    "RingConformationResult": (".operations", "RingConformationResult"),
    "RingConformationSolveError": (".operations", "RingConformationSolveError"),
    "RingEndpointMismatchError": (".operations", "RingEndpointMismatchError"),
    "RingInterpolationResult": (".operations", "RingInterpolationResult"),
    "RingVerification": (".operations", "RingVerification"),
    "set_ring_conformation": (".operations", "set_ring_conformation"),
    "interpolate_ring_conformation": (".operations", "interpolate_ring_conformation"),
    "KinematicModel": (".kinematics", "KinematicModel"),
    "KinematicState": (".kinematics", "KinematicState"),
    "KinematicTolerances": (".kinematics", "KinematicTolerances"),
    "EndpointPolicy": (".kinematics", "EndpointPolicy"),
    "EndpointRepresentationError": (".kinematics", "EndpointRepresentationError"),
    "KinematicError": (".kinematics", "KinematicError"),
    "UnsupportedStructureError": (".kinematics", "UnsupportedStructureError"),
    "evaluate_positions": (".kinematics", "evaluate_positions"),
    "interpolate_states": (".kinematics", "interpolate_states"),
    "fit_state": (".kinematics", "fit_state"),
    # periodic quotient graph
    "PeriodicQuotientGraph": (".periodic", "PeriodicQuotientGraph"),
    "adapt_periodic_graph": (".periodic", "adapt_periodic_graph"),
    "analyze_periodic_graph": (".periodic", "analyze_periodic_graph"),
    "periodic_rank": (".periodic", "periodic_rank"),
    "to_periodic_quotient_graph": (".periodic", "to_periodic_quotient_graph"),
    # periodic net topology
    "analyze_periodic_net_system": (".nets", "analyze_periodic_net_system"),
    "build_periodic_site_graph": (".nets", "build_periodic_site_graph"),
    "decompose_periodic_nets": (".nets", "decompose_periodic_nets"),
}


def __getattr__(name: str):
    if name == "Molecule":
        # Backward-compatibility alias
        from .structures.molecule import CrystalMolecule

        return CrystalMolecule

    if name in _LAZY_IMPORTS:
        module_path, attr = _LAZY_IMPORTS[name]
        import importlib

        mod = importlib.import_module(module_path, __name__)
        value = getattr(mod, attr)
        # Cache on the module so __getattr__ is not called again.
        globals()[name] = value
        return value

    # Lazy subpackage resolution: ``molcrys_kit.structures``, ``.io``, ``.chemistry``
    # were previously importable as attributes because the eager imports initialized
    # them.  Preserve that behaviour without paying the startup cost.
    _SUBPACKAGES = {
        "structures",
        "io",
        "chemistry",
        "operations",
        "analysis",
        "constants",
        "periodic",
        "nets",
        "kinematics",
    }
    if name in _SUBPACKAGES:
        import importlib

        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | {"Molecule", "__version__"})


__all__ = [
    "MolAtom",
    "CrystalMolecule",
    "MolecularCrystal",
    "CrystalTrajectory",
    "BondRecord",
    "SiteRecord",
    "read_mol_crystal",
    "AverageAtomSite",
    "ConstructionValidationError",
    "CrystalConstructionContext",
    "ForwardConstructionContext",
    "IncompatibleSiteError",
    "InvalidOrientationError",
    "InvalidSymmetryError",
    "MolecularAlternative",
    "MolecularPose",
    "MolecularTemplate",
    "SiteSymmetryAnalysis",
    "StatisticalDisorderModel",
    "analyze_molecular_pose",
    "analyze_site_symmetry",
    "build_molecular_crystal",
    "build_orientational_disorder",
    "build_symmetry_complete_crystal",
    "construct_molecular_crystal",
    "construct_statistical_disorder",
    "prepare_construction_context",
    "prepare_context_from_cif",
    "select_ordered_realization",
    "ChemicalAtomMapping",
    "ChemicalEdit",
    "CounterfactualResult",
    "CounterfactualStatus",
    "CrystalEditSpec",
    "CrystalInventory",
    "MoleculeInsertion",
    "PackingTransferPlan",
    "PlacementPolicy",
    "RelaxationProtocol",
    "StoichiometryPolicy",
    "apply_chemical_edit",
    "periodic_clash_diagnostics",
    "transfer_packing",
    "write_cf0",
    "ChemistryIndeterminateError",
    "BondOrderOptions",
    "BondOrderResult",
    "CrystalChemistry",
    "CrystalStereoClass",
    "CrystalStereoIndeterminateError",
    "CrystalStereoReport",
    "EntityRelationship",
    "LineNotation",
    "LineNotationError",
    "NamingIndeterminateError",
    "NamingKind",
    "NamingParseError",
    "NamingResult",
    "PeriodicTopology",
    "StereoDescriptor",
    "StereoKind",
    "StereoReport",
    "analyze_periodic_topology",
    "analyze_crystal_stereochemistry",
    "assign_stereochemistry",
    "annotate_chemistry",
    "infer_chemistry",
    "infer_bond_orders",
    "infer_bond_orders_array",
    "infer_bond_orders_arrays",
    "infer_bond_orders_from_arrays",
    "infer_bond_orders_batch",
    "from_line_notation",
    "from_iupac_name",
    "iupac_to_smiles",
    "name_crystal",
    "name_entity",
    "smiles_to_iupac",
    "classify_entity_relationship",
    "to_line_notation",
    "PeriodicQuotientGraph",
    "adapt_periodic_graph",
    "analyze_periodic_graph",
    "periodic_rank",
    "to_periodic_quotient_graph",
    "analyze_periodic_net_system",
    "build_periodic_site_graph",
    "decompose_periodic_nets",
    # kinematics
    "ContactPolicy",
    "RingPolicy",
    "RingModel",
    "build_ring_model",
    "IKProblem",
    "IKResult",
    "IKStatus",
    "ObservableTarget",
    "ObservableSchedule",
    "CremerPopleObservable",
    "solve_kinematic_ik",
    "plan_kinematic_continuation",
    "RingConformationResult",
    "RingConformationSolveError",
    "RingEndpointMismatchError",
    "RingInterpolationResult",
    "RingVerification",
    "set_ring_conformation",
    "interpolate_ring_conformation",
    "KinematicModel",
    "KinematicState",
    "KinematicTolerances",
    "EndpointPolicy",
    "EndpointRepresentationError",
    "KinematicError",
    "UnsupportedStructureError",
    "evaluate_positions",
    "interpolate_states",
    "fit_state",
    # Backward compatibility
    "Molecule",
]
