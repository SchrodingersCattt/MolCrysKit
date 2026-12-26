"""
Configuration module for MolCrysKit.

This module provides access to configuration parameters and constants used throughout the package.
"""

# Cartesian distance in Å below which a bond-rotation axis is degenerate.
BOND_ROTATION_AXIS_TOLERANCE = 1e-12

# Angle in radians below which a rotation matrix is treated as the identity by
# ``rotation_to_axis_angle``. The angle comes from ``atan2`` of the antisymmetric
# part, so the round-off of an identity matrix (about 1e-16) lies six orders of
# magnitude below it and a genuine rotation of 1e-8 rad lies two above it.
ROTATION_ZERO_ANGLE_TOLERANCE_RAD = 1e-10

# Angle in radians from pi within which ``rotation_to_axis_angle`` takes the
# axis from the +1 eigenvector instead of the antisymmetric part, which shrinks
# like sin(angle) there.
ROTATION_NEAR_PI_AXIS_TOLERANCE_RAD = 1e-7

# Smallest sine of the angle between a rotation and a half turn for which
# ``rotation_to_axis_angle`` still reads the sense of the axis from the
# antisymmetric part of the matrix. It is a floor on round-off, not a physical
# tolerance, and independent of ``ROTATION_ZERO_ANGLE_TOLERANCE_RAD``: a
# half turn built from a few matrix products or an SVD carries an antisymmetric
# part of at most about 5e-15 (25 eps, measured on Kabsch fits), so above this
# floor the sign is read from signal and below it the sense is arbitrary.
ROTATION_AXIS_SENSE_NOISE_FLOOR = 1e-14

# Angle in radians below which the SO(3) left Jacobian and its inverse are
# evaluated from their Taylor series, which has no cancellation, instead of the
# closed form, whose (1 - cos t) / t^2 and (t - sin t) / t^3 lose all digits as
# t -> 0. The series below carry ``SO3_JACOBIAN_SERIES_TERMS`` terms, enough to
# reach double precision at this angle.
SO3_JACOBIAN_SERIES_MAX_ANGLE_RAD = 0.5
SO3_JACOBIAN_SERIES_TERMS = 10

# Cartesian/half-space tolerance for BFDH plane and vertex deduplication.
BFDH_GEOMETRY_TOLERANCE = 1e-10

# Cartesian tolerance passed to periodic neighbor searches, in Angstrom.
PERIODIC_NEIGHBOR_TOLERANCE_A = 1e-8

# Largest cycle treated as a chemical ring in a periodic component, in atoms.
# Longer cycles there are pores of the net. Hydrogen completion also follows
# periodic images far enough to close a ring of this size.
PERIODIC_COMPONENT_MAX_RING_SIZE = 8

# Plane of the two H on a terminal sp2 atom, read from the atom it is bonded to
# (hydrogen completion). Pyramidality is the distance of that atom from the
# plane through its three unit bond vectors: 0 when planar, 1/3 at ideal
# tetrahedral angles; the limit lies about halfway. Below the minimum sine the
# substituents are too close to collinear to fix a plane.
TERMINAL_PLANE_MAX_PYRAMIDALITY = 0.15
TERMINAL_PLANE_MIN_SINE = 0.1

# Cartesian tolerance, in Angstrom, for rigid-molecule cell transforms: bond
# records versus coordinates, intramolecular vectors, and centre-of-mass drift.
CELL_TRANSFORM_RIGID_TOLERANCE_A = 1e-8

# Exact minimum-image lattice search (Fincke–Pohst shell enumeration).
LATTICE_MIC_CELL_DET_EPS = 1e-12
LATTICE_MIC_ROW_NORM_EPS = 1e-12
LATTICE_MIC_GRAM_SCHMIDT_EPS = 1e-24
LATTICE_MIC_LENGTH_EPS = 1e-18
LATTICE_MIC_SHELL_PADDING_A = PERIODIC_NEIGHBOR_TOLERANCE_A
LATTICE_MIC_ENUM_EPS = 1e-8
LATTICE_MIC_ENUM_MARGIN = 1e-9
# Largest displacement component (Angstrom or fractional) the image search takes.
# Above it float64 cannot resolve a step of one, and integer shifts overflow.
LATTICE_MIC_MAX_DISPLACEMENT = 2.0**52

# Distances within this tolerance, in Angstrom, belong to one polyhedron
# shell tier. Boundary checks also refuse a tier that sits closer than this
# to the search radius, because that tier may be incomplete.
SHELL_TIER_DISTANCE_TOLERANCE_A = 1e-4

# Occupancy tolerance shared by disorder predicates and summary reporting.
PARTIAL_OCCUPANCY_TOLERANCE = 1e-6

# Fractional-coordinate tolerance for deciding whether a CIF symmetry image is
# the same crystallographic site.  This is deliberately a coordinate-space
# tolerance: a small Cartesian distance alone does not make a general-position
# site special (for example, a site just off a mirror plane).
CIF_SYMMETRY_TOLERANCE = 1e-7

# Legacy full-cell CIFs sometimes repeat refined atom rows from the same orbit
# with sub-milliangstrom coordinate noise.  Keep their established canonical
# representative selection; true-ASU exports use CIF_SYMMETRY_TOLERANCE above.
CIF_LEGACY_COINCIDENCE_TOLERANCE_A = 0.01

# Minimum positive 3D cell volume accepted for symmetry analysis, in Angstrom^3.
MIN_PERIODIC_CELL_VOLUME_A3 = 1e-8

# Standard keys for disorder metadata
KEY_OCCUPANCY = "occupancy"  # Default: 1.0
KEY_DISORDER_GROUP = "disorder_group"  # Default: 0 as integer
KEY_ASSEMBLY = "assembly"  # Default: "" empty string
KEY_LABEL = "label"  # Default: Atom element symbol
KEY_ATOM_ID = "mck_atom_id"  # Stable identity within a crystal lineage
KEY_ISOTOPE = "isotope"  # Mass number; 0 means unspecified
KEY_FORMAL_CHARGE = "formal_charge"  # Per-site formal charge when explicit
KEY_FORMAL_CHARGE_KNOWN = "formal_charge_known"  # Distinguish unknown from neutral zero
KEY_SYM_OP_INDEX = "sym_op_index"  # Default: 0 as integer
KEY_ASYM_ID = "asym_id"  # Default: -1 as integer
KEY_SITE_SYMMETRY_ORDER = "site_symmetry_order"  # Default: 1 as integer
KEY_FRAC_X = "frac_x"  # CIF fractional x-coordinate
KEY_FRAC_Y = "frac_y"  # CIF fractional y-coordinate
KEY_FRAC_Z = "frac_z"  # CIF fractional z-coordinate
KEY_IMAGE_SHIFT = "image_shift"  # Integer lattice image, shape (n, 3)
KEY_UISO = "uiso"  # Isotropic displacement U, Angstrom^2
KEY_U_CART = "u_cart"  # Cartesian U tensor, flattened shape (n, 9)
KEY_BOND_RECORDS_INFO = "_molcrys_bond_records"  # ASE info: serialized contacts
KEY_BOND_CELL_INFO = "_molcrys_bond_cell"  # Basis of the serialized lattice images
# How far a serialized periodic contact vector may change, in Angstrom, and
# still be taken for the same contact after its atoms moved.
RESTORED_CONTACT_MAX_CHANGE_A = 0.5
# Molecules of two unit-cell replicas occupy one site when their centres are
# this close, in Angstrom, up to a lattice translation.
REPLICA_SITE_MATCH_TOLERANCE_A = 2.0
# Expansion bookkeeping for authoritative CIF bond images. These arrays are
# derived while reading; they are not crystallographic site labels.
KEY_SOURCE_ASU_INDEX = "mck_source_asu_index"
KEY_SOURCE_ASU_FRAC = "mck_source_asu_frac"

# Bounded chemistry-perception search and confidence thresholds. Coordinate
# cutoffs are in Angstroms; scores are squared bond-length residuals.
CHEMISTRY_PERCEPTION_CONFIG = {
    "MAX_EXHAUSTIVE_ASSIGNMENTS": 250_000,
    "COMPETITIVE_SCORE_GAP": 0.25,
    "SINGLE_BOND_DISTANCE": 1.75,
    "TRIPLE_BOND_DISTANCE": 1.58,
    "BOND_LENGTH_SIGMA": 0.08,
    # Chordless rings in this size window are the aromaticity candidates.
    # 4n+2 uses residue 2 modulo 4. The path cap stops dense fused systems
    # from turning ring discovery into an unbounded search.
    "AROMATIC_MIN_RING_SIZE": 5,
    # Include the ten-membered perimeter circuit of fused 5/7 systems such as
    # azulene.  The chordless and winding checks in the aromaticity authority
    # still bound the candidate graph before applying Hückel's rule.
    "AROMATIC_MAX_RING_SIZE": 10,
    "AROMATIC_RING_SEARCH_LIMIT": 20_000,
    # Geometry used to distinguish a graphically aromatic ring from a
    # saturated ring when hydrogen metadata are absent.  These are ring-level
    # tolerances, rather than per-edge bond cutoffs: planarity is the maximum
    # distance from the best-fit plane divided by the mean edge length, and
    # the bond metric is the mean edge length normalised by the expected
    # single-bond length for that element pair.  These defaults are deliberately
    # conservative until a reviewed CSD snapshot is promoted with
    # ``runtime_overrides`` from ``chemistry.aromaticity_calibration``.
    "AROMATIC_RING_PLANARITY_MAX": 0.05,
    "AROMATIC_RING_BOND_METRIC_AROMATIC_MAX": 0.96,
    "AROMATIC_RING_BOND_METRIC_SATURATED_MIN": 0.98,
    # Normalised spread large enough to identify two short and two long edges
    # in a ring.  A plain mean would hide that alternation and misclassify
    # cyclohexadienes, cyclopentadiene, or p-benzoquinone as aromatic.
    # Keep this deliberately conservative until the element-pair distributions
    # are calibrated against a reviewed Cambridge Structural Database export.
    "AROMATIC_RING_BOND_ALTERNATION_MAX": 0.06,
    # Neutral single-bond references used only to normalise the ring-wide
    # metric.  They are deliberately not classification cutoffs; unknown
    # pairs simply contribute no metric evidence.
    "AROMATIC_RING_SINGLE_BOND_LENGTHS": {
        ("C", "C"): 1.54,
        ("C", "N"): 1.47,
        ("C", "O"): 1.43,
        ("C", "S"): 1.82,
        ("N", "N"): 1.45,
        # Aromatic N--O has an ordinary-looking single-bond length; use the
        # observed heteroaromatic reference so it does not dominate the
        # ring-wide metric (the planarity check remains independent).
        ("N", "O"): 1.45,
        ("N", "S"): 1.75,
        ("O", "O"): 1.48,
        ("O", "S"): 1.64,
        ("S", "S"): 1.95,
    },
    "HUCKEL_ELECTRON_MODULUS": 4,
    "HUCKEL_ELECTRON_RESIDUE": 2,
    # A source order this close to an integer is that integer. Farther values,
    # including an OpenSMILES aromatic 1.5, stay unresolved Kekulé variables.
    "BOND_ORDER_INTEGRAL_TOLERANCE": 1.0e-8,
}

STEREOCHEMISTRY_CONFIG = {
    # Dimensionless signed tetrahedral volume below which 3D coordinates do
    # not support a stable handedness assignment.
    "MIN_NORMALIZED_TETRAHEDRAL_VOLUME": 1.0e-3,
    "MIN_DOUBLE_BOND_SIDE_COSINE": 0.1,
    # Prevent pathological highly connected/cyclic inputs from expanding an
    # unbounded hierarchical CIP digraph.
    "MAX_CIP_DIGRAPH_NODES": 10_000,
}

# Default batch sizes for shape-based carving operations (nanocluster, void).
# Shared between operations modules and the CLI layer.
DEFAULT_SHAPE_BATCH_SIZE = 100_000
DEFAULT_NANOCLUSTER_BATCH_SIZE = DEFAULT_SHAPE_BATCH_SIZE

# Safety multiplier on machine epsilon for scale-normalized degeneracy checks.
RING_CONFORMATION_TOLERANCE_FACTOR = 64.0

# Transition metals set
TRANSITION_METALS = {
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "La",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
}

# Global threshold factors for bond detection
BONDING_CONFIG = {
    "METAL_THRESHOLD_FACTOR": 0.5,
    "NON_METAL_THRESHOLD_FACTOR": 1.25,
    # Calibrated for coordination bonds (Cd-S ~2.6-2.9 Å, Cd-N ~1.8-2.5 Å);
    # kept in sync with constants.METAL_NON_METAL_THRESHOLD_FACTOR.
    "METAL_NON_METAL_THRESHOLD_FACTOR": 1.15,
    "DEFAULT_ATOMIC_RADIUS": 0.5,  # Used when atomic radius is not available
    "MAX_HYDROGEN_BOND_DISTANCE": 3.5,  # Maximum distance for hydrogen bonds in Angstroms
    "MIN_HYDROGEN_BOND_ANGLE": 120,  # Minimum angle for hydrogen bonds in degrees
    "MIN_COVALENT_DISTANCE": 0.8,  # Minimum distance for covalent bond detection
    "MAX_COVALENT_DISTANCE": 1.2,  # Maximum distance for covalent bond detection
    "SIGNIFICANT_ROTATION_ANGLE": 5,  # Minimum angle in degrees to consider for rotation
    "TYPICAL_HYDROGEN_X_DISTANCE": 1.5,  # Typical distance for H-X bonds
}

# Default bond lengths (in Angstroms)
BOND_LENGTHS = {
    "C-H": 1.09,
    "N-H": 1.01,
    "O-H": 0.96,
    "S-H": 1.34,
    "P-H": 1.42,
}

# Default coordination rules for common elements
COORDINATION_RULES = {
    "C": {"geometry": "tetrahedral", "target_coordination": 4},
    "N": {"geometry": "trigonal_pyramidal", "target_coordination": 3},
    "O": {"geometry": "bent", "target_coordination": 2},
    "S": {"geometry": "tetrahedral", "target_coordination": 4},
    "P": {"geometry": "tetrahedral", "target_coordination": 4},
}

# Electronegative elements that commonly participate in hydrogen bonding
ELECTRONEGATIVE_ELEMENTS = ["N", "O", "F"]

# Sp3 hybridized elements
SP3_ELEMENTS = ["C", "N", "O", "S", "P"]

# Configuration for disorder handling
# Proton-disordered hydrogen-bond networks ordered under the ice rules
# (analysis/disorder/ice_rules.py). Distances in Angstrom.
ICE_RULE_CONFIG = {
    "DONOR_ELEMENTS": ("O", "N", "F"),
    "MIN_DONOR_H": 0.6,  # covers X-ray (short) and neutron X-H lengths
    "MAX_DONOR_H": 1.25,
    "MIN_DONOR_DONOR": 2.3,  # donor-acceptor distance of a hydrogen bond
    "MAX_DONOR_DONOR": 3.2,
    # The two H sites of one bond are about 0.7-1.1 apart. Two H of one donor
    # can be this close too, but never count as a bond (donor-donor test).
    "SHARED_BOND_H_H": 1.5,
    # Two H further apart still share a bond if both point along it.
    "MAX_ALIGNED_H_H": 2.0,
    "MAX_HBOND_ANGLE_DEG": 35.0,  # H-donor-acceptor angle
    # Atoms this close to a donor are bonded to it (O-C, N-C, N-N).
    "MAX_DONOR_NEIGHBOUR": 1.7,
    "CLASH_H_H": 1.2,  # sites of different donors this close never coexist
    "OCCUPANCY_SUM_TOLERANCE": 0.12,  # per-donor sum vs whole number of H
    "MAX_SEARCH_STEPS": 1_000_000,  # decisions per solution before giving up
    "MAX_REPEATS": 50,  # repeated random draws before enumerating the rest
}


# Minimum time between progress reports, including before the first one.
PROGRESS_INTERVAL_SECONDS = 10

DISORDER_CONFIG = {
    "MIN_REPLICA_CONTACT_A": 0.65,  # existing random acceptance floor

    "SYMMETRY_SITE_RADIUS": 3.75,  # Maximum distance (in Angstroms) to consider symmetry-generated
    # atoms as competing for the same physical site
    "VALENCE_PRESCREEN_THRESHOLD": 1.95,  # Tightened to exclude salt interactions
    "HARD_SPHERE_THRESHOLD": 0.85,  # Small threshold. Applied to compatible atoms to allow normal packing
    "OVERLAP_SITE_THRESHOLD": 0.4,  # Below this distance, two atoms are at the same site (not a real bond)
    "DISORDER_CLASH_THRESHOLD": 2.2,  # Large threshold. Applied to COMPETING disorder parts to ensure split sites are exclusive
    # method="random" stops after this many consecutive occupancy-weighted
    # draws that add no new usable structure.  It does not depend on the
    # requested count, so a smaller count returns a prefix of a larger one.
    "RANDOM_MAX_REPEATS": 100,
    # Decimal places used to treat two partial occupancies as one orientation.
    # CIF occupancies are commonly reported to three or four places; five
    # places keeps 1/3-style values distinct without splitting float noise.
    "OCCUPANCY_KEY_DECIMALS": 5,
    # Fraction of the covalent-bond threshold below which two partial-occupancy
    # atoms are alternative sites. Ordinary bonds (C-C ~1.5 Å, O-H ~0.96 Å)
    # stay above this fraction of their own threshold; split sites and heavily
    # overlapped orientations fall below it.
    "OCCUPANCY_ALTERNATIVE_BOND_FRACTION": 0.55,
    # Free-refined occupancies of one split often sum slightly above 1.
    # 0.10 accepts 0.55+0.50 and still rejects unrelated partials such as 0.91+0.87.
    "OCCUPANCY_SUM_TOLERANCE": 0.10,
    # Two substituents of one ordered centre cannot belong to the same
    # orientation when the bond angle is tighter than this. Tetrahedral
    # (~109°) and octahedral (~90°) shells stay above it; interpenetrating
    # duplicate shells do not.
    "OCCUPANCY_MIN_SIMULTANEOUS_ANGLE_DEG": 80.0,
    # Cap on how far an accepted orientation's angle spread may sit above the
    # best shell. A real shifted orientation (~4°) stays inside; a mixed shell
    # (~19°) does not.
    "OCCUPANCY_ORIENTATION_STD_SLACK_DEG": 10.0,
    # Spread jump that separates a shifted copy from a mixed shell. The
    # acceptance window is the larger of this gap and the slack above, so a
    # copy whose spread sits just past 6° is still kept when it is inside
    # the slack. A mixed shell is dropped because it reuses atoms of a
    # tighter orientation.
    "OCCUPANCY_ORIENTATION_STD_GAP_DEG": 6.0,
    # Standard deviation of distance/bond-cutoff inside one orientation.
    # 0.08 accepts a same-element shell shifted by 0.2 Å (normalized spread
    # about 0.06 on a C–N contact) and rejects a mix of two shell radii
    # (about 0.10). Dividing by the pair cutoff lets different elements share
    # an orientation. A wider shift is not kept silently: the class raises
    # UnresolvedDisorderWarning.
    "OCCUPANCY_ORIENTATION_RADIUS_STD_FRACTION": 0.08,
    # Directions closer than this are one substituent vertex. Symmetry copies
    # piled on one tetrahedron collapse; vertices ~109° apart stay apart.
    "OCCUPANCY_SAME_VERTEX_ANGLE_DEG": 35.0,
    # Cap on substituent combinations when separating equal-occupancy orientations.
    "OCCUPANCY_MAX_ORIENTATION_COMBINATIONS": 20000,
    "ASSEMBLY_CONFLICT_THRESHOLD": 2.2,  # Large threshold for overlapping Assemblies
    # H-bond detection cutoff for SP clustering: H atoms within this distance of a
    # non-H atom are considered bonded.  Used to decide whether an H needs SP
    # clustering or is handled by valence/tetrahedral decomposition from its center.
    # Covers standard O-H (~0.96 Å), N-H (~1.01 Å), and short X-ray H (~0.75 Å).
    "SP_H_BOND_DETECTION_CUTOFF": 1.5,
    # SP-completion for whole-molecule PART -n disorder on a special position.
    # These thresholds identify cases like 368K where most atoms overlap with a
    # symmetry mate, while a minority of off-special-position atoms complete the
    # molecule and should coexist rather than be treated as symmetry ghosts.
    "SP_COMPLETION_SITE_RADIUS": 3.0,
    "SP_COMPLETION_MATCH_DISTANCE": 1.5,
    "SP_COMPLETION_MIN_MATCH_FRAC": 0.55,
    "SP_COMPLETION_MAX_MATCH_FRAC": 0.75,
    "SP_COMPLETION_MIN_ATOMS": 10,
    "SP_COMPLETION_MIN_OCCUPANCY": 0.25,
    "SYMMETRY_GHOST_CLASH_THRESHOLD": 2.0,
    # H cleanup after SP-completion.  The C-H value mirrors BOND_LENGTHS["C-H"]
    # but remains here so the disorder post-processing thresholds stay together.
    "SP_COMPLETION_TOO_CLOSE_H_DISTANCE": 0.65,
    "SP_COMPLETION_RELOCATED_C_H_DISTANCE": 1.09,
    "SP_COMPLETION_UNDERCOORD_H_SEARCH": 1.7,
    # Orphan-H removal cutoffs (post-processing in _remove_orphan_hydrogens):
    "SHORTEST_HEAVY_BOND_A": 1.0,  # Å — no two non-H atoms are closer
    "ORPHAN_H_BOND_CUTOFF": 1.4,  # Å — H must have a heavy atom within this to not be orphan
    "WATER_O_H_CUTOFF": 1.4,  # Å — O-H bond for water completeness check
    "WATER_O_H_SWEEP_CUTOFF": 2.0,  # Å — wider sweep: remove H near an incomplete water O
    "WATER_O_HEAVY_BOND_CUTOFF": 2.0,  # Å — O-C/N/S/P bond cutoff (disqualifies O from being water)
    # Maximum neighbor count for tetrahedral/trigonal clique decomposition.
    # C(16,4) = 1820 candidates — manageable.  C(30,4) = 27405 — too slow.
    "CLIQUE_DECOMP_MAX_NEIGHBORS": 16,
    "SKIP_METAL_VALENCE_CHECK": True,  # Skip metal valence checks
    # Cap for fallback enumeration in the formula-based stoichiometry filter.
    # When random sampling yields too few valid solutions, enumerate up to this
    # many candidates and filter by formula before sampling.
    "FORMULA_FILTER_ENUM_CAP": 64,
    # Cartesian tolerance (Angstrom) for parent-symmetry mapping audits on
    # ordered disorder replicas.  Refinement noise and approximate images of
    # split components commonly sit near 0.2–0.5 Å; 0.35 Å is a permissive
    # default that still rejects clearly broken mappings.
    "PARENT_SYMMETRY_AUDIT_TOLERANCE": 0.35,
    # Pair-count times exact images. A larger proven box is refused instead
    # of answered with a fixed 27-image window. This is a resource bound,
    # not a distance approximation.
    "PARENT_SYMMETRY_EXACT_PAIR_BUDGET": 250_000_000,
}

# Bonding thresholds for disorder analysis
BONDING_THRESHOLDS = {
    # H/D with C, N, O, S, P
    "H_CNO_THRESHOLD_MIN": 0.6,
    "H_CNO_THRESHOLD_MAX": 1.4,
    # H/D with other elements
    "H_OTHER_THRESHOLD_MIN": 0.8,
    "H_OTHER_THRESHOLD_MAX": 1.8,
    # C, N, O with each other
    "CNO_THRESHOLD_MIN": 0.8,
    "CNO_THRESHOLD_MAX": 1.9,
    # C-N, C-O, N-O
    "CNO_PAIR_THRESHOLD_MIN": 0.8,
    "CNO_PAIR_THRESHOLD_MAX": 2.0,
    # General threshold for other element pairs
    "GENERAL_THRESHOLD_MIN": 0.5,
    "GENERAL_THRESHOLD_MAX": 2.2,
    # H-H unlikely to bond
    "HH_BOND_POSSIBLE": False,
    # Metal-Organic bonds threshold
    "METAL_NONMETAL_COVALENT_MAX": 2.05,  # Strict cutoff for Metal-Organic bonds
}

# Configuration for structure sanity checks.
# These thresholds are for *post-cleaning* validation of physical reasonableness.
# NOTE: distinct from DISORDER_CONFIG["HARD_SPHERE_THRESHOLD"] (=0.85) which applies
# during disorder resolution for compatible atoms.  The sanity-check scale factors
# apply to final cleaned structures and are therefore stricter.
SANITY_CHECK_CONFIG = {
    # Any-pair hard clash: d < scale × (r_i + r_j).  Default 0.6 is the final
    # acceptance bar used in the cleaning pipeline.
    "hard_clash_scale": 0.6,
    "hard_clash_tolerance": 0.0,
    # Intermolecular clash: only inter-molecule or same-molecule cross-image pairs.
    "intermolecular_clash_scale": 0.8,
    "intermolecular_clash_tolerance": 0.0,
    "ignore_hh_clashes": False,
    "max_clashes": 0,
    # Bond distance sanity: each bonded pair should satisfy
    # min_factor × expected ≤ d ≤ max_factor × expected
    "bond_distance_min_factor": 0.5,
    "bond_distance_max_factor": 1.5,
    # Conservative severe overlap screen for nonbonded sites in one molecule.
    # Half the sum of van der Waals radii gives a 1.20 Angstrom H-H cutoff.
    "intramolecular_nonbonded_vdw_scale": 0.5,
    # Partition-independent floors. Pairs that include hydrogen or a metal use
    # the light scale above (H···H 1.20 Å): that flags the 1.10 Å water
    # collision and still passes the 1.53 Å H···H contact in MAP_H and the
    # 2.56 Å Cu···Cu contact. Other pairs use the heavy scale (O···O 2.13 Å),
    # which flags the 2.07 Å water collision. The shortest heavy nonbonded
    # contact in the ordered examples is about 0.79 of the van der Waals sum,
    # so 0.70 stays under that. One scale cannot do both: O···O at 2.07 Å is
    # 0.68 of the sum, while those H···H and Cu···Cu contacts sit near 0.64.
    "nonbonded_heavy_vdw_scale": 0.70,
    # A perceived covalent edge longer than this multiple of the covalent-radius
    # sum is not a path for the nonbonded screen. Bonds in the ordered examples
    # stay at or below 1.07; O···O at 1.60 Å is 1.21 and would otherwise be
    # absorbed as a bond. Coordination edges always remain paths.
    "nonbonded_trusted_bond_factor": 1.15,
    # Donor–hydrogen–acceptor triples may use these floors instead of the van
    # der Waals screen. H···A 1.20 Å and D···A 2.20 Å keep a short hydrogen
    # bond, including linear O–H···O at 2.40 Å. The donor and acceptor elements
    # and the angle minimum are the hydrogen-bond settings in BONDING_CONFIG.
    "nonbonded_hbond_min_h_acceptor_A": 1.20,
    "nonbonded_hbond_min_donor_acceptor_A": 2.20,
    # Terminal elements for a geometry-inferred shared contact. An edge between
    # two of these is a path only when it is an isolated diatomic (H2, F2). The
    # set matches the overlap exception on #289; fold the two checks onto one
    # helper when that lands.
    "nonbonded_terminal_elements": frozenset({"H", "D", "T", "F"}),
    # Elements whose single-atom molecules indicate unresolved solvent/missing H
    "isolated_atom_elements": {"O", "N", "S", "P", "Se", "Te", "B", "Si"},
}

# Maximum coordination numbers for elements
MAX_COORDINATION_NUMBERS = {
    "H": 1,
    "D": 1,
    "C": 4,
    "Si": 4,
    "N": 4,
    "P": 4,  # Usually 3+1 for N/P with lone pair
    "O": 2,
    "S": 2,
    "Se": 2,
    "Te": 2,
    "F": 1,
    "Cl": 1,
    "Br": 1,
    "I": 1,
    # Common metals
    "Li": 4,
    "Na": 6,
    "K": 8,
    "Mg": 6,
    "Ca": 6,
    "Sr": 6,
    "Ba": 8,
    "Al": 4,
    "Ga": 4,
}

# Default coordination number if element is not in the map
DEFAULT_MAX_COORDINATION = 6

# Common solvents database for desolvation
COMMON_SOLVENTS = {
    "Water": {"formula": "H2O", "heavy_formula": "O", "aliases": ["H2O", "O"]},
    "Methanol": {
        "formula": "CH4O",
        "heavy_formula": "CO",
        "aliases": ["CH4O", "MeOH", "Methyl alcohol", "Methyl hydrate", "Wood spirit"],
    },
    "Ethanol": {
        "formula": "C2H6O",
        "heavy_formula": "C2O",
        "aliases": ["C2H6O", "EtOH", "Ethyl alcohol", "Grain alcohol"],
    },
    "Dichloromethane": {
        "formula": "CH2Cl2",
        "heavy_formula": "CCl2",
        "aliases": ["CH2Cl2", "DCM", "Methylene chloride", "Methylene dichloride"],
    },
    "DMF": {
        "formula": "C3H7NO",
        "heavy_formula": "C3NO",
        "aliases": ["C3H7NO", "Dimethylformamide", "Formamide, N,N-dimethyl-"],
    },
    "Chloroform": {
        "formula": "CHCl3",
        "heavy_formula": "CCl3",
        "aliases": ["CHCl3", "Trichloromethane", "Methenyl trichloride"],
    },
    "Acetone": {
        "formula": "C3H6O",
        "heavy_formula": "C3O",
        "aliases": ["C3H6O", "Propanone", "Beta-ketopropane", "Dimethyl ketone"],
    },
    "Toluene": {
        "formula": "C7H8",
        "heavy_formula": "C7",
        "aliases": ["C7H8", "Methylbenzene", "Phenylmethane"],
    },
    "THF": {
        "formula": "C4H8O",
        "heavy_formula": "C4O",
        "aliases": ["C4H8O", "Tetrahydrofuran", "Oxolane", "Furan, tetrahydro-"],
    },
    "Acetonitrile": {
        "formula": "C2H3N",
        "heavy_formula": "C2N",
        "aliases": ["C2H3N", "Ethanonitrile", "Methyl cyanide", "Cyano methane"],
    },
}

# Bounded orientation search for explicit chemical-edit placement policies.
CHEMICAL_EDIT_ORIENTATION_SAMPLES = 32

# Bounded periodic-net analysis. These caps are part of the reported settings.
# Raising them searches further; it does not turn a capped result into a proof.
NET_TOPOLOGY_CONFIG = {
    # Coordination sequences are counted on the periodic cover.
    "COORDINATION_SEQUENCE_DEPTH": 6,
    "COVER_BFS_STATE_LIMIT": 20000,
    # Barycentric folding is refused above this quotient size.
    "PRIMITIVE_NODE_LIMIT": 32,
    # Canonical labeling is exhaustive only at or below this size.
    "CANONICAL_NODE_LIMIT": 8,
    # Degree-class labelings times parallel-edge orders. The proof then
    # reduces one tree-gauged voltage matrix by Hermite form. This is not a
    # bounded search over GL(3, Z).
    "CANONICAL_BACKTRACK_LIMIT": 200000,
    # Reported with the analysis settings. The isomorphism proof does not
    # consult a residual matrix-entry bound or an LLL step limit.
    "BASIS_ENTRY_LIMIT": 1,
    "LLL_STEP_LIMIT": 64,
    "RING_LENGTH_LIMIT": 8,
    "RING_COUNT_LIMIT": 64,
    "RING_STATE_LIMIT": 8000,
    # Backtracking placements of one tile boundary. Hitting the cap does not
    # prove that no space-filling tiling exists.
    "TILING_ASSEMBLY_LIMIT": 20000,
    # Integer coefficient box for tile-interior comparisons. A larger box is
    # not searched, and the space-filling certificate is not issued.
    "TILING_NEIGHBOR_COEFFICIENT_LIMIT": 20000,
    "LINK_PAIR_LIMIT": 256,
    "LINK_IMAGE_LIMIT": 32,
    "DISCOVERY_PARTITION_LIMIT": 8,
    # Added to a contact cutoff when recording borderline pairs. Angstrom.
    "CONTACT_BORDERLINE_MARGIN_A": 0.2,
    # Float-to-fraction acceptance for linking coordinates, in Angstrom.
    "FRACTION_RESIDUAL_A": 1e-8,
    "FRACTION_DENOMINATOR_LIMIT": 1000000,
}

# --- Kinematic layer tolerance classes (see docs/kinematics.md, section 5) ---
# Analytic FK / rigid-fixture target error, in Angstrom.
KINEMATICS_RIGID_POSITION_TOL_A = 1e-10
# General FK and state round-trip agreement, in Angstrom.
KINEMATICS_POSITION_TOL_A = 1e-8
# Endpoint fit acceptance under the declared model, in Angstrom.
KINEMATICS_FIT_POSITION_TOL_A = 1e-6
# Hard constraint residual classes: positions in Angstrom, angles in radians.
KINEMATICS_CONSTRAINT_POSITION_TOL_A = 1e-6
# Padding of the measured endpoint bond-length envelope for a declared skeleton.
KINEMATICS_CONSERVED_BOND_TOLERANCE_A = 0.05
# Maximum extra decompositions after a bounded-exact reaction fit is refused.
KINEMATICS_REACTION_JOINT_RETRIES = 3
KINEMATICS_CONSTRAINT_ANGLE_TOL_RAD = 1e-6
KINEMATICS_STEREO_COSINE_TOL = 1e-6
# Agreement between analytic tangent blocks and central finite differences.
KINEMATICS_DERIVATIVE_REL_TOL = 1e-5
# Flexible-body attachment reconstruction and local-mode reconstruction.
KINEMATICS_RECONSTRUCTION_TOL_A = 1e-6
KINEMATICS_CARTESIAN_GAUGE_TOL = 1e-10
KINEMATICS_ATTACHMENT_FRAME_TOL = 1e-12
# Bounded pose-recovery work per finite component before rejecting an exact
# endpoint. These are solver iteration budgets, not geometry tolerances.
KINEMATICS_ENDPOINT_SKELETON_ITERATIONS = 20
KINEMATICS_ENDPOINT_TRANSPORT_ITERATIONS = 64
# Rotation-gauge rejection tolerance for a dimensionless Cartesian cell map.
KINEMATICS_CELL_ROTATION_GAUGE_TOL = 1e-10
# Numerical lower bound for each fixed trajectory-metric scale, Angstrom per
# unit tangent coordinate. This is a gauge regularizer, not a physical energy.
KINEMATICS_REFERENCE_METRIC_FLOOR_A = KINEMATICS_POSITION_TOL_A
# Fraction of a frozen contact screen's per-atom skin bound used when
# backtracking an uncovered optimizer trial to a safe restart point.
KINEMATICS_CONTACT_RESTART_FRACTION = 0.9
# Default maximum Frobenius norm of the Cartesian logarithmic strain tensor.
KINEMATICS_DEFAULT_MAX_STRAIN = 0.05
# Contact screen: lower bound on a nonbonded heavy-atom separation, Angstrom.
KINEMATICS_CONTACT_MIN_SEPARATION_A = 1.6

# Upper limit on temporary pair geometry rows while enumerating periodic images.
KINEMATICS_CONTACT_PAIR_BATCH_SIZE = 16384

# Extended XYZ provenance keys shared by the kinematic adapters and writer.
KINEMATICS_FRAME_CONTACT_POLICY = "kinematic_contact_policy"
KINEMATICS_FRAME_CONTACT_POLICY_ORIGIN = "kinematic_contact_policy_origin"
KINEMATICS_FRAME_CONTACT_POLICY_SCOPE = "kinematic_contact_policy_scope"

# Arc-export chord-contact diagnostics shared by ASE and crystal adapters.
KINEMATICS_FRAME_CHORD_CONTACT_STATUS = "kinematic_chord_contact_status"
KINEMATICS_FRAME_CHORD_CONTACT_LOSS = "kinematic_chord_contact_loss_A2"
KINEMATICS_FRAME_CHORD_CONTACT_EVALUATIONS = "kinematic_chord_contact_evaluations"
KINEMATICS_FRAME_CHORD_CV = "kinematic_chord_cv"

# Trust region and regularization for a linearized interval-restoration step.
KINEMATICS_RESTORATION_TANGENT_LIMIT = 0.12
KINEMATICS_RESTORATION_REGULARIZATION = 0.01
KINEMATICS_RESTORATION_LINEAR_ITERATIONS = 40
KINEMATICS_RESTORATION_GRADIENT_BATCH = 32

# Trial progress changes for local export chord refinement.
KINEMATICS_CHORD_PROGRESS_FRACTIONS = (0.05, 0.10, 0.20, 0.30)

# Soft torsion pull toward the reference joint value during contact-regularized
# IK. It is much smaller than the default ring angle weight of 1 and is not a
# torsional energy.
KINEMATICS_REFERENCE_TORSION_WEIGHT = 0.02
# Solve-node budget for adaptive continuation, not a continuous certificate.
KINEMATICS_CONTINUATION_MAX_SUBDIVISIONS = 8
# Dimensionless Frobenius radius of the frozen-screen strain ball.
# It is a coverage bound, not a chemical strain limit.
KINEMATICS_CELL_CONTACT_STRAIN_SKIN = 1e-2

# Cell-deformation constraints (docs/kinematics.md, section 7.2).
# Hard-constraint tolerance of a dimensionless cell residual handed to a solver;
# the established dimensionless cell class of the layer.
KINEMATICS_CELL_CONSTRAINT_TOL = KINEMATICS_POSITION_TOL_A
# Largest progress gap of the declared sampling used for a curve or chord that
# has no analytic bound. It is a stated density, never a continuity proof.
KINEMATICS_CELL_SAMPLING_MAX_GAP = 0.05
# Most progress values one sampled verdict may evaluate. A smaller ``max_gap``
# is refused instead of building an unbounded grid.
KINEMATICS_CELL_SAMPLING_MAX_POINTS = 1_000_000
# Largest log-strain mismatch (dimensionless) accepted between a declared curve
# function and its control nodes. It allows interpolation round-off only.
KINEMATICS_CELL_CURVE_NODE_TOL = 1e-10
# Dykstra budget and stopping tolerance for a cell strain outside the
# intersection of several constraints (dimensionless Frobenius units).
KINEMATICS_CELL_PROJECTION_MAX_ITERATIONS = 500
KINEMATICS_CELL_PROJECTION_TOL = 1e-12
# Orthonormality tolerance of a declared reference-axes frame.
KINEMATICS_CELL_AXES_TOL = 1e-10

# Grouping of partially occupied sites into alternative orientations
# (molcrys_kit.analysis.disorder.grouping). Lengths are in angstrom, angles in
# degrees; "radius sum" is the sum of the two covalent radii.
DISORDER_GROUPING_CONFIG = {
    "FULL_OCCUPANCY": 0.999,  # a site at or above this is in every alternative
    "OCCUPANCY_TOLERANCE": 0.02,  # refined occupancies that count as equal
    # Below this fraction of the radius sum two sites are one site.
    "CLASH_FRACTION": 0.7,
    "NEIGHBOR_CUTOFF_A": 3.2,  # search radius for neighbours of a site
    # Sites this small (by covalent radius) make wide angles, and two of them
    # with no common bonded neighbour cannot be closer than the contact distance.
    "LIGHT_RADIUS_A": 0.5,
    "LIGHT_CONTACT_A": 1.6,
    # Narrowest angle two simultaneous neighbours of a non-metal centre make.
    "MIN_ANGLE_LIGHT_DEG": 80.0,
    "MIN_ANGLE_DEG": 70.0,
    # Same, for a centre that is certainly there. Above the 70.5 degrees two
    # interpenetrating tetrahedra can reach, below the 90 degrees of an
    # octahedron or a four-membered ring.
    "MIN_ANGLE_CENTRE_DEG": 78.0,
    # Strongly distorted octahedra reach a little below that. When no
    # consistent split exists with the limit above, only angles under this one
    # are still ruled out. It stays above the 70.5 degrees of two
    # interpenetrating tetrahedra and at the 72 degrees of a pentagonal
    # bipyramid (IF7).
    "IMPOSSIBLE_ANGLE_CENTRE_DEG": 72.0,
    # A three-membered ring is a real bond at the far end of a 60 degree angle.
    "RING_BOND_RATIOS": (0.92, 1.04),
    "RING_ANGLES_DEG": (55.0, 66.0),
    # Search bounds: exact nodes per class and per structure, local-search
    # trials, largest class searched exactly, most alternatives per site.
    "EXACT_LIMIT": 64,
    "NODE_LIMIT": 60_000,
    "TOTAL_NODE_LIMIT": 600_000,
    "TRIAL_LIMIT": 1_500,
    "MAX_ALTERNATIVES": 6,
    "SAME_PLACE_A": 0.1,
    # Largest distance of a neighbour-occupancy sum from a whole number (and of
    # configuration weights from the refined occupancies) that still counts as
    # a complete set: rounding and free refinement of the occupancies.
    "CONSERVATION_TOLERANCE": 0.08,
    # Bound of the exact configuration search (a work limit, not physics).
    "CONFIGURATION_LIMIT": 20_000,
    # The solver trusts a set of alternatives only when their occupancies sum
    # to one within this: less means a partner is missing from the set (or the
    # site is partly vacant), more means some of them coexist.
    "UNIT_OCCUPANCY_SLACK": 0.1,
    # Symmetry images have the listed distances; this covers rounded coordinates.
    "ORIENTATION_TOLERANCE_A": 0.05,
    # Two groupings that draw different bonds and score closer than this (in
    # units of one ideal bond) are reported as ambiguous.
    "TIE_MARGIN": 1.0,
    # Bonds within this fraction of the radius sum are equally credible; inside
    # that band a gentle preference for the ideal length settles ties.
    "BOND_TOLERANCE": 0.15,
    "BOND_SLOPE": 0.5,
    "BOND_PENALTY": 4.0,  # weight lost per unit of ratio beyond the tolerance
    # Angular strain per unit of repulsion above the ideal arrangement, and cost
    # per square angstrom of scatter between bonds of one kind.
    "ANGLE_WEIGHT": 1.0,
    "LENGTH_WEIGHT": 50.0,
}
