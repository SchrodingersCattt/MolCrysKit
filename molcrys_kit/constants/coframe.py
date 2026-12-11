"""Numerical defaults for CoFrame molecular-frame path initialization.

CoFrame (Co-rotating Molecular-Frame Interpolation) reuses the matching,
rigid-motion, and lattice primitives of ``operations.interpolation``. Only the
thresholds that belong to the CoFrame entry point itself live here.
"""

# Key under ``MolecularCrystal.metadata`` that holds the CoFrame record.
COFRAME_METADATA_KEY = "coframe"
COFRAME_METADATA_SCHEMA_VERSION = 1

# Algorithm names recorded in output metadata.
COFRAME_ALGORITHM_NAME = "CoFrame"
COFRAME_VC_ALGORITHM_NAME = "VC-CoFrame"

# Default bound on the graph-isomorphism search. It equals the default of
# ``match_molecules`` and ``match_molecules_vc`` so both entry points search
# the same candidates.
COFRAME_DEFAULT_MAX_ISOMORPHISMS = 256

# Fixed-cell mode requires both lattices to agree within this absolute
# tolerance (Angstrom per component), the same bound ``match_molecules`` uses.
COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A = 1.0e-6

# A cell whose absolute volume is not above this value (cubic Angstrom) is
# refused as singular.
COFRAME_MIN_CELL_VOLUME_A3 = 1.0e-9

# Largest accepted distance (Angstrom) between a generated endpoint atom and
# the mapped input endpoint, modulo one lattice translation per molecule.
COFRAME_ENDPOINT_TOLERANCE_A = 1.0e-8

# Largest accepted deviation (Angstrom) of a residual-policy shape from the
# start shape at path parameter 0 and from the mapped end shape at 1, and the
# largest accepted drift of its mass-weighted centre from the origin at any
# evaluated path parameter.
COFRAME_RESIDUAL_SHAPE_TOLERANCE_A = 1.0e-8

# Two distinct atom mappings whose centred Kabsch RMSDs differ by no more than
# this value (Angstrom) are treated as equally good, so the correspondence is
# ambiguous and is not chosen automatically in the conformational mode.
COFRAME_MAPPING_DEGENERACY_RMSD_A = 1.0e-3

# A fitted rotation within this angle (radian) of pi has no unique shortest
# sense. The path stays deterministic; the molecule is flagged in metadata.
COFRAME_ROTATION_NEAR_PI_TOLERANCE_RAD = 1.0e-3

# A four-coordinate centre whose normalized signed volume is below this
# magnitude at either endpoint is reported as indeterminate, not compared.
COFRAME_STEREO_MIN_NORMALIZED_VOLUME = 5.0e-2

# Number of bonded neighbours that makes an atom a signed-volume centre.
COFRAME_STEREO_CENTER_DEGREE = 4
