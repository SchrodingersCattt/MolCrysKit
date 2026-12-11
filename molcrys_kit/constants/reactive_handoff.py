"""Names, versions and tolerances of the reactive-path handoff contract.

The handoff contract is the set of ``Atoms.info`` and ``Atoms.arrays`` keys
that an external path optimizer may rely on. Key names are part of the public
contract: change them only together with the schema version.
"""

# -- Schema identity ---------------------------------------------------------
REACTIVE_HANDOFF_SCHEMA = "molcrys_kit.reactive_handoff"
#: ``MAJOR.MINOR``. A reader refuses another major version. A higher minor
#: version only adds keys and stays readable.
REACTIVE_HANDOFF_VERSION = "1.0"
REACTIVE_ENDPOINTS_SCHEMA = "molcrys_kit.reactive_endpoints.v1"

# -- ``Atoms.info`` keys -----------------------------------------------------
HANDOFF_INFO_SCHEMA = "mck_handoff_schema"
HANDOFF_INFO_VERSION = "mck_handoff_version"
#: Trajectory-level JSON payload, percent-encoded so it survives extxyz.
HANDOFF_INFO_PAYLOAD = "mck_handoff_payload"
#: Per-image generator diagnostics, same encoding as the payload.
HANDOFF_INFO_IMAGE = "mck_handoff_image"
HANDOFF_INFO_IMAGE_COUNT = "path_image_count"
HANDOFF_INFO_IMAGE_INDEX = "path_image_index"
HANDOFF_INFO_LAMBDA = "path_lambda"
HANDOFF_INFO_KIND = "path_kind"
HANDOFF_INFO_CHARGE = "charge"
HANDOFF_INFO_MULTIPLICITY = "multiplicity"

# -- ``Atoms.arrays`` keys ---------------------------------------------------
HANDOFF_ARRAY_REACTANT_INDEX = "reactant_index"
HANDOFF_ARRAY_PRODUCT_INDEX = "product_index"
HANDOFF_ARRAY_PRODUCT_IMAGE_SHIFT = "product_image_shift"

# -- Tolerances --------------------------------------------------------------
#: Entrywise cell agreement required between endpoints and between images of a
#: fixed-cell path. Angstrom. Same value the reactive interpolator applies.
REACTIVE_FIXED_CELL_TOLERANCE_A = 1.0e-6
#: Images must advance along the path parameter by more than this amount.
REACTIVE_HANDOFF_LAMBDA_TOLERANCE = 1.0e-12
#: Decimal places kept when hashing coordinates for deterministic provenance.
REACTIVE_PROVENANCE_DIGEST_DECIMALS = 8
#: Shortest anchor-to-target separation that still defines a placement
#: direction. Angstrom.
REACTIVE_PLACEMENT_MIN_DIRECTION_A = 1.0e-8

# -- Example plane-wave/GPW input writer defaults ----------------------------
#: Starting values only. Convergence with respect to them is the caller's task.
CP2K_BAND_DEFAULT_CUTOFF_RY = 400.0
CP2K_BAND_DEFAULT_REL_CUTOFF_RY = 60.0
CP2K_BAND_DEFAULT_BASIS_SET = "DZVP-MOLOPT-SR-GTH"
CP2K_BAND_DEFAULT_POTENTIAL = "GTH-PBE"
#: Data files of the CP2K distribution that hold the default basis set and
#: potential. The MOLOPT basis sets are not in CP2K's default ``BASIS_SET``
#: file, so the deck names the file explicitly.
CP2K_BAND_DEFAULT_BASIS_SET_FILE = "BASIS_MOLOPT"
CP2K_BAND_DEFAULT_POTENTIAL_FILE = "GTH_POTENTIALS"
CP2K_BAND_DEFAULT_XC_FUNCTIONAL = "PBE"
CP2K_BAND_COORDINATE_DECIMALS = 10
