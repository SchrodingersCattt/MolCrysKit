"""Numerical defaults for the variable-cell crystal correspondence search.

Every bound that limits the search lives here, so that no operation module
embeds a hidden count or threshold. Public configuration objects may override
all of them. Tolerances shared with the fixed-cell planner and CoFrame are
re-used from their own modules instead of being restated.
"""

from .coframe import (
    COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A,
    COFRAME_MAPPING_DEGENERACY_RMSD_A,
)

# Candidate cells. A candidate is an integer 3x3 matrix B with det B = +1 and
# the target lattice B @ L_target. MAX_BASIS_ENTRY bounds the entries of the
# change of basis between the Minkowski-reduced settings of the two cells (not of
# B itself), and the bound cannot be configured above BASIS_ENTRY_LIMIT.
CELL_CORRESPONDENCE_MAX_BASIS_ENTRY = 1
CELL_CORRESPONDENCE_BASIS_ENTRY_LIMIT = 4

# Largest accepted Hencky strain between the source lattice and a candidate
# target lattice, as the Frobenius norm of 0.5 * log(F F^T) with the
# deformation gradient F = inv(L_source) @ L_candidate. The strain is invariant
# under a rigid rotation of either cell. This is a screening bound for
# generating candidates, not a statement about what deformation is physical.
CELL_CORRESPONDENCE_MAX_STRAIN = 0.25

# Largest number of candidate cells that is evaluated further.
CELL_CORRESPONDENCE_MAX_CELLS = 8

# The search refuses to build more than this many basis combinations at once.
CELL_CORRESPONDENCE_MAX_BASIS_COMBINATIONS = 500_000

# Cell strains that agree to this many decimals are ordered by the distance of
# their basis from the identity, so the order does not follow rounding noise.
CELL_CORRESPONDENCE_ORDER_DECIMALS = 8

# Molecule assignments kept per candidate cell, and candidates kept overall.
CELL_CORRESPONDENCE_MAX_ASSIGNMENTS = 4
CELL_CORRESPONDENCE_MAX_CANDIDATES = 16

# Atom mappings. The isomorphism search bound equals the default of the
# fixed-cell planner, so both search the same mappings. Mappings whose centred
# RMSD is within the degeneracy bound of the best one count as equally good.
CELL_CORRESPONDENCE_MAX_ISOMORPHISMS = 4096
CELL_CORRESPONDENCE_MAX_ATOM_MAPPINGS = 4
CELL_CORRESPONDENCE_MAPPING_DEGENERACY_RMSD_A = COFRAME_MAPPING_DEGENERACY_RMSD_A

# Periodic images. A target image whose centre-of-mass displacement exceeds the
# shortest one by no more than the window (Angstrom) is reported as an
# alternative, up to MAX_IMAGES per molecule pair.
CELL_CORRESPONDENCE_MAX_IMAGES = 4
CELL_CORRESPONDENCE_IMAGE_WINDOW_A = 0.5

# A molecule joined by periodic contacts is fitted in one cell. Candidate and
# source lattices must agree within this absolute tolerance (Angstrom per
# component), the bound fixed-cell CoFrame uses for identical lattices.
CELL_CORRESPONDENCE_CONTACT_LATTICE_TOLERANCE_A = COFRAME_FIXED_CELL_LATTICE_TOLERANCE_A
