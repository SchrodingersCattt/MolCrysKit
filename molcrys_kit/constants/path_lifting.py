"""Bounds for molecular path lifting and bounded detour search.

All lengths that scale with the cell are expressed as a fraction of the
shortest supplied periodic basis row of the segment's mean cell, so the same defaults apply to a
3 Angstrom and a 30 Angstrom lattice. The counts bound the search. They are
not chemical or energetic criteria.
"""

# Extra search radius, beyond the best image, for the images a lifting step
# compares under an injected metric (fraction of the shortest supplied periodic
# basis row). With the default Euclidean metric the best image always wins.
PATH_LIFTING_STEP_MARGIN_CELL_FRACTION = 0.5

# Largest relative cell change ||solve(mean_cell, cell_1 - cell_0)||_F allowed
# across one segment. A larger change almost always means that the two cells
# are written in different but equivalent lattice bases.
PATH_LIFTING_MAX_RELATIVE_CELL_STEP = 0.5

# Two metric values closer than this are one tie (metric units, Angstrom for
# the default metric). Ties resolve to the lexicographically smallest image
# shift, as in `molcrys_kit.utils.lattice_mic.minimum_image_cartesian`.
PATH_LIFTING_TIE_TOLERANCE = 1.0e-9

# Detour search defaults.
PATH_DETOUR_CANDIDATES = 8
PATH_DETOUR_MAX_IMAGES_PER_UNIT = 8
PATH_DETOUR_MAX_CHANGED_UNITS = 1
# Hard ceiling on the number of units that may leave their best image at once.
PATH_DETOUR_MAX_CHANGED_UNITS_LIMIT = 3
# Images are searched out to the shortest image length plus this fraction of
# the shortest supplied periodic basis row of the segment.
PATH_DETOUR_EXTRA_LENGTH_CELL_FRACTION = 1.0
# Upper bound on the number of whole-structure metric evaluations.
PATH_DETOUR_MAX_EVALUATIONS = 20000
# Upper bound on coefficients tried while listing the lattice shell of one
# unit. Independent of PATH_DETOUR_MAX_EVALUATIONS, which counts only the
# scores of whole assignments.
PATH_DETOUR_MAX_SHELL_EVALUATIONS = 20000
