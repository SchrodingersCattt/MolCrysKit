"""Numerical and enumeration limits for observation-based occupancy fitting."""

# The inverse fit returns a weight interval for each configuration. Bounding
# the number of configurations also bounds the number of linear programs.
DEFAULT_MAX_SITE_CONFIGURATIONS = 128
OCCUPANCY_FIT_FEASIBILITY_TOLERANCE = 1e-9
