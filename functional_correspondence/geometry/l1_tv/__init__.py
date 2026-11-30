"""L1 functional amount, sign-split L1 role profile and total-variation (TV) role cost.

Modules (import them directly; this package imports nothing):

- ``amount_role_cost``: amount, signed role, TV cost (geometry id ``l1-signsplit-tv-unified-dfunc/v1``)
- ``separation``, ``separation_optimized``: complete-Cartesian exact-TV separation
- ``direct_grid_optimized``: direct readouts over the fixed kappa grid
- ``certified_runner``, ``certified_runner_optimized``: certified partial coupling (exact LP gap)
- ``execution``: execution policy of the activation-unit couplings
- ``coarse16_partition``, ``coarse16_separation``, ``coarse16_certified_runner``,
  ``coarse16_pinned_coupling``, ``coarse16_execution``: the same for 16-slice weight groups
"""
