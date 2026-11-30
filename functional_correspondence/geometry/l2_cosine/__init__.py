"""L1 functional amount, squared sign-split role profile and cosine role cost (the method's earlier geometry).

Modules (import them directly; this package imports nothing):

- ``amount_role_cost``: amount on all items (as L1-TV), squared sign-split role on D_role, ``K = 1 - cos``
  (geometry id ``l2-signsplit-squared-cosine/v1``)
- ``separation``: complete-Cartesian exact cosine separation (CPU reference and CUDA)
- ``certified_runner``: certified partial coupling (exact LP gap), kappa paths
- ``execution``: execution policy of the activation-unit couplings
"""
