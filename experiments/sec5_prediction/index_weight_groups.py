"""Exact full-dose support primitives for 16-slice weight groups (earlier target-set design).

The executable cell driver consumes these two operations: functional targets
come from the fixed path-integrated sparse couplings, and every target support
is removed jointly in one forward, never by adding singleton effects.
"""
from __future__ import annotations





def _coarse_ids(count: int) -> tuple[str, ...]:
    if count <= 0:
        raise ValueError("invalid coarse group count")
    return tuple(f"coarse16/contiguous/g{index:06d}" for index in range(count))


def _group_index(group_id: str) -> int:
    prefix = "coarse16/contiguous/g"
    suffix = group_id.removeprefix(prefix)
    if not group_id.startswith(prefix) or len(suffix) != 6 or not suffix.isdecimal():
        raise ValueError("invalid contiguous coarse group id")
    return int(suffix)
