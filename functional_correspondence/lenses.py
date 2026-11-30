"""Registered scalar predictive objectives for frozen lens items."""

from __future__ import annotations

import torch


def predictive_objective(
    token_log_prob: torch.Tensor,
    scored_token_mask: torch.Tensor,
    *,
    scored_target_bytes: int,
) -> torch.Tensor:
    """Return the float32 byte-normalized log probability of scored tokens only."""

    if not isinstance(token_log_prob, torch.Tensor) or not token_log_prob.is_floating_point():
        raise TypeError("token_log_prob must be a floating point torch tensor")
    if not isinstance(scored_token_mask, torch.Tensor) or scored_token_mask.dtype is not torch.bool:
        raise TypeError("scored_token_mask must be a Boolean torch tensor")
    if token_log_prob.shape != scored_token_mask.shape:
        raise ValueError("scored_token_mask must have the same shape as token_log_prob")
    if isinstance(scored_target_bytes, bool) or not isinstance(scored_target_bytes, int):
        raise TypeError("scored_target_bytes must be an integer")
    if scored_target_bytes <= 0 or not bool(torch.any(scored_token_mask)):
        raise ValueError("scored target must contain at least one byte and token")
    if not bool(torch.all(torch.isfinite(token_log_prob))):
        raise ValueError("token_log_prob must be finite")
    return torch.sum(token_log_prob[scored_token_mask], dtype=torch.float32) / scored_target_bytes
