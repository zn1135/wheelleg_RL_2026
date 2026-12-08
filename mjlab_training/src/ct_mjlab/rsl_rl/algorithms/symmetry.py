"""Exact XZ sagittal-plane mirror symmetry transforms for 25-dim obs and 6-dim actions."""
from __future__ import annotations

import torch

_ANG_VEL_SIGN = (-1.0, 1.0, -1.0)
_GRAV_CMD_SIGN = (1.0, -1.0, 1.0)
_HIP_MIRROR_IDX = (2, 3, 0, 1)
_MOTOR_MIRROR_IDX = (3, 4, 5, 0, 1, 2)


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    """Reflect 25-dim actor observations across the body XZ plane (swap left/right, negate Y/roll/yaw)."""
    if obs.shape[-1] != 25:
        raise ValueError(f'Expected 25-dim obs, got shape {tuple(obs.shape)}')
    ang_sign = obs.new_tensor(_ANG_VEL_SIGN)
    vec_sign = obs.new_tensor(_GRAV_CMD_SIGN)
    hip_idx = torch.tensor(_HIP_MIRROR_IDX, dtype=torch.long, device=obs.device)
    act_idx = torch.tensor(_MOTOR_MIRROR_IDX, dtype=torch.long, device=obs.device)
    return torch.cat(
        (
            obs[..., 0:3] * ang_sign,
            obs[..., 3:6] * vec_sign,
            obs[..., 6:9] * vec_sign,
            -obs[..., 9:13].index_select(-1, hip_idx),
            -obs[..., 13:19].index_select(-1, act_idx),
            -obs[..., 19:25].index_select(-1, act_idx),
        ),
        dim=-1,
    )


def mirror_history(history: torch.Tensor) -> torch.Tensor:
    """Reflect 5-frame flattened 125-dim observation history across the body XZ plane."""
    if history.shape[-1] != 125:
        raise ValueError(f'Expected 125-dim history, got shape {tuple(history.shape)}')
    frames = history.reshape(*history.shape[:-1], 5, 25)
    return mirror_obs(frames).reshape_as(history)


def mirror_action(action: torch.Tensor) -> torch.Tensor:
    """Reflect 6-dim action [LF, LR, LW, RF, RR, RW] across the body XZ plane."""
    if action.shape[-1] != 6:
        raise ValueError(f'Expected 6-dim action, got shape {tuple(action.shape)}')
    act_idx = torch.tensor(_MOTOR_MIRROR_IDX, dtype=torch.long, device=action.device)
    return -action.index_select(-1, act_idx)


def mirror_latent(latent: torch.Tensor) -> torch.Tensor:
    """Reflect 3-dim base linear velocity latent [vx, vy, vz] across the body XZ plane."""
    if latent.shape[-1] != 3:
        raise ValueError(f'Expected 3-dim latent, got shape {tuple(latent.shape)}')
    return latent * latent.new_tensor(_GRAV_CMD_SIGN)
