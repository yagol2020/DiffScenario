from __future__ import annotations
from typing import Optional
import numpy as np
import torch
REP_XY_HEADING_SPEED = 'xy_heading_speed'
REP_XY_COS_SIN = 'xy_cos_sin'
REP_AGENT_LOCAL_XY_COS_SIN = 'agent_local_xy_cos_sin'
REP_AGENT_LOCAL_DELTA_XY_COS_SIN = 'agent_local_delta_xy_cos_sin'

def _normalize_channel_dim(ndim: int, channel_dim: int) -> int:
    if channel_dim < 0:
        channel_dim += ndim
    if channel_dim < 0 or channel_dim >= ndim:
        raise ValueError(f'invalid channel_dim={channel_dim} for ndim={ndim}')
    return channel_dim

def convert_representation(traj, source: str, target: str, channel_dim: int=-1, current_state: Optional[object]=None, dt: float=0.1):
    if source == target:
        return traj
    if source == REP_XY_HEADING_SPEED and target == REP_XY_COS_SIN:
        return xy_heading_speed_to_xy_cos_sin(traj, channel_dim=channel_dim)
    if source == REP_XY_HEADING_SPEED and target == REP_AGENT_LOCAL_XY_COS_SIN:
        return xy_heading_speed_to_agent_local_xy_cos_sin(traj, channel_dim=channel_dim, current_state=current_state)
    if source == REP_XY_HEADING_SPEED and target == REP_AGENT_LOCAL_DELTA_XY_COS_SIN:
        return xy_heading_speed_to_agent_local_delta_xy_cos_sin(traj, channel_dim=channel_dim, current_state=current_state)
    if source == REP_XY_COS_SIN and target == REP_XY_HEADING_SPEED:
        return xy_cos_sin_to_xy_heading_speed(traj, channel_dim=channel_dim, current_state=current_state, dt=dt)
    if source == REP_AGENT_LOCAL_XY_COS_SIN and target == REP_XY_COS_SIN:
        world = agent_local_xy_cos_sin_to_xy_heading_speed(traj, channel_dim=channel_dim, current_state=current_state, dt=dt)
        return xy_heading_speed_to_xy_cos_sin(world, channel_dim=channel_dim)
    if source == REP_AGENT_LOCAL_DELTA_XY_COS_SIN and target == REP_XY_COS_SIN:
        world = agent_local_delta_xy_cos_sin_to_xy_heading_speed(traj, channel_dim=channel_dim, current_state=current_state, dt=dt)
        return xy_heading_speed_to_xy_cos_sin(world, channel_dim=channel_dim)
    if source == REP_AGENT_LOCAL_XY_COS_SIN and target == REP_XY_HEADING_SPEED:
        return agent_local_xy_cos_sin_to_xy_heading_speed(traj, channel_dim=channel_dim, current_state=current_state, dt=dt)
    if source == REP_AGENT_LOCAL_DELTA_XY_COS_SIN and target == REP_XY_HEADING_SPEED:
        return agent_local_delta_xy_cos_sin_to_xy_heading_speed(traj, channel_dim=channel_dim, current_state=current_state, dt=dt)
    raise ValueError(f'unsupported trajectory representation: {source!r} -> {target!r}')

def xy_heading_speed_to_xy_cos_sin(traj, channel_dim: int=-1):
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if torch.is_tensor(traj):
        (x, y, heading, _speed) = torch.unbind(traj, dim=channel_dim)
        return torch.stack((x, y, torch.cos(heading), torch.sin(heading)), dim=channel_dim)
    arr = np.asarray(traj)
    x = np.take(arr, 0, axis=channel_dim)
    y = np.take(arr, 1, axis=channel_dim)
    heading = np.take(arr, 2, axis=channel_dim)
    return np.stack((x, y, np.cos(heading), np.sin(heading)), axis=channel_dim).astype(arr.dtype, copy=False)

def xy_cos_sin_to_heading(traj, channel_dim: int=-1):
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if torch.is_tensor(traj):
        cos_h = traj.select(channel_dim, 2)
        sin_h = traj.select(channel_dim, 3)
        return torch.atan2(sin_h, cos_h)
    arr = np.asarray(traj)
    cos_h = np.take(arr, 2, axis=channel_dim)
    sin_h = np.take(arr, 3, axis=channel_dim)
    return np.arctan2(sin_h, cos_h).astype(arr.dtype, copy=False)

def xy_cos_sin_to_xy_heading_speed(traj, channel_dim: int=-1, current_state: Optional[object]=None, dt: float=0.1):
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if dt <= 0:
        raise ValueError(f'dt must be positive, got {dt}')
    if torch.is_tensor(traj):
        moved = traj.movedim(channel_dim, -2)
        xy = moved[..., :2, :]
        heading = torch.atan2(moved[..., 3, :], moved[..., 2, :])
        speed = _derive_speed_torch(xy, current_state, channel_dim, float(dt))
        out = torch.stack((xy[..., 0, :], xy[..., 1, :], heading, speed), dim=-2)
        return out.movedim(-2, channel_dim)
    arr = np.asarray(traj)
    moved = np.moveaxis(arr, channel_dim, -2)
    xy = moved[..., :2, :]
    heading = np.arctan2(moved[..., 3, :], moved[..., 2, :])
    speed = _derive_speed_numpy(xy, current_state, channel_dim, float(dt))
    out = np.stack((xy[..., 0, :], xy[..., 1, :], heading, speed), axis=-2)
    return np.moveaxis(out, -2, channel_dim).astype(arr.dtype, copy=False)

def _derive_speed_torch(xy: torch.Tensor, current_state: Optional[object], channel_dim: int, dt: float) -> torch.Tensor:
    T = xy.shape[-1]
    if T == 0:
        return xy[..., 0, :]
    if current_state is not None:
        cur = current_state
        if not torch.is_tensor(cur):
            cur = torch.as_tensor(cur, dtype=xy.dtype, device=xy.device)
        else:
            cur = cur.to(device=xy.device, dtype=xy.dtype)
        cur_channel_dim = _current_state_channel_dim(cur.ndim, channel_dim)
        cur = cur.movedim(cur_channel_dim, -1)
        cur_xy = cur[..., :2]
        first_delta = xy[..., :, 0] - cur_xy
        first_speed = torch.linalg.norm(first_delta, dim=-1, keepdim=True) / dt
    else:
        first_speed = torch.zeros(*xy.shape[:-2], 1, device=xy.device, dtype=xy.dtype)
    if T > 1:
        deltas = xy[..., :, 1:] - xy[..., :, :-1]
        rest_speed = torch.linalg.norm(deltas, dim=-2) / dt
        if current_state is None:
            first_speed = rest_speed[..., :1]
        return torch.cat((first_speed, rest_speed), dim=-1)
    return first_speed

def _derive_speed_numpy(xy: np.ndarray, current_state: Optional[object], channel_dim: int, dt: float) -> np.ndarray:
    T = xy.shape[-1]
    if T == 0:
        return xy[..., 0, :]
    if current_state is not None:
        cur = np.asarray(current_state, dtype=xy.dtype)
        cur_channel_dim = _current_state_channel_dim(cur.ndim, channel_dim)
        cur = np.moveaxis(cur, cur_channel_dim, -1)
        first_delta = xy[..., :, 0] - cur[..., :2]
        first_speed = np.linalg.norm(first_delta, axis=-1, keepdims=True) / dt
    else:
        first_speed = np.zeros((*xy.shape[:-2], 1), dtype=xy.dtype)
    if T > 1:
        rest_speed = np.linalg.norm(np.diff(xy, axis=-1), axis=-2) / dt
        if current_state is None:
            first_speed = rest_speed[..., :1]
        return np.concatenate((first_speed, rest_speed), axis=-1).astype(xy.dtype, copy=False)
    return first_speed.astype(xy.dtype, copy=False)

def xy_heading_speed_to_agent_local_xy_cos_sin(traj, channel_dim: int=-1, current_state: Optional[object]=None):
    if current_state is None:
        raise ValueError('current_state is required for agent-local representation')
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if torch.is_tensor(traj):
        moved = traj.movedim(channel_dim, -2)
        cur = _current_state_torch(current_state, channel_dim, moved)
        x = moved[..., 0, :]
        y = moved[..., 1, :]
        heading = moved[..., 2, :]
        cur_x = cur[..., 0].unsqueeze(-1)
        cur_y = cur[..., 1].unsqueeze(-1)
        cur_h = cur[..., 2].unsqueeze(-1)
        dx = x - cur_x
        dy = y - cur_y
        cos_h = torch.cos(cur_h)
        sin_h = torch.sin(cur_h)
        local_x = cos_h * dx + sin_h * dy
        local_y = -sin_h * dx + cos_h * dy
        delta_h = heading - cur_h
        delta_h = torch.atan2(torch.sin(delta_h), torch.cos(delta_h))
        out = torch.stack((local_x, local_y, torch.cos(delta_h), torch.sin(delta_h)), dim=-2)
        return out.movedim(-2, channel_dim)
    arr = np.asarray(traj)
    moved = np.moveaxis(arr, channel_dim, -2)
    cur = _current_state_numpy(current_state, channel_dim, moved)
    x = moved[..., 0, :]
    y = moved[..., 1, :]
    heading = moved[..., 2, :]
    cur_x = np.expand_dims(cur[..., 0], axis=-1)
    cur_y = np.expand_dims(cur[..., 1], axis=-1)
    cur_h = np.expand_dims(cur[..., 2], axis=-1)
    dx = x - cur_x
    dy = y - cur_y
    cos_h = np.cos(cur_h)
    sin_h = np.sin(cur_h)
    local_x = cos_h * dx + sin_h * dy
    local_y = -sin_h * dx + cos_h * dy
    delta_h = heading - cur_h
    delta_h = np.arctan2(np.sin(delta_h), np.cos(delta_h))
    out = np.stack((local_x, local_y, np.cos(delta_h), np.sin(delta_h)), axis=-2)
    return np.moveaxis(out, -2, channel_dim).astype(arr.dtype, copy=False)

def xy_heading_speed_to_agent_local_delta_xy_cos_sin(traj, channel_dim: int=-1, current_state: Optional[object]=None):
    local = xy_heading_speed_to_agent_local_xy_cos_sin(traj, channel_dim=channel_dim, current_state=current_state)
    channel_dim = _normalize_channel_dim(local.ndim, channel_dim)
    if torch.is_tensor(local):
        moved = local.movedim(channel_dim, -2)
        local_xy = moved[..., :2, :]
        zeros = torch.zeros_like(local_xy[..., :, :1])
        prev_xy = torch.cat((zeros, local_xy[..., :, :-1]), dim=-1)
        step_xy = local_xy - prev_xy
        out = torch.stack((step_xy[..., 0, :], step_xy[..., 1, :], moved[..., 2, :], moved[..., 3, :]), dim=-2)
        return out.movedim(-2, channel_dim)
    arr = np.asarray(local)
    moved = np.moveaxis(arr, channel_dim, -2)
    local_xy = moved[..., :2, :]
    zeros = np.zeros_like(local_xy[..., :, :1])
    prev_xy = np.concatenate((zeros, local_xy[..., :, :-1]), axis=-1)
    step_xy = local_xy - prev_xy
    out = np.stack((step_xy[..., 0, :], step_xy[..., 1, :], moved[..., 2, :], moved[..., 3, :]), axis=-2)
    return np.moveaxis(out, -2, channel_dim).astype(arr.dtype, copy=False)

def agent_local_xy_cos_sin_to_xy_heading_speed(traj, channel_dim: int=-1, current_state: Optional[object]=None, dt: float=0.1):
    if current_state is None:
        raise ValueError('current_state is required for agent-local representation')
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if dt <= 0:
        raise ValueError(f'dt must be positive, got {dt}')
    if torch.is_tensor(traj):
        moved = traj.movedim(channel_dim, -2)
        cur = _current_state_torch(current_state, channel_dim, moved)
        local_x = moved[..., 0, :]
        local_y = moved[..., 1, :]
        delta_h = torch.atan2(moved[..., 3, :], moved[..., 2, :])
        cur_x = cur[..., 0].unsqueeze(-1)
        cur_y = cur[..., 1].unsqueeze(-1)
        cur_h = cur[..., 2].unsqueeze(-1)
        cos_h = torch.cos(cur_h)
        sin_h = torch.sin(cur_h)
        x = cur_x + cos_h * local_x - sin_h * local_y
        y = cur_y + sin_h * local_x + cos_h * local_y
        heading = cur_h + delta_h
        heading = torch.atan2(torch.sin(heading), torch.cos(heading))
        xy = torch.stack((x, y), dim=-2)
        speed = _derive_speed_torch(xy, current_state, channel_dim, float(dt))
        out = torch.stack((x, y, heading, speed), dim=-2)
        return out.movedim(-2, channel_dim)
    arr = np.asarray(traj)
    moved = np.moveaxis(arr, channel_dim, -2)
    cur = _current_state_numpy(current_state, channel_dim, moved)
    local_x = moved[..., 0, :]
    local_y = moved[..., 1, :]
    delta_h = np.arctan2(moved[..., 3, :], moved[..., 2, :])
    cur_x = np.expand_dims(cur[..., 0], axis=-1)
    cur_y = np.expand_dims(cur[..., 1], axis=-1)
    cur_h = np.expand_dims(cur[..., 2], axis=-1)
    cos_h = np.cos(cur_h)
    sin_h = np.sin(cur_h)
    x = cur_x + cos_h * local_x - sin_h * local_y
    y = cur_y + sin_h * local_x + cos_h * local_y
    heading = cur_h + delta_h
    heading = np.arctan2(np.sin(heading), np.cos(heading))
    xy = np.stack((x, y), axis=-2)
    speed = _derive_speed_numpy(xy, current_state, channel_dim, float(dt))
    out = np.stack((x, y, heading, speed), axis=-2)
    return np.moveaxis(out, -2, channel_dim).astype(arr.dtype, copy=False)

def agent_local_delta_xy_cos_sin_to_xy_heading_speed(traj, channel_dim: int=-1, current_state: Optional[object]=None, dt: float=0.1):
    if current_state is None:
        raise ValueError('current_state is required for agent-local representation')
    channel_dim = _normalize_channel_dim(traj.ndim, channel_dim)
    if dt <= 0:
        raise ValueError(f'dt must be positive, got {dt}')
    if torch.is_tensor(traj):
        moved = traj.movedim(channel_dim, -2)
        cur = _current_state_torch(current_state, channel_dim, moved)
        step_x = moved[..., 0, :]
        step_y = moved[..., 1, :]
        local_x = torch.cumsum(step_x, dim=-1)
        local_y = torch.cumsum(step_y, dim=-1)
        delta_h = torch.atan2(moved[..., 3, :], moved[..., 2, :])
        cur_x = cur[..., 0].unsqueeze(-1)
        cur_y = cur[..., 1].unsqueeze(-1)
        cur_h = cur[..., 2].unsqueeze(-1)
        cos_h = torch.cos(cur_h)
        sin_h = torch.sin(cur_h)
        x = cur_x + cos_h * local_x - sin_h * local_y
        y = cur_y + sin_h * local_x + cos_h * local_y
        heading = cur_h + delta_h
        heading = torch.atan2(torch.sin(heading), torch.cos(heading))
        xy = torch.stack((x, y), dim=-2)
        speed = _derive_speed_torch(xy, current_state, channel_dim, float(dt))
        out = torch.stack((x, y, heading, speed), dim=-2)
        return out.movedim(-2, channel_dim)
    arr = np.asarray(traj)
    moved = np.moveaxis(arr, channel_dim, -2)
    cur = _current_state_numpy(current_state, channel_dim, moved)
    step_x = moved[..., 0, :]
    step_y = moved[..., 1, :]
    local_x = np.cumsum(step_x, axis=-1)
    local_y = np.cumsum(step_y, axis=-1)
    delta_h = np.arctan2(moved[..., 3, :], moved[..., 2, :])
    cur_x = np.expand_dims(cur[..., 0], axis=-1)
    cur_y = np.expand_dims(cur[..., 1], axis=-1)
    cur_h = np.expand_dims(cur[..., 2], axis=-1)
    cos_h = np.cos(cur_h)
    sin_h = np.sin(cur_h)
    x = cur_x + cos_h * local_x - sin_h * local_y
    y = cur_y + sin_h * local_x + cos_h * local_y
    heading = cur_h + delta_h
    heading = np.arctan2(np.sin(heading), np.cos(heading))
    xy = np.stack((x, y), axis=-2)
    speed = _derive_speed_numpy(xy, current_state, channel_dim, float(dt))
    out = np.stack((x, y, heading, speed), axis=-2)
    return np.moveaxis(out, -2, channel_dim).astype(arr.dtype, copy=False)

def _current_state_torch(current_state: object, channel_dim: int, moved_traj: torch.Tensor) -> torch.Tensor:
    cur = current_state
    if not torch.is_tensor(cur):
        cur = torch.as_tensor(cur, dtype=moved_traj.dtype, device=moved_traj.device)
    else:
        cur = cur.to(device=moved_traj.device, dtype=moved_traj.dtype)
    cur_channel_dim = _current_state_channel_dim(cur.ndim, channel_dim)
    cur = cur.movedim(cur_channel_dim, -1)
    return cur

def _current_state_numpy(current_state: object, channel_dim: int, moved_traj: np.ndarray) -> np.ndarray:
    cur = np.asarray(current_state, dtype=moved_traj.dtype)
    cur_channel_dim = _current_state_channel_dim(cur.ndim, channel_dim)
    return np.moveaxis(cur, cur_channel_dim, -1)

def _current_state_channel_dim(ndim: int, traj_channel_dim: int) -> int:
    if traj_channel_dim < 0:
        return _normalize_channel_dim(ndim, traj_channel_dim)
    return min(traj_channel_dim, ndim - 1)
