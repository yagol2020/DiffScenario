from __future__ import annotations
import numpy as np
import torch
ROUTE_FLAG_CHANNEL = 14
DEFAULT_MAX_ROUTE_LANES = 25
ROUTE_POINT_CHANNELS = 4
MIN_MAP_FEATURE_DIM = ROUTE_FLAG_CHANNEL + 1

def _validate_max_route_lanes(max_route_lanes: int) -> int:
    if int(max_route_lanes) <= 0:
        raise ValueError(f'max_route_lanes must be positive, got {max_route_lanes!r}')
    return int(max_route_lanes)

def extract_route_lanes_np(map_features: np.ndarray, map_mask: np.ndarray, max_route_lanes: int=DEFAULT_MAX_ROUTE_LANES) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(map_features)
    mask = np.asarray(map_mask).astype(bool, copy=False)
    if features.ndim != 3:
        raise ValueError(f'map_features must be [L, P, F], got {features.shape}')
    if mask.ndim != 2:
        raise ValueError(f'map_mask must be [L, P], got {mask.shape}')
    if features.shape[:2] != mask.shape:
        raise ValueError(f'map_features/map_mask lane/point axes mismatch: {features.shape[:2]} vs {mask.shape}')
    if features.shape[-1] < MIN_MAP_FEATURE_DIM:
        raise ValueError(f'route extraction requires map_features with at least {MIN_MAP_FEATURE_DIM} channels (on-route flag at {ROUTE_FLAG_CHANNEL}), got {features.shape[-1]}')
    num_route = _validate_max_route_lanes(max_route_lanes)
    on_route = (features[..., ROUTE_FLAG_CHANNEL] > 0.5) & mask
    lane_on_route = on_route.any(axis=-1)
    selected = np.flatnonzero(lane_on_route)[:num_route]
    num_points = features.shape[1]
    route_lanes = np.zeros((num_route, num_points, ROUTE_POINT_CHANNELS), dtype=features.dtype)
    route_mask = np.zeros((num_route, num_points), dtype=bool)
    count = selected.size
    if count > 0:
        route_lanes[:count] = features[selected][..., :ROUTE_POINT_CHANNELS]
        route_mask[:count] = mask[selected]
    return (route_lanes, route_mask)

def extract_route_lanes(map_features: torch.Tensor, map_mask: torch.Tensor, max_route_lanes: int=DEFAULT_MAX_ROUTE_LANES) -> tuple[torch.Tensor, torch.Tensor]:
    if map_features.dim() != 4:
        raise ValueError(f'map_features must be [B, L, P, F], got {tuple(map_features.shape)}')
    if map_mask.dim() != 3:
        raise ValueError(f'map_mask must be [B, L, P], got {tuple(map_mask.shape)}')
    if map_features.shape[:3] != map_mask.shape:
        raise ValueError(f'map_features/map_mask batch/lane/point axes mismatch: {tuple(map_features.shape[:3])} vs {tuple(map_mask.shape)}')
    if map_features.shape[-1] < MIN_MAP_FEATURE_DIM:
        raise ValueError(f'route extraction requires map_features with at least {MIN_MAP_FEATURE_DIM} channels (on-route flag at {ROUTE_FLAG_CHANNEL}), got {map_features.shape[-1]}')
    num_route = _validate_max_route_lanes(max_route_lanes)
    mask = map_mask.to(device=map_features.device, dtype=torch.bool)
    (B, L, P) = mask.shape
    dtype = map_features.dtype
    on_route = (map_features[..., ROUTE_FLAG_CHANNEL] > 0.5) & mask
    lane_on_route = on_route.any(dim=-1)
    ranks = lane_on_route.long().cumsum(dim=-1) - 1
    keep = lane_on_route & (ranks >= 0) & (ranks < num_route)
    assign = torch.zeros(B, L, num_route, dtype=dtype, device=map_features.device)
    if L > 0:
        assign.scatter_(2, ranks.clamp(min=0, max=num_route - 1).unsqueeze(-1), keep.to(dtype=dtype).unsqueeze(-1))
    route_flat = map_features[..., :ROUTE_POINT_CHANNELS].reshape(B, L, P * 4)
    route_lanes = torch.matmul(assign.permute(0, 2, 1), route_flat).reshape(B, num_route, P, ROUTE_POINT_CHANNELS)
    route_mask = torch.matmul(assign.permute(0, 2, 1), mask.reshape(B, L, P).to(dtype=dtype)) > 0.5
    return (route_lanes, route_mask)
