from __future__ import annotations
import torch

def map_tensor_xy(map_tensor: torch.Tensor, *, map_feature_dim: int | None=None) -> torch.Tensor:
    if not torch.is_tensor(map_tensor):
        raise TypeError(f'map_tensor must be a torch.Tensor, got {type(map_tensor)!r}')
    if map_tensor.dim() == 4:
        return map_tensor[..., :2]
    if map_tensor.dim() != 3:
        raise ValueError(f'map_tensor must be [B, L, P, F] or [B, L, P*F], got {tuple(map_tensor.shape)}')
    if map_feature_dim is None:
        raise ValueError('flat map_tensor is ambiguous; pass map_feature_dim=2 or 16 explicitly instead of assuming 2-D xy')
    map_feature_dim = int(map_feature_dim)
    if map_feature_dim not in (2, 16):
        raise ValueError(f'map_feature_dim must be 2 or 16, got {map_feature_dim}')
    flat_dim = int(map_tensor.shape[-1])
    if flat_dim % map_feature_dim != 0:
        raise ValueError(f'flat map_tensor last dim {flat_dim} is not divisible by map_feature_dim={map_feature_dim}')
    points = flat_dim // map_feature_dim
    if points <= 0:
        raise ValueError('flat map_tensor has no lane points')
    return map_tensor.reshape(map_tensor.shape[0], map_tensor.shape[1], points, map_feature_dim)[..., :2]
