from __future__ import annotations
import numpy as np
_GEOMETRY_EPS = 1e-05

def _polyline_arc_lengths(points: np.ndarray) -> np.ndarray:
    if points.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    if points.shape[0] == 1:
        return np.zeros(1, dtype=np.float64)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    return np.concatenate(([0.0], np.cumsum(steps)))

def _project_arc_positions(points: np.ndarray, polyline: np.ndarray, polyline_s: np.ndarray) -> np.ndarray:
    if polyline.shape[0] < 2 or points.shape[0] == 0:
        return np.zeros(points.shape[0], dtype=np.float64)
    best_dist = np.full(points.shape[0], np.inf, dtype=np.float64)
    best_s = np.zeros(points.shape[0], dtype=np.float64)
    for index in range(polyline.shape[0] - 1):
        start = polyline[index]
        segment = polyline[index + 1] - start
        length_sq = float(segment @ segment)
        if length_sq <= _GEOMETRY_EPS ** 2:
            continue
        relative = points - start
        t = np.clip(relative @ segment / length_sq, 0.0, 1.0)
        projection = start + t[:, None] * segment
        dist_sq = np.sum((points - projection) ** 2, axis=-1)
        better = dist_sq < best_dist
        best_dist[better] = dist_sq[better]
        best_s[better] = polyline_s[index] + t[better] * np.sqrt(length_sq)
    return best_s

def _deduplicate_arc_points(arc_s: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(arc_s, kind='stable')
    sorted_s = arc_s[order]
    sorted_points = points[order]
    (unique_s, inverse) = np.unique(sorted_s, return_inverse=True)
    counts = np.bincount(inverse)
    averaged = np.stack([np.bincount(inverse, weights=sorted_points[:, dim]) / counts for dim in range(sorted_points.shape[1])], axis=-1)
    return (unique_s, averaged)

def align_boundary_offsets(center_local: np.ndarray, boundary_local: np.ndarray, valid_len: int) -> np.ndarray:
    center = np.asarray(center_local, dtype=np.float64)
    boundary = np.asarray(boundary_local, dtype=np.float64)
    if center.ndim != 2 or center.shape[-1] != 2:
        raise ValueError(f'center_local must be [P, 2], got {center.shape}')
    if boundary.ndim != 2 or boundary.shape[-1] != 2:
        raise ValueError(f'boundary_local must be [M, 2], got {boundary.shape}')
    valid_len = int(valid_len)
    if valid_len < 0 or valid_len > center.shape[0]:
        raise ValueError(f'valid_len must be in [0, {center.shape[0]}], got {valid_len}')
    offsets = np.zeros_like(center, dtype=np.float64)
    if valid_len < 2 or boundary.shape[0] < 2:
        return offsets.astype(center_local.dtype, copy=False)
    center_valid = center[:valid_len]
    boundary = boundary[np.isfinite(boundary).all(axis=-1)]
    if boundary.shape[0] < 2:
        return offsets.astype(center_local.dtype, copy=False)
    start_distance = np.linalg.norm(boundary[0] - center_valid[0])
    end_distance = np.linalg.norm(boundary[-1] - center_valid[0])
    if end_distance < start_distance:
        boundary = boundary[::-1]
    center_s = _polyline_arc_lengths(center_valid)
    boundary_s = _project_arc_positions(boundary, center_valid, center_s)
    (boundary_s, boundary) = _deduplicate_arc_points(boundary_s, boundary)
    if boundary_s.shape[0] < 2:
        return offsets.astype(center_local.dtype, copy=False)
    aligned = np.stack([np.interp(center_s, boundary_s, boundary[:, dim]) for dim in range(2)], axis=-1)
    tolerance = max(0.5, 0.02 * float(center_s[-1]))
    supported = (center_s >= boundary_s[0] - tolerance) & (center_s <= boundary_s[-1] + tolerance)
    offsets[:valid_len][supported] = (aligned - center_valid)[supported]
    return offsets.astype(center_local.dtype, copy=False)

def _leading_true_count(mask: np.ndarray) -> int:
    false_index = np.flatnonzero(~mask)
    return int(false_index[0]) if false_index.size else int(mask.size)

def _covers_centerline(center_valid: np.ndarray, boundary_points: np.ndarray) -> bool:
    if center_valid.shape[0] < 2 or boundary_points.shape[0] < 2:
        return False
    center_s = _polyline_arc_lengths(center_valid)
    total = float(center_s[-1])
    if total <= _GEOMETRY_EPS:
        return False
    boundary_s = _project_arc_positions(boundary_points, center_valid, center_s)
    tolerance = max(0.5, 0.02 * total)
    return bool(boundary_s[0] <= tolerance and boundary_s[-1] >= total - tolerance or (boundary_s[-1] <= tolerance and boundary_s[0] >= total - tolerance))

def _recoverable_prefix(offsets: np.ndarray, valid_len: int) -> int | None:
    nonzero = np.linalg.norm(offsets, axis=-1) > _GEOMETRY_EPS
    n = _leading_true_count(nonzero)
    if n < 2 or nonzero[n:].any():
        return None
    if n == valid_len and (not nonzero[valid_len:].any()):
        return None
    return n

def repair_legacy_boundary_offsets(features: np.ndarray, map_mask: np.ndarray | None=None) -> np.ndarray:
    source = np.asarray(features)
    if source.ndim != 3 or source.shape[-1] < 8:
        raise ValueError(f'rich map features must be [L, P, F>=8], got {source.shape}')
    result = np.array(source, copy=True)
    mask: np.ndarray | None = None
    if map_mask is not None:
        mask = np.asarray(map_mask, dtype=bool)
        if mask.shape != result.shape[:2]:
            raise ValueError(f'map_mask shape {mask.shape} does not match map_features lane/point axes {result.shape[:2]}')
    elif result.shape[1] > 0:
        mask = np.abs(result[..., :4]).sum(axis=-1) > _GEOMETRY_EPS
    for lane in range(result.shape[0]):
        if mask is not None:
            valid_len = _leading_true_count(mask[lane])
        else:
            valid_len = result.shape[1]
        if valid_len < 2:
            continue
        center = result[lane, :, :2].astype(np.float64)
        for channel in (4, 6):
            offsets = result[lane, :, channel:channel + 2]
            prefix_len = _recoverable_prefix(offsets, valid_len)
            if prefix_len is None:
                continue
            absolute = center[:prefix_len] + offsets[:prefix_len]
            if not _covers_centerline(center[:valid_len], absolute):
                continue
            repaired = align_boundary_offsets(result[lane, :, :2], absolute, valid_len)
            result[lane, :, channel:channel + 2] = repaired
    if mask is not None:
        result[~mask] = 0
    return result
