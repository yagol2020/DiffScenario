import math
import numpy as np

def validate_ego_route(route, sim_time, max_age=1.0):
    if route is None:
        return (None, 'missing')
    if not isinstance(route, dict) or route.get('coordinate_frame') != 'carla_world':
        return (None, 'invalid_coordinate_frame')
    try:
        points = np.asarray(route['points'], dtype=np.float64)
        timestamp = float(route['timestamp'])
    except (KeyError, TypeError, ValueError):
        return (None, 'invalid_route')
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or (not np.isfinite(points).all()) or (not math.isfinite(timestamp)):
        return (None, 'invalid_route')
    age = float(sim_time) - timestamp
    if age < -0.1:
        return (None, 'future_timestamp')
    if age > max_age:
        return (None, 'stale')
    return ({**route, 'points': points.copy(), 'timestamp': timestamp}, 'ok')

def remaining_route(points, position, start_index=0, max_distance=None):
    points = np.asarray(points, dtype=np.float64)
    start_index = min(max(int(start_index), 0), len(points) - 2)
    starts = points[start_index:-1]
    segments = points[start_index + 1:] - starts
    lengths_sq = np.sum(segments * segments, axis=1)
    fractions = np.divide(np.sum((np.asarray(position) - starts) * segments, axis=1), lengths_sq, out=np.zeros_like(lengths_sq), where=lengths_sq > 1e-12).clip(0.0, 1.0)
    projections = starts + fractions[:, None] * segments
    nearest = int(np.argmin(np.sum((projections - position) ** 2, axis=1)))
    index = start_index + nearest
    route = np.concatenate([projections[nearest:nearest + 1], points[index + 1:]])
    if max_distance is not None:
        distances = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))])
        end = int(np.searchsorted(distances, max_distance, side='right'))
        if end < len(route):
            fraction = (max_distance - distances[end - 1]) / (distances[end] - distances[end - 1])
            endpoint = route[end - 1] + fraction * (route[end] - route[end - 1])
            route = np.concatenate([route[:end], endpoint[None]])
    return (route, index)

def carla_route_to_ego_route(points, anchor, future_steps):
    (ego_x, ego_y, ego_heading) = anchor
    world = np.asarray(points, dtype=np.float64) * [1.0, -1.0]
    delta = world - [ego_x, ego_y]
    (cos_h, sin_h) = (math.cos(ego_heading), math.sin(ego_heading))
    local = delta @ np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    (local, _) = remaining_route(local, np.zeros(2))
    if np.linalg.norm(local[0]) < 0.001:
        local[0] = 0.0
    else:
        local = np.concatenate([np.zeros((1, 2)), local])
    targets = np.linspace(0.0, len(local) - 1, future_steps)
    source = np.arange(len(local))
    return np.stack([np.interp(targets, source, local[:, axis]) for axis in range(2)]).astype(np.float32)
