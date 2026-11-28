from __future__ import annotations
import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
import numpy as np
import numpy.typing as npt
from simulation.simulation_data_schema import ActorLike, ActorStateRecord, ControlLike, CsvRow, CsvScalar, GeneratedTrajectoryPoint, TrajectoryProvider, TrajectoryValue, VectorLike
DIFFUSION_CONTROL_SOURCE = 'diffusion'

def actor_acceleration(actor: ActorLike) -> VectorLike | None:
    try:
        return actor.get_acceleration()
    except RuntimeError:
        return None

def actor_control(actor: ActorLike) -> ControlLike | None:
    try:
        return actor.get_control()
    except RuntimeError:
        return None

def max_steer_angle_deg(actor: ActorLike) -> float | None:
    try:
        wheels = actor.get_physics_control().wheels
    except RuntimeError:
        return None
    angles = [abs(float(wheel.max_steer_angle)) for wheel in wheels]
    return max(angles) if angles else None

def controller_dt(controller: TrajectoryProvider) -> float:
    value = getattr(controller, 'dt', None)
    if isinstance(value, float | int) and math.isfinite(float(value)) and (float(value) > 0.0):
        return float(value)
    return 0.1

def numeric_metadata(trajectory: object, name: str) -> float | None:
    if not isinstance(trajectory, Mapping):
        return None
    value = trajectory.get(name)
    if isinstance(value, bool | np.bool_):
        return None
    if not isinstance(value, int | float | np.integer | np.floating):
        return None
    return finite(float(value))

def int_metadata(trajectory: object, name: str) -> int | None:
    value = numeric_metadata(trajectory, name)
    if value is None or not float(value).is_integer():
        return None
    return int(value)

def npc_control_source_metadata(sources: Mapping[int, Mapping[str, object] | None] | None, npc_idx: int) -> tuple[str | None, int | None]:
    if sources is None:
        return (None, None)
    entry = sources.get(npc_idx)
    if not isinstance(entry, Mapping):
        return (None, None)
    raw_source = entry.get('source')
    source = raw_source.strip().lower() if isinstance(raw_source, str) and raw_source.strip() else None
    return (source, int_metadata(entry, 'generation_idx'))

def actor_carla_snapshot(actor: ActorLike) -> tuple[int | None, float | None]:
    try:
        snapshot = actor.get_world().get_snapshot()
    except (AttributeError, RuntimeError):
        return (None, None)
    frame_value = _finite_attr(snapshot, 'frame')
    timestamp = _finite_attr(getattr(snapshot, 'timestamp', None), 'elapsed_seconds')
    return (None if frame_value is None else int(frame_value), timestamp)

def actor_bbox_fields(actor: ActorLike) -> dict[str, float | None]:
    bbox = getattr(actor, 'bounding_box', None)
    extent = getattr(bbox, 'extent', None)
    center = getattr(bbox, 'location', None)
    rotation = getattr(bbox, 'rotation', None)
    return {'bbox_extent_x_m': _finite_attr(extent, 'x'), 'bbox_extent_y_m': _finite_attr(extent, 'y'), 'bbox_extent_z_m': _finite_attr(extent, 'z'), 'bbox_center_x_m': _finite_attr(center, 'x'), 'bbox_center_y_m': _finite_attr(center, 'y'), 'bbox_center_z_m': _finite_attr(center, 'z'), 'bbox_rotation_roll_deg': _finite_attr(rotation, 'roll'), 'bbox_rotation_pitch_deg': _finite_attr(rotation, 'pitch'), 'bbox_rotation_yaw_deg': _finite_attr(rotation, 'yaw')}

def _finite_attr(value: object, name: str) -> float | None:
    attr = getattr(value, name, None)
    if isinstance(attr, bool | np.bool_):
        return None
    if not isinstance(attr, int | float | np.integer | np.floating):
        return None
    return finite(float(attr))

def xy_points(raw: TrajectoryValue) -> list[tuple[float, float]]:
    try:
        array: npt.NDArray[np.float64] = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return []
    if array.ndim != 2 or array.shape[1] < 2:
        return []
    return [(float(array[row_idx, 0]), float(array[row_idx, 1])) for row_idx in range(array.shape[0])]

def speeds(raw: TrajectoryValue, point_count: int) -> list[float | None]:
    try:
        array: npt.NDArray[np.float64] = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return [None] * point_count
    return [finite(float(array[idx])) for idx in range(min(point_count, array.shape[0]))]

def trajectory_heading(points: Sequence[tuple[float, float]], step_idx: int) -> float | None:
    if len(points) < 2:
        return None
    (start, end) = (points[step_idx], points[step_idx + 1]) if step_idx < len(points) - 1 else (points[step_idx - 1], points[step_idx])
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    return None if math.hypot(dx, dy) < 1e-06 else math.atan2(dy, dx)

def polyline_distance(point: tuple[float, float], polyline: Sequence[tuple[float, float]]) -> float | None:
    if not polyline:
        return None
    if len(polyline) == 1:
        return math.hypot(point[0] - polyline[0][0], point[1] - polyline[0][1])
    return min((_point_to_segment_distance(point, start, end) for (start, end) in zip(polyline, polyline[1:])))

def _point_to_segment_distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    (px, py) = point
    (ax, ay) = start
    (bx, by) = end
    (dx, dy) = (bx - ax, by - ay)
    denominator = dx * dx + dy * dy
    if denominator <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denominator))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

def error_row(scenario_idx: int, npc_controller_type: str, generated: GeneratedTrajectoryPoint, actual: ActorStateRecord | None, path_points: Sequence[tuple[float, float]]=()) -> CsvRow:
    controlled = None if actual is None else actual.controlled_by_diffusion
    tracking_valid = _tracking_valid(generated, actual)
    row = {'scenario_idx': scenario_idx, 'npc_controller': npc_controller_type, 'generation_idx': generated.generation_idx, 'source_generation_idx': generated.source_generation_idx, 'generation_sim_time_s': generated.generation_sim_time_s, 'target_sim_time_s': generated.target_sim_time_s, 'npc_idx': generated.npc_idx, 'actor_id': generated.actor_id, 'step_idx': generated.step_idx, 'matched': actual is not None, 'actual_sim_time_s': None if actual is None else actual.sim_time_s, 'actual_actor_id': None if actual is None else actual.actor_id, 'controlled_by_diffusion': controlled, 'tracking_valid': tracking_valid, 'generated_x_m': generated.generated_x_m, 'generated_y_m': generated.generated_y_m, 'actual_x_m': None if actual is None else actual.x_m, 'actual_y_m': None if actual is None else actual.y_m, 'actual_z_m': None if actual is None else actual.z_m, 'generated_speed_mps': generated.generated_speed_mps, 'actual_speed_mps': None if actual is None else actual.speed_mps, 'xy_error_m': None, 'path_error_m': None, 'speed_error_mps': None}
    if actual is not None:
        row['xy_error_m'] = math.hypot(actual.x_m - generated.generated_x_m, actual.y_m - generated.generated_y_m)
        row['path_error_m'] = polyline_distance((actual.x_m, actual.y_m), path_points)
        if generated.generated_speed_mps is not None:
            row['speed_error_mps'] = abs(actual.speed_mps - generated.generated_speed_mps)
    return row

def _tracking_valid(generated: GeneratedTrajectoryPoint, actual: ActorStateRecord | None) -> bool:
    if actual is None:
        return False
    source = actual.npc_control_source
    actual_generation_idx = actual.npc_control_source_generation_idx
    if source is not None and source != DIFFUSION_CONTROL_SOURCE:
        return False
    if actual.controlled_by_diffusion and source == DIFFUSION_CONTROL_SOURCE and (actual_generation_idx is not None) and (generated.source_generation_idx is not None):
        return actual_generation_idx == generated.source_generation_idx
    return actual.controlled_by_diffusion

def summary_row(scenario_idx: int, npc_controller_type: str, key: tuple[int, int, int | None], horizon_count: int, rows: Sequence[CsvRow]) -> CsvRow:
    (generation_idx, npc_idx, actor_id) = key
    time_matched = [row for row in rows if row.get('matched') is True]
    valid = [row for row in time_matched if row.get('tracking_valid') is True]
    xy_valid = _row_values(valid, 'xy_error_m')
    xy_all = _row_values(time_matched, 'xy_error_m')
    path_valid = _row_values(valid, 'path_error_m')
    speed_valid = _row_values(valid, 'speed_error_mps')
    speed_all = _row_values(time_matched, 'speed_error_mps')
    matched = len(time_matched)
    source_idx = rows[0].get('source_generation_idx') if rows else None
    return {'scenario_idx': scenario_idx, 'npc_controller': npc_controller_type, 'generation_idx': generation_idx, 'source_generation_idx': source_idx if isinstance(source_idx, int) and (not isinstance(source_idx, bool)) else None, 'npc_idx': npc_idx, 'actor_id': actor_id, 'horizon_step_count': horizon_count, 'time_matched_step_count': matched, 'matched_step_count': matched, 'matched_fraction': matched / horizon_count if horizon_count else 0.0, 'controlled_step_count': len(valid), 'controlled_coverage': len(valid) / matched if matched else 0.0, 'after_handoff_step_count': matched - len(valid), 'mean_xy_error_m': mean(xy_valid), 'rmse_xy_error_m': rmse(xy_valid), 'max_xy_error_m': max(xy_valid) if xy_valid else None, 'final_xy_error_m': xy_valid[-1] if xy_valid else None, 'mean_path_error_m': mean(path_valid), 'max_path_error_m': max(path_valid) if path_valid else None, 'mean_speed_error_mps': mean(speed_valid), 'all_time_mean_xy_error_m': mean(xy_all), 'all_time_max_xy_error_m': max(xy_all) if xy_all else None, 'all_time_mean_speed_error_mps': mean(speed_all)}

def _row_values(rows: Sequence[CsvRow], field: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = row.get(field)
        if isinstance(value, int | float) and (not isinstance(value, bool)):
            values.append(float(value))
    return values

def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[CsvRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field)) for field in fieldnames})

def csv_value(value: CsvScalar) -> CsvScalar:
    if isinstance(value, float) and (not math.isfinite(value)):
        return None
    return value

def finite(value: float | int | None) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None

def magnitude(vector: VectorLike) -> float:
    return math.sqrt(vector.x ** 2 + vector.y ** 2 + vector.z ** 2)

def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None

def rmse(values: Sequence[float]) -> float | None:
    return math.sqrt(sum((value * value for value in values)) / len(values)) if values else None

def int_or_none(value: CsvScalar) -> int | None:
    return int(value) if isinstance(value, int) else None
