from __future__ import annotations
import csv
import math
from pathlib import Path
from typing import Any
import numpy as np
from simulation.scenario_geometry import footprint_distance
NEAR_M = 2.0
MOVING_MPS = 0.5
APPROACH_DROP_M = 0.05
BRAKING_CLEARANCE_M = 5.0
HARD_BRAKE = 0.5
DIFFUSION_SOURCE = 'diffusion'

def compute_takeover_metrics(actor_states_file: str | Path, *, near_clearance_m: float=NEAR_M, moving_speed_mps: float=MOVING_MPS, approach_clearance_drop_m: float=APPROACH_DROP_M, use_control_source: bool=True) -> dict[str, Any]:
    if not all((math.isfinite(v) and v >= 0.0 for v in (near_clearance_m, moving_speed_mps, approach_clearance_drop_m))):
        raise ValueError('thresholds must be non-negative')
    initial = first_control = min_clearance = None
    duration = near_duration = 0.0
    moving_approach = False
    first_braking_approach_s = None
    brake_recorded = False
    missing_approach_brake = False
    sampled_frames = continuous_intervals = 0
    basis = None
    prev_sample = prev_ego = None
    prev_npcs: dict[tuple[int | None, int | None], dict[str, Any]] = {}
    for (sample_idx, ego, npcs, has_source) in _read_frames(Path(actor_states_file), use_control_source):
        sampled_frames += 1
        basis = 'npc_control_source==diffusion' if has_source else 'controlled_by_diffusion'
        brake = ego['brake']
        brake_recorded = brake_recorded or brake is not None
        if initial is None and npcs:
            initial = min((_center_distance(ego, npc) for npc in npcs))
        current = {(npc['npc_idx'], npc['actor_id']): npc for npc in npcs}
        controlled = [npc for npc in npcs if npc['normal']]
        if first_control is None and controlled:
            first_control = min((_center_distance(ego, npc) for npc in controlled))
        for npc in controlled:
            npc['clearance'] = _body_clearance(ego, npc)
            clearance = npc['clearance']
            if clearance is not None:
                min_clearance = clearance if min_clearance is None else min(min_clearance, clearance)
        adjacent = _adjacent(prev_sample, sample_idx, prev_ego, ego)
        dt_s = ego['time'] - prev_ego['time'] if adjacent else 0.0
        if dt_s > 0.0:
            continuous_intervals += 1
            if controlled:
                duration += dt_s
                if any((npc['clearance'] is not None and npc['clearance'] <= near_clearance_m for npc in controlled)):
                    near_duration += dt_s
            if not moving_approach or first_braking_approach_s is None:
                for npc in controlled:
                    old = prev_npcs.get((npc['npc_idx'], npc['actor_id']))
                    if old is None or not old['normal']:
                        continue
                    (old_clearance, clearance) = (old['clearance'], npc['clearance'])
                    if old_clearance is None or clearance is None:
                        continue
                    if clearance > max(near_clearance_m, BRAKING_CLEARANCE_M) or old_clearance - clearance < approach_clearance_drop_m:
                        continue
                    if min(_motion_speed(prev_ego, ego, dt_s), _motion_speed(old, npc, dt_s)) <= moving_speed_mps:
                        continue
                    moving_approach = moving_approach or clearance <= near_clearance_m
                    if clearance <= BRAKING_CLEARANCE_M and first_braking_approach_s is None:
                        if brake is None:
                            missing_approach_brake = True
                        elif brake >= HARD_BRAKE:
                            first_braking_approach_s = ego['time']
        (prev_sample, prev_ego, prev_npcs) = (sample_idx, ego, current)
    braking_approach = first_braking_approach_s is not None
    if not braking_approach and (not brake_recorded or missing_approach_brake):
        braking_approach = None
    return {'sampled_ego_frames': sampled_frames, 'continuous_intervals': continuous_intervals, 'initial_nearest_center_m': initial, 'first_control_nearest_center_m': first_control, 'controlled_min_clearance_m': min_clearance, 'controlled_duration_s': duration, 'controlled_near_duration_s': near_duration, 'controlled_moving_approach': moving_approach, 'controlled_braking_approach_5m': braking_approach, 'first_braking_approach_s': first_braking_approach_s, 'control_basis': basis, 'thresholds': {'near_clearance_m': near_clearance_m, 'moving_speed_mps': moving_speed_mps, 'approach_clearance_drop_m': approach_clearance_drop_m, 'braking_clearance_m': BRAKING_CLEARANCE_M, 'ego_brake_min': HARD_BRAKE}}

def _read_frames(path: Path, use_control_source: bool):
    with path.open(newline='', encoding='utf-8-sig') as csv_file:
        reader = csv.DictReader(csv_file)
        has_source = use_control_source and 'npc_control_source' in (reader.fieldnames or [])
        sample_idx = ego = None
        npcs = []
        for row in reader:
            (role, index) = (str(row.get('role', '')).strip().lower(), _as_int(row.get('sample_idx')))
            if role not in {'ego', 'npc'} or index is None:
                continue
            if sample_idx is not None and index != sample_idx:
                if ego is not None:
                    yield (sample_idx, ego, _matching_npcs(ego, npcs), has_source)
                (ego, npcs) = (None, [])
            sample_idx = index
            state = _state(row)
            if state is None:
                continue
            if role == 'ego':
                ego = ego or state
            else:
                state['normal'] = state['raw'] and (not has_source or state['source'] == DIFFUSION_SOURCE)
                npcs.append(state)
        if sample_idx is not None and ego is not None:
            yield (sample_idx, ego, _matching_npcs(ego, npcs), has_source)

def _matching_npcs(ego: dict[str, Any], npcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [npc for npc in npcs if ego['carla_frame'] == npc['carla_frame'] and math.isclose(ego['time'], npc['time'], abs_tol=1e-06, rel_tol=0.0)]

def _adjacent(previous_sample: int | None, sample_idx: int, previous_ego: dict[str, Any] | None, ego: dict[str, Any]) -> bool:
    if previous_sample is None or previous_ego is None or sample_idx != previous_sample + 1:
        return False
    (old_frame, frame) = (previous_ego['carla_frame'], ego['carla_frame'])
    return old_frame is None or frame is None or frame == old_frame + 1

def _state(row: dict[str, str]) -> dict[str, Any] | None:
    (time_s, x_m, y_m) = (_as_float(row.get(k)) for k in ('sim_time_s', 'x_m', 'y_m'))
    frame = _as_int(row.get('carla_frame'))
    if None in (time_s, x_m, y_m) or ('carla_frame' in row and frame is None):
        return None
    heading = _as_float(row.get('heading_rad'))
    heading = math.radians(_as_float(row.get('heading_yaw_deg')) or 0.0) if heading is None else heading
    (vx, vy) = (_as_float(row.get('velocity_x_mps')), _as_float(row.get('velocity_y_mps')))
    speed = _as_float(row.get('speed_mps'))
    speed = math.hypot(vx, vy) if speed is None and None not in (vx, vy) else speed
    return {'time': time_s, 'x': x_m, 'y': y_m, 'z': _as_float(row.get('z_m')), 'carla_frame': frame, 'speed': speed, 'brake': _as_float(row.get('brake')), 'heading': heading, 'npc_idx': _as_int(row.get('npc_idx')), 'actor_id': _as_int(row.get('actor_id')), 'ex': _as_positive(row.get('bbox_extent_x_m')), 'ey': _as_positive(row.get('bbox_extent_y_m')), 'ez': _as_positive(row.get('bbox_extent_z_m')), 'cx': _as_float(row.get('bbox_center_x_m')) or 0.0, 'cy': _as_float(row.get('bbox_center_y_m')) or 0.0, 'cz': _as_float(row.get('bbox_center_z_m')) or 0.0, 'bbox_yaw': math.radians(_as_float(row.get('bbox_rotation_yaw_deg')) or 0.0), 'raw': str(row.get('controlled_by_diffusion', '')).strip().lower() in {'1', 'true', 'yes', 'y'}, 'source': str(row.get('npc_control_source', '')).strip().lower() or None}

def _center_distance(first: dict[str, Any], second: dict[str, Any]) -> float:
    xy = math.hypot(second['x'] - first['x'], second['y'] - first['y'])
    return xy if first['z'] is None or second['z'] is None else math.hypot(xy, second['z'] - first['z'])

def _body_clearance(first: dict[str, Any], second: dict[str, Any]) -> float | None:
    (a, b) = (_footprint(first), _footprint(second))
    if a is None or b is None:
        return None
    if None in (first['z'], second['z'], first['ez'], second['ez']):
        return None
    planar = footprint_distance(a, b)
    vertical = max(0.0, abs(first['z'] + first['cz'] - (second['z'] + second['cz'])) - first['ez'] - second['ez'])
    return math.hypot(planar, vertical)

def _footprint(state: dict[str, Any]) -> np.ndarray | None:
    if state['ex'] is None or state['ey'] is None:
        return None
    (c, s) = (math.cos(state['heading']), math.sin(state['heading']))
    center = np.array([state['x'] + c * state['cx'] - s * state['cy'], state['y'] + s * state['cx'] + c * state['cy']])
    yaw = state['heading'] + state['bbox_yaw']
    (c, s) = (math.cos(yaw), math.sin(yaw))
    corners = np.array([[state['ex'], state['ey']], [-state['ex'], state['ey']], [-state['ex'], -state['ey']], [state['ex'], -state['ey']]])
    return corners @ np.array([[c, s], [-s, c]]) + center

def _motion_speed(first: dict[str, Any], second: dict[str, Any], dt_s: float) -> float:
    values = [value for value in (first['speed'], second['speed']) if value is not None]
    values.append(math.hypot(second['x'] - first['x'], second['y'] - first['y']) / dt_s)
    return max(values)

def _as_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def _as_int(value: object) -> int | None:
    number = _as_float(value)
    return int(number) if number is not None and number.is_integer() else None

def _as_positive(value: object) -> float | None:
    number = _as_float(value)
    return number if number is not None and number > 0.0 else None
