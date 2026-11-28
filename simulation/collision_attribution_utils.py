from __future__ import annotations
import csv
import math
from collections.abc import Iterable
from pathlib import Path
from statistics import median
from typing import TypeAlias
JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list['JsonValue'] | dict[str, 'JsonValue']
CsvRow: TypeAlias = dict[str, str]
Pair: TypeAlias = tuple[CsvRow, CsvRow]
PAIR_TIME_TOL_S = 1e-05
CONTINUITY_GAP_S = 0.5
RECENT_PAIR_COUNT = 4

def read_csv(path: Path) -> list[CsvRow]:
    if not path.exists():
        return []
    with path.open(newline='', encoding='utf-8') as csv_file:
        return list(csv.DictReader(csv_file))

def collision_time(collision_info: dict[str, JsonValue], ego_rows: list[CsvRow], npc_rows: list[CsvRow], *, scenario_start_time_s: float | None=None) -> tuple[float | None, str]:
    del ego_rows, npc_rows
    explicit_time = as_float(collision_info.get('simulation_time_s'))
    if explicit_time is not None:
        if explicit_time >= 0.0:
            return (explicit_time, 'collision_simulation_time')
        return (None, 'invalid_collision_simulation_time')
    timestamp = as_float(collision_info.get('timestamp'))
    start_time = as_float(scenario_start_time_s)
    if start_time is None:
        start_time = as_float(collision_info.get('scenario_start_time_s'))
    if timestamp is None:
        return (None, 'missing_collision_timestamp')
    if start_time is None:
        return (None, 'missing_scenario_start_time')
    event_time = timestamp - start_time
    if event_time < 0.0:
        return (None, 'collision_before_scenario_start')
    return (event_time, 'timestamp_minus_scenario_start')

def window_rows(rows: list[CsvRow], start_s: float, end_s: float, *, inclusive_end: bool=True) -> list[CsvRow]:
    result: list[CsvRow] = []
    for row in rows:
        time_s = as_float(row.get('sim_time_s'))
        if time_s is None or time_s < start_s:
            continue
        if time_s > end_s or (not inclusive_end and time_s >= end_s - 1e-07):
            continue
        result.append(row)
    return result

def relative_pose(ego_row: CsvRow, npc_row: CsvRow) -> dict[str, float]:
    dx = (as_float(npc_row.get('x_m')) or 0.0) - (as_float(ego_row.get('x_m')) or 0.0)
    dy = (as_float(npc_row.get('y_m')) or 0.0) - (as_float(ego_row.get('y_m')) or 0.0)
    yaw = as_float(ego_row.get('heading_rad')) or 0.0
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    forward = dx * cos_yaw + dy * sin_yaw
    right = -dx * sin_yaw + dy * cos_yaw
    return {'forward_m': forward, 'right_m': right, 'distance_m': math.hypot(dx, dy)}

def closing_speed(ego_rows: list[CsvRow], npc_rows: list[CsvRow]) -> float | None:
    return closing_speed_from_pairs(aligned_pairs(ego_rows, npc_rows))

def closing_speed_from_pairs(pairs: list[Pair]) -> float | None:
    recent = _continuous_tail(pairs)
    if len(pairs) < 2:
        return None
    rates: list[float] = []
    for ((prev_ego, prev_npc), (last_ego, last_npc)) in zip(recent, recent[1:]):
        prev_time = _pair_time(prev_ego, prev_npc)
        last_time = _pair_time(last_ego, last_npc)
        if prev_time is None or last_time is None or last_time <= prev_time + PAIR_TIME_TOL_S:
            continue
        prev_dist = relative_pose(prev_ego, prev_npc)['distance_m']
        last_dist = relative_pose(last_ego, last_npc)['distance_m']
        rate = (prev_dist - last_dist) / (last_time - prev_time)
        if math.isfinite(rate):
            rates.append(rate)
    return median(rates) if rates else None

def lateral_shift(ego_rows: list[CsvRow], npc_rows: list[CsvRow]) -> float:
    return lateral_shift_from_pairs(aligned_pairs(ego_rows, npc_rows))

def lateral_shift_from_pairs(pairs: list[Pair]) -> float:
    if len(pairs) < 2:
        return 0.0
    first = relative_pose(*pairs[0])['right_m']
    last = relative_pose(*pairs[-1])['right_m']
    return last - first

def actor_world_motion(rows: list[CsvRow]) -> dict[str, float]:
    ordered = sorted(rows, key=_row_sort_key)
    peak_speed = max((as_float(r.get('speed_mps')) or 0.0 for r in ordered), default=0.0)
    if len(ordered) < 2:
        return {'forward_m': 0.0, 'lateral_m': 0.0, 'total_m': 0.0, 'heading_change_deg': 0.0, 'peak_speed_mps': peak_speed, 'decel_mps2': 0.0}
    (first, last) = (ordered[0], ordered[-1])
    x0 = as_float(first.get('x_m')) or 0.0
    y0 = as_float(first.get('y_m')) or 0.0
    x1 = as_float(last.get('x_m')) or 0.0
    y1 = as_float(last.get('y_m')) or 0.0
    h0 = as_float(first.get('heading_rad')) or 0.0
    h1 = as_float(last.get('heading_rad')) or 0.0
    dx = x1 - x0
    dy = y1 - y0
    forward_m = dx * math.cos(h0) + dy * math.sin(h0)
    lateral_m = -dx * math.sin(h0) + dy * math.cos(h0)
    dh = math.degrees(math.atan2(math.sin(h1 - h0), math.cos(h1 - h0)))
    t0 = as_float(first.get('sim_time_s')) or 0.0
    t1 = as_float(last.get('sim_time_s')) or 0.0
    v0 = as_float(first.get('speed_mps')) or 0.0
    v1 = as_float(last.get('speed_mps')) or 0.0
    decel = (v0 - v1) / (t1 - t0) if t1 - t0 > 0.05 else 0.0
    return {'forward_m': forward_m, 'lateral_m': lateral_m, 'total_m': math.hypot(dx, dy), 'heading_change_deg': dh, 'peak_speed_mps': peak_speed, 'decel_mps2': decel}

def aligned_pairs(ego_rows: list[CsvRow], npc_rows: list[CsvRow]) -> list[Pair]:
    fields = [field for field in ('carla_frame', 'sample_idx') if _has_field(ego_rows, field) or _has_field(npc_rows, field)]
    ordered_npcs = sorted(npc_rows, key=_row_sort_key)
    pairs: list[Pair] = []
    if fields:
        ego_by_key = {}
        for row in sorted(ego_rows, key=_row_sort_key):
            key = tuple((as_int(row.get(field)) for field in fields))
            if None not in key:
                ego_by_key.setdefault(key, row)
        for row in ordered_npcs:
            key = tuple((as_int(row.get(field)) for field in fields))
            if key in ego_by_key:
                pairs.append((ego_by_key[key], row))
        return pairs
    ego_times = [(stamp, row) for row in ego_rows if (stamp := as_float(row.get('sim_time_s'))) is not None]
    for row in ordered_npcs:
        stamp = as_float(row.get('sim_time_s'))
        if stamp is None or not ego_times:
            continue
        (time_s, match) = min(ego_times, key=lambda item: abs(item[0] - stamp))
        if abs(time_s - stamp) <= PAIR_TIME_TOL_S:
            pairs.append((match, row))
    return pairs

def _has_field(rows: list[CsvRow], field: str) -> bool:
    return any((field in row for row in rows))

def _row_sort_key(row: CsvRow) -> tuple[float, int, int]:
    time_s = as_float(row.get('sim_time_s'))
    frame = as_int(row.get('carla_frame'))
    sample = as_int(row.get('sample_idx'))
    return (time_s if time_s is not None else float('inf'), frame if frame is not None else -1, sample if sample is not None else -1)

def _pair_time(ego_row: CsvRow, npc_row: CsvRow) -> float | None:
    ego_time = as_float(ego_row.get('sim_time_s'))
    npc_time = as_float(npc_row.get('sim_time_s'))
    if ego_time is None:
        return npc_time
    if npc_time is None:
        return ego_time
    return (ego_time + npc_time) / 2.0

def _continuous_tail(pairs: list[Pair]) -> list[Pair]:
    if not pairs:
        return []
    tail = [pairs[-1]]
    for pair in reversed(pairs[:-1]):
        if not _adjacent_pair(pair, tail[-1]):
            break
        tail.append(pair)
        if len(tail) >= RECENT_PAIR_COUNT:
            break
    tail.reverse()
    return tail

def _adjacent_pair(first: Pair, second: Pair) -> bool:
    first_time = _pair_time(*first)
    second_time = _pair_time(*second)
    if first_time is None or second_time is None or second_time <= first_time + PAIR_TIME_TOL_S:
        return False
    rows = [*first, *second]
    has_frame = _has_field(rows, 'carla_frame')
    has_sample = _has_field(rows, 'sample_idx')
    if has_frame:
        first_frames = [as_int(row.get('carla_frame')) for row in first]
        second_frames = [as_int(row.get('carla_frame')) for row in second]
        if None in (*first_frames, *second_frames):
            return False
        if first_frames[0] != first_frames[1]:
            return False
        if second_frames[0] != second_frames[1]:
            return False
        if second_frames[0] != first_frames[0] + 1:
            return False
    if has_sample:
        first_samples = [as_int(row.get('sample_idx')) for row in first]
        second_samples = [as_int(row.get('sample_idx')) for row in second]
        if None in (*first_samples, *second_samples):
            return False
        if first_samples[0] != first_samples[1]:
            return False
        if second_samples[0] != second_samples[1]:
            return False
        if second_samples[0] != first_samples[0] + 1:
            return False
    return has_frame or has_sample or second_time - first_time <= CONTINUITY_GAP_S

def generated_route_pressure(generated_file: Path, ego_rows: list[CsvRow], actor_id: int, start_s: float, end_s: float, generation_idx: int | None=None) -> float | None:
    generated_rows = [row for row in read_csv(generated_file) if as_int(row.get('actor_id')) == actor_id and (time_s := as_float(row.get('target_sim_time_s'))) is not None and (start_s <= time_s <= end_s)]
    if generation_idx is None:
        generated_rows = [row for row in generated_rows if as_int(row.get('source_generation_idx')) is None]
    else:
        generated_rows = [row for row in generated_rows if as_int(row.get('source_generation_idx')) == generation_idx]
    distances: list[float] = []
    for row in generated_rows:
        target_time = as_float(row.get('target_sim_time_s'))
        gx = as_float(row.get('generated_x_m'))
        gy = as_float(row.get('generated_y_m'))
        if target_time is None or gx is None or gy is None:
            continue
        target_time_value = float(target_time)
        ego_row = min(ego_rows, key=lambda candidate: time_delta(candidate, target_time_value))
        ex = as_float(ego_row.get('x_m'))
        ey = as_float(ego_row.get('y_m'))
        if ex is not None and ey is not None:
            distances.append(math.hypot(gx - ex, gy - ey))
    return min(distances) if distances else None

def generated_has_generation_idx(generated_file: Path, actor_id: int, start_s: float, end_s: float) -> bool:
    return any((as_int(row.get('actor_id')) == actor_id and as_int(row.get('source_generation_idx')) is not None and ((time_s := as_float(row.get('target_sim_time_s'))) is not None) and (start_s <= time_s <= end_s) for row in read_csv(generated_file)))

def tracking_error_evidence(tracking_file: Path | None, ego_rows: list[CsvRow], actor_id: int, start_s: float, end_s: float, generation_idx: int | None=None) -> dict[str, JsonValue]:
    if tracking_file is None:
        return {'matched_count': 0, 'near_contact_generation_idx': None, 'generation_idx_basis': 'missing_tracking_file', 'generation_idx_verified': False}
    candidate_rows = [row for row in read_csv(tracking_file) if as_int(row.get('actor_id')) == actor_id and str(row.get('matched')).strip().lower() in {'1', 'true', 'yes', 'y'} and ('tracking_valid' not in row or csv_bool(row.get('tracking_valid')) is True) and ((time_s := as_float(row.get('target_sim_time_s'))) is not None) and (start_s <= time_s <= end_s)]
    recent_candidates = [row for row in candidate_rows if csv_bool(row.get('controlled_by_diffusion')) and csv_bool(row.get('tracking_valid')) and ((stamp := as_float(row.get('actual_sim_time_s'))) is not None) and (0 < end_s - stamp < 0.16)]
    candidate_latest = max(recent_candidates, key=lambda row: float(row['actual_sim_time_s']), default={})
    inferred_generation_idx = as_int(candidate_latest.get('source_generation_idx'))
    active_generation_idx = generation_idx if generation_idx is not None else inferred_generation_idx
    if active_generation_idx is not None:
        rows = [row for row in candidate_rows if as_int(row.get('source_generation_idx')) == active_generation_idx]
        generation_basis = 'actor_control_source' if generation_idx is not None else 'tracking_near_contact'
    elif candidate_rows and all((as_int(row.get('source_generation_idx')) is None for row in candidate_rows)):
        rows = candidate_rows
        generation_basis = 'legacy_no_generation_idx'
    else:
        rows = []
        generation_basis = 'unverified'
    xy_errors: list[float] = []
    generated_distances: list[float] = []
    actual_distances: list[float] = []
    recent = [row for row in rows if csv_bool(row.get('controlled_by_diffusion')) and csv_bool(row.get('tracking_valid')) and ((stamp := as_float(row.get('actual_sim_time_s'))) is not None) and (0 < end_s - stamp < 0.16)]
    latest = max(recent, key=lambda row: float(row['actual_sim_time_s']), default={})
    for row in rows:
        target_time = as_float(row.get('target_sim_time_s'))
        gx = as_float(row.get('generated_x_m'))
        gy = as_float(row.get('generated_y_m'))
        ax = as_float(row.get('actual_x_m'))
        ay = as_float(row.get('actual_y_m'))
        if target_time is None or gx is None or gy is None or (ax is None) or (ay is None):
            continue
        target_time_value = float(target_time)
        xy_errors.append(math.hypot(gx - ax, gy - ay))
        ego_row = min(ego_rows, key=lambda candidate: time_delta(candidate, target_time_value))
        ex = as_float(ego_row.get('x_m'))
        ey = as_float(ego_row.get('y_m'))
        if ex is not None and ey is not None:
            generated_distances.append(math.hypot(gx - ex, gy - ey))
            actual_distances.append(math.hypot(ax - ex, ay - ey))
    generated_min = min(generated_distances) if generated_distances else None
    actual_min = min(actual_distances) if actual_distances else None
    closer_by = generated_min - actual_min if generated_min is not None and actual_min is not None else None
    return {'matched_count': len(xy_errors), 'near_contact_generation_idx': active_generation_idx, 'generation_idx_basis': generation_basis, 'generation_idx_verified': active_generation_idx is not None and bool(rows), 'candidate_matched_count': len(candidate_rows), 'near_contact_xy_error_m': finite(as_float(latest.get('xy_error_m'))), 'mean_xy_error_m': mean(xy_errors), 'max_xy_error_m': max(xy_errors) if xy_errors else None, 'generated_min_ego_distance_m': finite(generated_min), 'actual_min_ego_distance_m': finite(actual_min), 'actual_closer_than_generated_m': finite(closer_by)}

def audit_evidence(records: list[dict[str, JsonValue]], *, actor_id: int | None=None) -> dict[str, JsonValue]:
    labels: set[str] = set()
    min_route_distance: float | None = None
    min_ttc: float | None = None
    matched_trajectory_count = 0
    for record in records:
        if actor_id is None:
            min_route_distance = min_optional(min_route_distance, as_float(record.get('min_route_distance_m')))
            min_ttc = min_optional(min_ttc, as_float(record.get('min_route_ttc_s')))
        trajectories = record.get('trajectories', [])
        if not isinstance(trajectories, list):
            continue
        for trajectory in trajectories:
            if not isinstance(trajectory, dict):
                continue
            if actor_id is not None and as_int(trajectory.get('actor_id')) != actor_id:
                continue
            matched_trajectory_count += 1
            min_route_distance = min_optional(min_route_distance, as_float(trajectory.get('min_route_distance_m')))
            min_ttc = min_optional(min_ttc, as_float(trajectory.get('min_route_ttc_s')))
            trajectory_labels = trajectory.get('labels', [])
            if not isinstance(trajectory_labels, list):
                continue
            labels.update((str(label) for label in trajectory_labels))
    sorted_labels: list[JsonValue] = []
    for label in sorted(labels):
        sorted_labels.append(label)
    return {'labels': sorted_labels, 'min_route_distance_m': finite(min_route_distance), 'min_route_ttc_s': finite(min_ttc), 'has_route_pressure': bool(labels) and labels != {'non_interacting'}, 'matched_trajectory_count': matched_trajectory_count}

def min_optional(current: float | None, candidate: float | None) -> float | None:
    if candidate is None:
        return current
    if current is None:
        return candidate
    return min(current, candidate)

def true_rate(values: Iterable[JsonValue]) -> float:
    total = 0
    truthy = 0
    for value in values:
        total += 1
        truthy += str(value).strip().lower() in {'1', 'true', 'yes', 'y'}
    return truthy / total if total else 0.0

def csv_bool(value: JsonValue) -> bool | None:
    if value is None or value == '':
        return None
    return str(value).strip().lower() in {'1', 'true', 'yes', 'y'}

def control_relation_evidence(npc_rows: list[CsvRow], event_time: float, window_start_s: float, collision_frame: int | None=None) -> dict[str, JsonValue]:
    timed: list[tuple[float, CsvRow, bool | None, str, str | None, int | None]] = []
    for row in npc_rows:
        time_s = as_float(row.get('sim_time_s'))
        if time_s is None:
            continue
        (controlled, state, source, generation_idx) = _row_control_relation(row)
        timed.append((time_s, row, controlled, state, source, generation_idx))
    timed.sort(key=lambda item: item[0])
    frame_matched: bool | None = None
    time_matched: bool | None = None
    match_basis = 'missing_data'
    at_row: CsvRow | None = None
    has_frame_column = _has_field(npc_rows, 'carla_frame')
    if collision_frame is not None and has_frame_column:
        match_basis = 'carla_frame'
        exact_rows = [item for item in timed if as_int(item[1].get('carla_frame')) == collision_frame]
        frame_matched = bool(exact_rows)
        if exact_rows:
            at_row = exact_rows[-1][1]
    else:
        exact_time_rows = [item for item in timed if abs(item[0] - event_time) <= PAIR_TIME_TOL_S]
        match_basis = 'sim_time' if has_frame_column else 'legacy_sim_time'
        time_matched = bool(exact_time_rows)
        if exact_time_rows:
            at_row = exact_time_rows[-1][1]
    if at_row is None:
        (at_collision, control_state, at_source, at_generation_idx) = (None, 'unknown', None, None)
    else:
        (at_collision, control_state, at_source, at_generation_idx) = _row_control_relation(at_row)
    last_controlled_time = max((item[0] for item in timed if item[2] is True and item[0] <= event_time), default=None)
    window_flags = [item[2] for item in timed if window_start_s <= item[0] <= event_time and item[2] is not None]
    return {'at_collision_controlled_by_diffusion': at_collision, 'control_state_at_collision': control_state, 'control_source_at_collision': at_source, 'control_generation_idx_at_collision': at_generation_idx, 'collision_frame': collision_frame, 'control_frame_matched': frame_matched, 'control_time_matched': time_matched, 'control_match_basis': match_basis, 'last_controlled_time_s': finite(last_controlled_time), 'time_since_diffusion_control_s': finite(event_time - last_controlled_time if last_controlled_time is not None else None), 'ever_controlled_by_diffusion': last_controlled_time is not None, 'controlled_sample_rate_in_window': true_rate(window_flags)}

def source_aware_controlled_rate(rows: list[CsvRow]) -> float:
    return true_rate((_row_control_relation(row)[0] for row in rows))

def _row_control_relation(row: CsvRow) -> tuple[bool | None, str, str | None, int | None]:
    source_value = row.get('npc_control_source')
    source = source_value.strip().lower() if isinstance(source_value, str) and source_value.strip() else None
    controlled = csv_bool(row.get('controlled_by_diffusion'))
    generation_idx = as_int(row.get('npc_control_source_generation_idx'))
    if source is not None:
        if source == 'unknown':
            return (None, 'unknown', source, generation_idx)
        if source == 'diffusion':
            if controlled is False:
                return (None, 'unknown', source, generation_idx)
            return (True, 'diffusion', source, generation_idx)
        return (False, source, source, generation_idx)
    if controlled is True:
        return (True, 'diffusion', None, None)
    if controlled is False:
        return (False, 'behavior_agent', None, None)
    return (None, 'unknown', None, None)

def row_time(row: CsvRow) -> float:
    return as_float(row.get('sim_time_s')) or 0.0

def time_delta(row: CsvRow, target_time: float) -> float:
    return abs(row_time(row) - target_time)

def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None

def as_float(value: JsonValue) -> float | None:
    if value in (None, ''):
        return None
    if not isinstance(value, str | int | float | bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None

def as_int(value: JsonValue) -> int | None:
    if value in (None, ''):
        return None
    if not isinstance(value, str | int | float | bool):
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None

def finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None
