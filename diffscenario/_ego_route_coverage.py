import math
import numpy as np
from diffscenario._ego_route import remaining_route
TIME_SEMANTICS = 'spatial_polyline_no_future_timestamps'

def route_coverage_m(points) -> float:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        return 0.0
    if not np.isfinite(points).all():
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))

def _parse_route(route):
    if route is None:
        return (None, {})
    if isinstance(route, dict):
        meta = dict(route)
        points = route.get('points')
    else:
        meta = {}
        points = route
    try:
        points = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError):
        return (None, meta)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or (not np.isfinite(points).all()):
        return (None, meta)
    return (points, meta)

def _forward_route(points, position):
    (route, _) = remaining_route(points, position, start_index=0)
    return route

def _select_fallback(points, position, target_distance, max_start_gap_m, max_segment_gap_m):
    (full, _) = remaining_route(points, position, start_index=0)
    if len(full) < 2:
        return (None, 'discontinuous_fallback')
    start_gap = float(np.linalg.norm(full[0] - position))
    if start_gap > max_start_gap_m:
        return (None, 'far_fallback')
    gaps = np.linalg.norm(np.diff(full, axis=0), axis=1)
    if gaps.size:
        starts = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
        considered = gaps[starts < max(target_distance, 0.0)]
        if considered.size and float(np.max(considered)) > max_segment_gap_m:
            return (None, 'discontinuous_fallback')
    (suffix, _) = remaining_route(points, position, start_index=0, max_distance=max(target_distance, 0.0))
    if len(suffix) < 2:
        return (None, 'discontinuous_fallback')
    return (suffix, None)

def _build_route(*, points, meta, source, status, reason, coverage, ads_coverage, ads_total_length, required, threshold, stationary, fallback_sufficient, ads_source, ads_status, speed, horizon_s, coverage_ratio):
    result = dict(meta)
    result['points'] = np.asarray(points, dtype=np.float64).copy()
    result['coordinate_frame'] = 'carla_world'
    result['source'] = source
    result['route_status'] = status
    result['fallback_reason'] = reason
    result['ads_source'] = ads_source
    result['coverage_m'] = float(coverage)
    result['ads_coverage_m'] = float(ads_coverage)
    result['ads_total_length_m'] = float(ads_total_length)
    result['required_coverage_m'] = float(required)
    result['decision_threshold_m'] = float(threshold)
    result['coverage_ratio'] = float(coverage_ratio)
    result['ego_speed_mps'] = float(speed)
    result['horizon_s'] = float(horizon_s)
    result['stationary'] = bool(stationary)
    result['short_coverage'] = bool(False if stationary else coverage + 1e-09 < required)
    result['fallback_coverage_sufficient'] = fallback_sufficient
    result['time_semantics'] = TIME_SEMANTICS
    if ads_status is not None:
        result['ads_status'] = ads_status
    upstream_reason = meta.get('fallback_reason')
    if upstream_reason:
        result['upstream_fallback_reason'] = upstream_reason
    return result

def prepare_sampling_route(ads_route, fallback_route, ego_position, ego_speed, horizon_s, *, ads_status=None, coverage_ratio=0.9, min_expected_distance_m=43.0, stationary_epsilon_m=0.5, max_start_gap_m=5.0, max_segment_gap_m=100.0):
    (ads_points, ads_meta) = _parse_route(ads_route)
    (fallback_points, fallback_meta) = _parse_route(fallback_route)
    if ads_route is None:
        ads_source = None
        ads_reason = 'ads_missing'
    elif ads_points is None:
        ads_source = ads_meta.get('source')
        ads_reason = 'ads_invalid'
    else:
        ads_source = ads_meta.get('source', 'unknown')
        ads_reason = None
    try:
        position = np.asarray(ego_position, dtype=np.float64).reshape(2)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(position).all():
        return None
    try:
        speed = abs(float(ego_speed))
    except (TypeError, ValueError):
        speed = 0.0
    if not math.isfinite(speed):
        speed = 0.0
    try:
        horizon_s = float(horizon_s)
    except (TypeError, ValueError):
        horizon_s = 0.0
    if not math.isfinite(horizon_s):
        horizon_s = 0.0
    ratio = min(max(float(coverage_ratio), 0.0), 1.0)
    min_expected = max(float(min_expected_distance_m), 0.0)
    required = max(min_expected, speed * max(horizon_s, 0.0))
    threshold = max(min_expected, ratio * speed * max(horizon_s, 0.0))
    ads_total_length = route_coverage_m(ads_points) if ads_points is not None else 0.0

    def result(points, meta, source, status, reason, coverage, ads_coverage, stationary, fallback_sufficient, upstream_reason=None):
        if upstream_reason:
            reason = f'{reason};upstream={upstream_reason}' if reason else upstream_reason
        return _build_route(points=points, meta=meta, source=source, status=status, reason=reason, coverage=coverage, ads_coverage=ads_coverage, ads_total_length=ads_total_length, required=required, threshold=threshold, stationary=stationary, fallback_sufficient=fallback_sufficient, ads_source=ads_source, ads_status=ads_status, speed=speed, horizon_s=horizon_s, coverage_ratio=ratio)
    if ads_points is None:
        if fallback_points is None:
            return None
        (suffix, rejection) = _select_fallback(fallback_points, position, required, max_start_gap_m, max_segment_gap_m)
        if suffix is None:
            return None
        coverage = route_coverage_m(suffix)
        return result(suffix, fallback_meta, fallback_meta.get('source', 'global_route'), 'fallback', ads_reason, coverage, 0.0, False, coverage + 1e-09 >= required, upstream_reason=fallback_meta.get('fallback_reason'))
    ads_forward = _forward_route(ads_points, position)
    ads_coverage = route_coverage_m(ads_forward)
    if ads_total_length <= stationary_epsilon_m:
        return result(ads_points, ads_meta, ads_source, 'ok', '', ads_coverage, ads_coverage, True, None, upstream_reason=ads_meta.get('fallback_reason'))
    if ads_coverage + 1e-09 >= threshold:
        return result(ads_points, ads_meta, ads_source, 'ok', '', ads_coverage, ads_coverage, False, None, upstream_reason=ads_meta.get('fallback_reason'))
    if fallback_points is None:
        reason = 'ads_coverage_short_no_fallback' if fallback_route is None else 'ads_coverage_short_invalid_fallback'
        return result(ads_points, ads_meta, ads_source, 'short_coverage', reason, ads_coverage, ads_coverage, False, None, upstream_reason=ads_meta.get('fallback_reason'))
    (suffix, rejection) = _select_fallback(fallback_points, position, required, max_start_gap_m, max_segment_gap_m)
    if suffix is None:
        return result(ads_points, ads_meta, ads_source, 'short_coverage', f'ads_coverage_short_{rejection}', ads_coverage, ads_coverage, False, None, upstream_reason=ads_meta.get('fallback_reason') or fallback_meta.get('fallback_reason'))
    fallback_coverage = route_coverage_m(suffix)
    if fallback_coverage <= ads_coverage + 0.5:
        return result(ads_points, ads_meta, ads_source, 'short_coverage', 'ads_coverage_short_fallback_not_longer', ads_coverage, ads_coverage, False, None, upstream_reason=fallback_meta.get('fallback_reason'))
    return result(suffix, fallback_meta, fallback_meta.get('source', 'global_route'), 'fallback', 'ads_coverage_short', fallback_coverage, ads_coverage, False, fallback_coverage + 1e-09 >= required, upstream_reason=fallback_meta.get('fallback_reason'))
