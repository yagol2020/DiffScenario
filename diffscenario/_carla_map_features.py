from __future__ import annotations
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
from diffscenario._geometry import carla_state_to_world
RICH_MAP_FEATURE_DIM = 16
_TRAFFIC_ONE_HOT = {'GREEN': np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 'YELLOW': np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), 'RED': np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), 'UNKNOWN': np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)}
_TRAFFIC_PRIORITY = {'UNKNOWN': 0, 'GREEN': 1, 'YELLOW': 2, 'RED': 3}

@dataclass
class _LaneRecord:
    key: Tuple[int, int, int]
    center: np.ndarray
    headings: np.ndarray
    widths: np.ndarray
    junction: np.ndarray
    speed_limit: float
    has_speed_limit: bool
    is_connector: bool
    lane_change: int

class CarlaMapFeatureExtractor:

    def __init__(self, carla_map, max_lanes: int=128, points_per_lane: int=10, radius: float=80.0, sample_resolution: float=2.0):
        self.carla_map = carla_map
        self.max_lanes = int(max_lanes)
        self.points_per_lane = int(points_per_lane)
        self.radius = float(radius)
        self.sample_resolution = float(sample_resolution)
        self._lane_records: List[_LaneRecord] = []
        self._lane_polylines: List[np.ndarray] = []
        self.last_lane_metadata: List[dict] = []
        self._build_lane_records(carla_map)

    def _build_lane_records(self, carla_map) -> None:
        import carla
        waypoints = carla_map.generate_waypoints(self.sample_resolution)
        groups: Dict[Tuple[int, int, int], List] = defaultdict(list)
        for wp in waypoints:
            lane_type = getattr(wp, 'lane_type', None)
            if lane_type is not None and lane_type != carla.LaneType.Driving:
                continue
            groups[wp.road_id, wp.lane_id, wp.section_id].append(wp)
        for (key, wps) in groups.items():
            if len(wps) < 2:
                continue
            wps.sort(key=lambda w: w.s)
            xs = np.asarray([w.transform.location.x for w in wps], dtype=np.float64)
            ys = np.asarray([-w.transform.location.y for w in wps], dtype=np.float64)
            center = np.stack([xs, ys], axis=-1)
            (center, keep) = self._dedupe(center)
            if center.shape[0] < 2:
                continue
            wps = [wps[i] for i in keep]
            headings = np.asarray([-math.radians(float(w.transform.rotation.yaw)) for w in wps], dtype=np.float64)
            widths = np.asarray([max(float(getattr(w, 'lane_width', 3.5)), 0.5) for w in wps], dtype=np.float64)
            junction = np.asarray([self._is_junction(w) for w in wps], dtype=np.bool_)
            segments = np.diff(center, axis=0)
            segment_heading = np.stack([np.cos(headings[:-1]), np.sin(headings[:-1])], axis=-1)
            if float(np.sum(segments * segment_heading)) < 0.0:
                center = center[::-1].copy()
                headings = headings[::-1].copy()
                widths = widths[::-1].copy()
                junction = junction[::-1].copy()
            (speed_limit, has_speed_limit) = self._speed_limit(wps)
            lane_change = 0
            try:
                lane_change = int(getattr(wps[0], 'lane_change', 0))
            except Exception:
                lane_change = 0
            is_connector = bool(getattr(wps[0], 'is_intersection', False) or float(np.mean(junction)) >= 0.5)
            record = _LaneRecord(key=(int(key[0]), int(key[1]), int(key[2])), center=center.astype(np.float32), headings=headings.astype(np.float32), widths=widths.astype(np.float32), junction=junction, speed_limit=float(speed_limit), has_speed_limit=bool(has_speed_limit), is_connector=is_connector, lane_change=lane_change)
            self._lane_records.append(record)
            self._lane_polylines.append(record.center)

    @staticmethod
    def _dedupe(points: np.ndarray) -> tuple[np.ndarray, list[int]]:
        keep = [0]
        for i in range(1, points.shape[0]):
            if np.linalg.norm(points[i] - points[keep[-1]]) > 0.001:
                keep.append(i)
        return (points[keep], keep)

    @staticmethod
    def _is_junction(wp) -> bool:
        value = getattr(wp, 'is_junction', None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if value is not None:
            return bool(value)
        value = getattr(wp, 'is_intersection', False)
        return bool(value() if callable(value) else value)

    @staticmethod
    def _speed_limit(wps: List) -> tuple[float, bool]:
        values: List[float] = []
        sample_indices = {0, len(wps) // 2, len(wps) - 1}
        for index in sample_indices:
            wp = wps[index]
            getter = getattr(wp, 'get_landmarks_of_type', None)
            if getter is None:
                continue
            try:
                landmarks = getter(30.0, '274')
            except Exception:
                continue
            for landmark in landmarks or []:
                try:
                    value = float(getattr(landmark, 'value', 0.0))
                except Exception:
                    continue
                if math.isfinite(value) and 0.0 < value <= 250.0:
                    values.append(value / 3.6)
        if not values:
            return (0.0, False)
        return (min(values), True)

    @property
    def num_lanes(self) -> int:
        return len(self._lane_records)

    def extract(self, ego_carla_x: float, ego_carla_y: float, ego_yaw_deg: float, world=None) -> np.ndarray:
        (features, _) = self._extract(ego_carla_x, ego_carla_y, ego_yaw_deg, world)
        return features[..., :2].reshape(self.max_lanes, -1)

    def extract_features(self, ego_carla_x: float, ego_carla_y: float, ego_yaw_deg: float, world=None) -> np.ndarray:
        (features, _) = self._extract(ego_carla_x, ego_carla_y, ego_yaw_deg, world)
        return features

    def _extract(self, ego_carla_x: float, ego_carla_y: float, ego_yaw_deg: float, world) -> tuple[np.ndarray, List[float]]:
        features = np.zeros((self.max_lanes, self.points_per_lane, RICH_MAP_FEATURE_DIM), dtype=np.float32)
        if not self._lane_records:
            self.last_lane_metadata = []
            return (features, [])
        (ego_wx, ego_wy, ego_wh, _) = carla_state_to_world(ego_carla_x, ego_carla_y, ego_yaw_deg, 0.0)
        cos_h = math.cos(-ego_wh)
        sin_h = math.sin(-ego_wh)
        traffic_by_key = self._traffic_state_by_lane(world)
        scored: List[Tuple[float, _LaneRecord, int, int, np.ndarray]] = []
        r2 = self.radius * self.radius
        for record in self._lane_records:
            dx = record.center[:, 0] - ego_wx
            dy = record.center[:, 1] - ego_wy
            d2 = dx * dx + dy * dy
            min_d2 = float(d2.min())
            if min_d2 > r2:
                continue
            (start, end, run_d2) = self._nearest_run(record.center, ego_wx, ego_wy, min(self.radius, 40.0))
            if start is None:
                continue
            scored.append((min(min_d2, run_d2), record, start, end, record.center[start:end + 1]))
        scored.sort(key=lambda item: item[0])
        metadata: List[dict] = []
        for (lane_idx, (_, record, start, end, seg)) in enumerate(scored[:self.max_lanes]):
            local_center = self._to_local(seg, ego_wx, ego_wy, cos_h, sin_h)
            widths = record.widths[start:end + 1]
            junction = record.junction[start:end + 1]
            (center, widths, junction) = self._resample(local_center, widths, junction, self.points_per_lane)
            state = traffic_by_key.get(record.key, 'UNKNOWN')
            self._fill_lane(features[lane_idx], center, widths, record, state)
            metadata.append({'lane_index': lane_idx, 'road_id': record.key[0], 'lane_id': record.key[1], 'section_id': record.key[2], 'is_connector': record.is_connector, 'junction_fraction': float(np.mean(junction)), 'lane_width_mean_m': float(np.mean(widths)), 'traffic_light': state, 'speed_limit_mps': record.speed_limit if record.has_speed_limit else None})
        self.last_lane_metadata = metadata
        return (features, [item[0] for item in scored[:self.max_lanes]])

    def _fill_road_geometry(self, row, center, widths):
        row[:, :2] = center
        row[:, 2:4] = self._direction(center)
        tangent = self._unit_direction(row[:, 2:4])
        left = np.stack([-tangent[:, 1], tangent[:, 0]], axis=-1) * (widths[:, None] * 0.5)
        row[:, 4:6] = left
        row[:, 6:8] = -left

    def _fill_lane(self, row, center, widths, record, state):
        self._fill_road_geometry(row, center, widths)
        row[:, 8:12] = _TRAFFIC_ONE_HOT.get(state, _TRAFFIC_ONE_HOT['UNKNOWN'])
        if record.has_speed_limit:
            row[:, 12] = record.speed_limit / 30.0
            row[:, 13] = 1.0
        row[:, 15] = float(record.is_connector)

    def execution_geometry(self, anchor, local_xy, *, world=None):
        from scipy.spatial import cKDTree
        (x, y, heading) = anchor
        (c, s) = (math.cos(heading), math.sin(heading))
        points = np.asarray(local_xy).reshape(-1, 2)
        if not len(points) or not np.isfinite(points).all():
            raise ValueError('Execution geometry requires finite trajectory points')
        query = cKDTree(points @ np.array([[c, s], [-s, c]]) + [x, y])
        corridor = 12.0 + self.sample_resolution
        runs = []
        for record in self._lane_records:
            (distances, _) = query.query(record.center, distance_upper_bound=corridor)
            edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(distances), False]))
            for (first, stop) in edges.reshape(-1, 2):
                start = max(0, first - 1)
                end = min(len(record.center), stop + 1)
                if end - start >= 2:
                    runs.append((record, start, end))
        count = max((stop - start for (_, start, stop) in runs), default=2)
        features = np.zeros((max(1, len(runs)), count, RICH_MAP_FEATURE_DIM), dtype=np.float32)
        signals = self._traffic_state_by_lane(world)
        for (row, (record, start, stop)) in zip(features, runs):
            span = slice(start, stop)
            center = self._to_local(record.center[span], x, y, c, -s)
            self._fill_lane(row[:len(center)], center, record.widths[span], record, signals.get(record.key, 'UNKNOWN'))
        return features

    def execution_path_geometry(self, anchor, waypoints, *, world=None) -> np.ndarray:
        import carla
        path = list(waypoints or [])
        if len(path) < 2 or any((wp.lane_type != carla.LaneType.Driving for wp in path)):
            raise ValueError('execution path requires at least two Driving waypoints')
        for (previous, current) in zip(path, path[1:]):
            (prev, cur) = (previous.transform.location, current.transform.location)
            gap = math.hypot(cur.x - prev.x, cur.y - prev.y)
            if abs(cur.z - prev.z) > 1.0:
                raise ValueError('execution path has a height gap')
            if gap > 6.0:
                raise ValueError('execution path is discontinuous: road gap')
            (previous_key, current_key) = (self._wp_key(previous), self._wp_key(current))
            if previous_key is not None and previous_key == current_key:
                continue
            step = max(gap, 0.05)
            witnesses = ((previous.next(step) or [], current_key, cur), (current.previous(step) or [], previous_key, prev))
            if not any((self._wp_key(wp) == key and math.hypot(wp.transform.location.x - ref.x, wp.transform.location.y - ref.y) <= 0.75 for (candidates, key, ref) in witnesses for wp in candidates)):
                raise ValueError('execution path is discontinuous: road transition')
        for _ in range(2):
            (first, loc) = (path[0], path[0].transform.location)
            prior = min(first.previous(2.0) or [], default=None, key=lambda wp: (wp.transform.location.x - loc.x) ** 2 + (wp.transform.location.y - loc.y) ** 2)
            if prior is None:
                break
            prior_loc = prior.transform.location
            gap = math.hypot(prior_loc.x - loc.x, prior_loc.y - loc.y)
            if self._wp_key(prior) != self._wp_key(first) or prior.lane_type != carla.LaneType.Driving or (not 0.001 < gap <= 2.5) or (abs(prior_loc.z - loc.z) > 1.0):
                break
            path.insert(0, prior)
        (x, y, heading) = anchor
        world_xy = np.asarray([[wp.transform.location.x, -wp.transform.location.y] for wp in path], dtype=np.float64)
        widths = np.asarray([max(float(wp.lane_width), 0.5) for wp in path], dtype=np.float32)
        features = np.zeros((1, len(path), RICH_MAP_FEATURE_DIM), dtype=np.float32)
        self._fill_road_geometry(features[0], self._to_local(world_xy, x, y, math.cos(heading), -math.sin(heading)), widths)
        states = self._traffic_state_by_lane(world)
        for (index, wp) in enumerate(path):
            state = states.get(self._wp_key(wp), 'UNKNOWN')
            features[0, index, 8:12] = _TRAFFIC_ONE_HOT[state]
            (speed_limit, has_speed_limit) = self._speed_limit([wp])
            if has_speed_limit:
                features[0, index, 12] = speed_limit / 30.0
                features[0, index, 13] = 1.0
            features[0, index, 15] = float(self._is_junction(wp))
        return features

    @staticmethod
    def _nearest_run(center: np.ndarray, ego_x: float, ego_y: float, span_radius_m: float) -> tuple[Optional[int], Optional[int], float]:
        d2 = (center[:, 0] - ego_x) ** 2 + (center[:, 1] - ego_y) ** 2
        nearest = int(np.argmin(d2))
        limit = max(float(span_radius_m) ** 2, 4.0)
        start = nearest
        end = nearest
        while start > 0 and d2[start - 1] <= limit:
            start -= 1
        while end + 1 < center.shape[0] and d2[end + 1] <= limit:
            end += 1
        if start == end:
            if start > 0:
                start -= 1
            elif end + 1 < center.shape[0]:
                end += 1
        return (start, end, float(np.min(d2[start:end + 1])))

    @staticmethod
    def _to_local(points: np.ndarray, ego_x: float, ego_y: float, cos_h: float, sin_h: float) -> np.ndarray:
        dx = points[:, 0] - ego_x
        dy = points[:, 1] - ego_y
        return np.stack([dx * cos_h - dy * sin_h, dx * sin_h + dy * cos_h], axis=-1).astype(np.float32)

    @staticmethod
    def _resample(center: np.ndarray, widths: np.ndarray, junction: np.ndarray, num: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if center.shape[0] == num:
            return (center.copy(), widths.copy(), junction.copy())
        if center.shape[0] < 2:
            return (np.repeat(center[:1], num, axis=0), np.repeat(widths[:1], num, axis=0), np.repeat(junction[:1], num, axis=0))
        seg = np.linalg.norm(np.diff(center, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = cum[-1]
        if total < 1e-06:
            return (np.repeat(center[:1], num, axis=0), np.repeat(widths[:1], num, axis=0), np.repeat(junction[:1], num, axis=0))
        targets = np.linspace(0.0, total, num)
        out_center = np.stack([np.interp(targets, cum, center[:, 0]), np.interp(targets, cum, center[:, 1])], axis=-1).astype(np.float32)
        out_widths = np.interp(targets, cum, widths).astype(np.float32)
        out_junction = np.interp(targets, cum, junction.astype(np.float32)) >= 0.5
        return (out_center, out_widths, out_junction)

    @staticmethod
    def _direction(center: np.ndarray) -> np.ndarray:
        direction = np.zeros_like(center, dtype=np.float32)
        if center.shape[0] > 1:
            direction[:-1] = center[1:] - center[:-1]
            direction[-1] = direction[-2]
        return direction

    @staticmethod
    def _unit_direction(direction: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        return direction / np.maximum(norm, 1e-06)

    @staticmethod
    def _light_state_name(light) -> str:
        state = getattr(light, 'state', None)
        if state is None:
            getter = getattr(light, 'get_state', None)
            state = getter() if callable(getter) else None
        name = str(getattr(state, 'name', state or 'UNKNOWN')).upper()
        return name if name in _TRAFFIC_ONE_HOT else 'UNKNOWN'

    @staticmethod
    def _world_traffic_lights(world) -> list:
        if world is None:
            return []
        get_actors = getattr(world, 'get_actors', None)
        if get_actors is None or not callable(get_actors):
            return []
        try:
            actors = get_actors()
            if hasattr(actors, 'filter'):
                return list(actors.filter('traffic.traffic_light*'))
            return [actor for actor in actors if 'traffic_light' in str(getattr(actor, 'type_id', '')).lower()]
        except Exception:
            return []

    def _traffic_state_by_lane(self, world) -> Dict[Tuple[int, int, int], str]:
        states: Dict[Tuple[int, int, int], str] = {}
        for light in self._world_traffic_lights(world):
            state = self._light_state_name(light)
            waypoints = []
            for method_name in ('get_stop_waypoints', 'get_affected_lane_waypoints'):
                getter = getattr(light, method_name, None)
                if getter is None or not callable(getter):
                    continue
                try:
                    waypoints.extend(list(getter() or []))
                except Exception:
                    continue
            for wp in waypoints:
                key = self._wp_key(wp)
                if key is not None:
                    self._merge_state(states, key, state)
                next_fn = getattr(wp, 'next', None)
                if next_fn is None:
                    continue
                try:
                    next_wps = next_fn(2.0)
                except Exception:
                    next_wps = []
                for next_wp in next_wps or []:
                    next_key = self._wp_key(next_wp)
                    if next_key is not None:
                        self._merge_state(states, next_key, state)
        return states

    @staticmethod
    def _merge_state(states, key, state: str) -> None:
        old = states.get(key, 'UNKNOWN')
        if _TRAFFIC_PRIORITY.get(state, 0) >= _TRAFFIC_PRIORITY.get(old, 0):
            states[key] = state

    @staticmethod
    def _wp_key(wp) -> Optional[Tuple[int, int, int]]:
        try:
            return (int(wp.road_id), int(wp.lane_id), int(wp.section_id))
        except Exception:
            return None

def build_extractor_from_xodr(xodr_path: str, map_name: str='offline', **kwargs) -> CarlaMapFeatureExtractor:
    import carla
    from pathlib import Path
    xodr = Path(xodr_path).read_text(encoding='utf-8')
    carla_map = carla.Map(map_name, xodr)
    return CarlaMapFeatureExtractor(carla_map, **kwargs)
