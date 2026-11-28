from __future__ import annotations
import math
from typing import Iterable, Sequence
import numpy as np
from dataset_process.map_arrays import align_boundary_offsets
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
RICH_MAP_FEATURE_DIM = 16

def _wrap_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi

def _to_local(x: float, y: float, heading: float, ref_x: float, ref_y: float, ref_heading: float) -> tuple[float, float, float]:
    dx = x - ref_x
    dy = y - ref_y
    cos_h = math.cos(-ref_heading)
    sin_h = math.sin(-ref_heading)
    local_x = dx * cos_h - dy * sin_h
    local_y = dx * sin_h + dy * cos_h
    return (local_x, local_y, _wrap_to_pi(heading - ref_heading))

def _sample_path(path: Sequence, num_points: int) -> list:
    if len(path) == 0:
        return []
    if len(path) >= num_points:
        indices = np.linspace(0, len(path) - 1, num_points, dtype=int)
        return [path[index] for index in indices]
    return list(path)

def _aligned_boundary_offsets(center_local: np.ndarray, boundary_path: Sequence, ref_pose: tuple[float, float, float], valid_len: int) -> np.ndarray:
    if len(boundary_path) < 2 or valid_len < 2:
        return np.zeros_like(center_local)
    boundary_local = np.zeros((len(boundary_path), 2), dtype=np.float32)
    for (index, point) in enumerate(boundary_path):
        (local_x, local_y, _) = _to_local(point.x, point.y, point.heading, ref_pose[0], ref_pose[1], ref_pose[2])
        boundary_local[index] = [local_x, local_y]
    return align_boundary_offsets(center_local, boundary_local, valid_len)

def _traffic_one_hot(lane_id: str, traffic_light_data: Iterable | None) -> np.ndarray:
    if traffic_light_data is None:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    for data in traffic_light_data:
        if str(getattr(data, 'lane_connector_id', '')) != str(lane_id):
            continue
        status_name = getattr(getattr(data, 'status', None), 'name', 'UNKNOWN')
        if status_name == 'GREEN':
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if status_name == 'YELLOW':
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        if status_name == 'RED':
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

def build_rich_map_features(map_api, ref_pose: tuple[float, float, float], radius: float, max_lanes: int, points_per_lane: int, route_roadblock_ids: Iterable[str] | None=None, traffic_light_data: Iterable | None=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    map_lanes = np.zeros((max_lanes, points_per_lane, 2), dtype=np.float32)
    map_features = np.zeros((max_lanes, points_per_lane, RICH_MAP_FEATURE_DIM), dtype=np.float32)
    map_mask = np.zeros((max_lanes, points_per_lane), dtype=np.bool_)
    layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    query_pose = StateSE2(ref_pose[0], ref_pose[1], ref_pose[2])
    map_objects_by_layer = map_api.get_proximal_map_objects(query_pose, radius, layers)
    lanes = [(lane, False) for lane in map_objects_by_layer.get(SemanticMapLayer.LANE, [])]
    lanes += [(lane, True) for lane in map_objects_by_layer.get(SemanticMapLayer.LANE_CONNECTOR, [])]
    lanes.sort(key=lambda lane_item: min((math.hypot(point.x - ref_pose[0], point.y - ref_pose[1]) for point in lane_item[0].baseline_path.discrete_path), default=float('inf')))
    route_ids = {str(route_id) for route_id in route_roadblock_ids or [] if route_id}
    for (lane_index, (lane, is_connector)) in enumerate(lanes[:max_lanes]):
        path = lane.baseline_path.discrete_path
        sampled_path = _sample_path(path, points_per_lane)
        if len(sampled_path) == 0:
            continue
        center_local = np.zeros((points_per_lane, 2), dtype=np.float32)
        for (point_index, point) in enumerate(sampled_path[:points_per_lane]):
            (local_x, local_y, _) = _to_local(point.x, point.y, point.heading, ref_pose[0], ref_pose[1], ref_pose[2])
            center_local[point_index] = [local_x, local_y]
            map_lanes[lane_index, point_index] = [local_x, local_y]
            map_mask[lane_index, point_index] = True
        direction = np.zeros_like(center_local)
        valid_len = len(sampled_path)
        if valid_len > 1:
            direction[:valid_len - 1] = center_local[1:valid_len] - center_local[:valid_len - 1]
            direction[valid_len - 1] = direction[valid_len - 2]
        left_path = getattr(getattr(lane, 'left_boundary', None), 'discrete_path', [])
        right_path = getattr(getattr(lane, 'right_boundary', None), 'discrete_path', [])
        left_offsets = _aligned_boundary_offsets(center_local, left_path, ref_pose, valid_len)
        right_offsets = _aligned_boundary_offsets(center_local, right_path, ref_pose, valid_len)
        traffic = _traffic_one_hot(str(lane.id), traffic_light_data)
        speed_limit = getattr(lane, 'speed_limit_mps', None)
        has_speed_limit = speed_limit is not None
        speed_feature = float(speed_limit or 0.0) / 30.0
        roadblock_id = str(lane.get_roadblock_id()) if hasattr(lane, 'get_roadblock_id') else ''
        on_route = float(bool(route_ids) and roadblock_id in route_ids)
        map_features[lane_index, :, 0:2] = center_local
        map_features[lane_index, :, 2:4] = direction
        map_features[lane_index, :, 4:6] = left_offsets
        map_features[lane_index, :, 6:8] = right_offsets
        map_features[lane_index, :, 8:12] = traffic
        map_features[lane_index, :, 12] = speed_feature
        map_features[lane_index, :, 13] = float(has_speed_limit)
        map_features[lane_index, :, 14] = on_route
        map_features[lane_index, :, 15] = float(is_connector)
    return (map_lanes, map_features, map_mask)
