from __future__ import annotations
import math
from typing import Tuple
import numpy as np

def carla_state_to_world(loc_x: float, loc_y: float, yaw_deg: float, speed: float) -> Tuple[float, float, float, float]:
    world_x = loc_x
    world_y = -loc_y
    world_h = -math.radians(yaw_deg)
    return (world_x, world_y, _wrap_angle(world_h), speed)

def world_pose_to_carla(world_x: float, world_y: float, world_h: float) -> Tuple[float, float, float]:
    loc_x = world_x
    loc_y = -world_y
    yaw_deg = -math.degrees(world_h)
    return (loc_x, loc_y, yaw_deg)

def world_to_ego_centric(x: float, y: float, heading: float, ego_x: float, ego_y: float, ego_heading: float) -> Tuple[float, float, float]:
    dx = x - ego_x
    dy = y - ego_y
    cos_h = math.cos(-ego_heading)
    sin_h = math.sin(-ego_heading)
    local_x = dx * cos_h - dy * sin_h
    local_y = dx * sin_h + dy * cos_h
    return (local_x, local_y, _wrap_angle(heading - ego_heading))

def ego_centric_to_world(local_x: float, local_y: float, local_heading: float, ego_x: float, ego_y: float, ego_heading: float) -> Tuple[float, float, float]:
    cos_h = math.cos(ego_heading)
    sin_h = math.sin(ego_heading)
    dx = local_x * cos_h - local_y * sin_h
    dy = local_x * sin_h + local_y * cos_h
    return (ego_x + dx, ego_y + dy, _wrap_angle(local_heading + ego_heading))

def ego_centric_xy_to_carla(local_xy: np.ndarray, ego_world_x: float, ego_world_y: float, ego_world_h: float) -> np.ndarray:
    cos_h = math.cos(ego_world_h)
    sin_h = math.sin(ego_world_h)
    lx = local_xy[:, 0]
    ly = local_xy[:, 1]
    wx = ego_world_x + lx * cos_h - ly * sin_h
    wy = ego_world_y + lx * sin_h + ly * cos_h
    carla_x = wx
    carla_y = -wy
    return np.stack([carla_x, carla_y], axis=-1)

def reconstruct_xy_from_speed_heading(speed: np.ndarray, heading: np.ndarray, start_x: float, start_y: float, dt: float) -> np.ndarray:
    T = len(speed)
    xy = np.zeros((T, 2), dtype=np.float32)
    (x, y) = (float(start_x), float(start_y))
    for i in range(T):
        x += float(speed[i]) * math.cos(float(heading[i])) * dt
        y += float(speed[i]) * math.sin(float(heading[i])) * dt
        xy[i] = [x, y]
    return xy

def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi

def interfuser_waypoints_to_ego_route(pred_waypoints: np.ndarray, future_steps: int) -> np.ndarray:
    out = np.zeros((2, future_steps), dtype=np.float32)
    if pred_waypoints is None:
        return out
    wp = np.asarray(pred_waypoints, dtype=np.float32).reshape(-1, 2)
    if wp.shape[0] == 0:
        return out
    ds = np.stack([-wp[:, 1], -wp[:, 0]], axis=-1)
    route = np.concatenate([np.zeros((1, 2), dtype=np.float32), ds], axis=0)
    seg = np.linalg.norm(np.diff(route, axis=0), axis=1)
    total = float(seg.sum())
    if total < 0.001:
        return out
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.linspace(0.0, total, future_steps)
    rx = np.interp(targets, cum, route[:, 0])
    ry = np.interp(targets, cum, route[:, 1])
    out[0] = rx.astype(np.float32)
    out[1] = ry.astype(np.float32)
    return out
