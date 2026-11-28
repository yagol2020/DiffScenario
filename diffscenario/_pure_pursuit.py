from __future__ import annotations
import math
from typing import Optional
import numpy as np


class PIDTrajectoryTracker:
    """Lateral and longitudinal PID controller for tracking generated NPC waypoints in CARLA."""

    def __init__(
        self,
        wheel_base: float = 2.8,
        lookahead_base: float = 3.0,
        lookahead_gain: float = 0.5,
        max_steer_rad: float = 0.6,
        kp_lat: float = 1.0,
        ki_lat: float = 0.05,
        kd_lat: float = 0.15,
        kp_speed: float = 0.5,
        ki_speed: float = 0.05,
        kd_speed: float = 0.05,
        max_throttle: float = 0.85,
        max_brake: float = 0.75,
        dt: float = 0.05,
    ):
        self.wheel_base = float(wheel_base)
        self.lookahead_base = float(lookahead_base)
        self.lookahead_gain = float(lookahead_gain)
        self.max_steer_rad = float(max_steer_rad)
        self.kp_lat = float(kp_lat)
        self.ki_lat = float(ki_lat)
        self.kd_lat = float(kd_lat)
        self.kp_speed = float(kp_speed)
        self.ki_speed = float(ki_speed)
        self.kd_speed = float(kd_speed)
        self.max_throttle = float(max_throttle)
        self.max_brake = float(max_brake)
        self.dt = float(dt)
        self._lat_integral = 0.0
        self._prev_lat_err: Optional[float] = None
        self._speed_integral = 0.0
        self._prev_speed_err: Optional[float] = None

    def reset(self) -> None:
        self._lat_integral = 0.0
        self._prev_lat_err = None
        self._speed_integral = 0.0
        self._prev_speed_err = None

    def compute_control(
        self,
        cur_x: float,
        cur_y: float,
        cur_yaw_deg: float,
        cur_speed: float,
        waypoints: np.ndarray,
        target_speeds: Optional[np.ndarray] = None,
        target_speed_mps: Optional[float] = None,
        dt: Optional[float] = None,
    ):
        import carla

        control = carla.VehicleControl()
        if waypoints is None or len(waypoints) == 0:
            control.throttle = 0.0
            control.brake = 0.3
            control.steer = 0.0
            return control

        step_dt = float(dt if dt is not None and dt > 1e-4 else self.dt)
        lookahead = self.lookahead_base + self.lookahead_gain * max(0.0, float(cur_speed))
        target_idx = self._find_lookahead_index(cur_x, cur_y, waypoints, lookahead)
        tx, ty = float(waypoints[target_idx, 0]), float(waypoints[target_idx, 1])

        # Transform target waypoint into vehicle body frame (CARLA left-handed: +x forward, +y right)
        yaw = math.radians(cur_yaw_deg)
        dx = tx - cur_x
        dy = ty - cur_y
        local_x = dx * math.cos(yaw) + dy * math.sin(yaw)
        local_y = -dx * math.sin(yaw) + dy * math.cos(yaw)
        dist = math.hypot(local_x, local_y)

        # Lateral PID on heading error toward lookahead waypoint
        if dist < 1e-3:
            steer = 0.0
        else:
            heading_err = math.atan2(local_y, local_x)
            self._lat_integral = float(np.clip(self._lat_integral + heading_err * step_dt, -1.5, 1.5))
            lat_deriv = 0.0 if self._prev_lat_err is None else (heading_err - self._prev_lat_err) / step_dt
            self._prev_lat_err = heading_err
            steer_rad = self.kp_lat * heading_err + self.ki_lat * self._lat_integral + self.kd_lat * lat_deriv
            steer = float(np.clip(steer_rad / max(self.max_steer_rad, 0.1), -1.0, 1.0))

        # Longitudinal PID on target speed
        if target_speed_mps is not None:
            target_speed = float(target_speed_mps)
        elif target_speeds is not None and len(target_speeds) > 0:
            tgt_idx = min(target_idx, len(target_speeds) - 1)
            target_speed = float(target_speeds[tgt_idx])
        else:
            target_speed = self._estimate_speed(waypoints, target_idx)

        speed_err = target_speed - float(cur_speed)
        self._speed_integral = float(np.clip(self._speed_integral + speed_err * step_dt, -10.0, 10.0))
        speed_deriv = 0.0 if self._prev_speed_err is None else (speed_err - self._prev_speed_err) / step_dt
        self._prev_speed_err = speed_err
        accel_cmd = self.kp_speed * speed_err + self.ki_speed * self._speed_integral + self.kd_speed * speed_deriv

        if accel_cmd >= 0.0:
            control.throttle = float(np.clip(accel_cmd, 0.0, self.max_throttle))
            control.brake = 0.0
        else:
            control.throttle = 0.0
            control.brake = float(np.clip(-accel_cmd, 0.0, self.max_brake))
        control.steer = steer
        return control

    def _find_lookahead_index(self, cur_x: float, cur_y: float, waypoints: np.ndarray, lookahead: float) -> int:
        dists = np.hypot(waypoints[:, 0] - cur_x, waypoints[:, 1] - cur_y)
        nearest = int(np.argmin(dists))
        for i in range(nearest, len(waypoints)):
            if dists[i] >= lookahead:
                return i
        return len(waypoints) - 1

    def _estimate_speed(self, waypoints: np.ndarray, idx: int, dt: float = 0.1) -> float:
        if len(waypoints) < 2:
            return 0.0
        j = min(idx, len(waypoints) - 2)
        seg = math.hypot(waypoints[j + 1, 0] - waypoints[j, 0], waypoints[j + 1, 1] - waypoints[j, 1])
        return seg / dt


# Backward-compatible alias
PurePursuitTracker = PIDTrajectoryTracker
