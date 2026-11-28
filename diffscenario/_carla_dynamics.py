from __future__ import annotations
import math
from typing import Any, Dict, Optional
_SANE_RANGES = {'wheel_base': (1.5, 8.0), 'max_steer_angle': (0.2, 1.2), 'max_speed': (10.0, 80.0), 'max_accel': (1.5, 12.0), 'max_decel': (3.0, 15.0), 'max_yaw_rate': (0.2, 2.5), 'max_lateral_accel': (3.0, 15.0)}
_DEFAULTS = {'wheel_base': 3.00463623046875, 'max_steer_angle': 0.6, 'max_speed': 64.5771823237902, 'max_accel': 9.79564930784443, 'max_decel': 4.101662638248004, 'max_yaw_rate': 0.8, 'max_lateral_accel': 7.0}

def _clamp_or_default(name: str, value: float) -> float:
    (lo, hi) = _SANE_RANGES[name]
    if lo <= value <= hi:
        return value
    return _DEFAULTS[name]

def _wheel_base_from_physics(pc) -> float:
    wheels = pc.wheels
    if len(wheels) < 4:
        return _DEFAULTS['wheel_base']
    front_x = (wheels[0].position.x + wheels[1].position.x) / 2.0
    rear_x = (wheels[2].position.x + wheels[3].position.x) / 2.0
    return abs(front_x - rear_x) / 100.0

def _max_steer_from_physics(pc) -> float:
    wheels = pc.wheels
    if len(wheels) < 2:
        return _DEFAULTS['max_steer_angle']
    avg_deg = (wheels[0].max_steer_angle + wheels[1].max_steer_angle) / 2.0
    return math.radians(avg_deg)

def _estimate_max_speed(pc) -> float:
    wheels = pc.wheels
    if not wheels:
        return _DEFAULTS['max_speed']
    wheel_radius = wheels[0].radius / 100.0
    max_rpm = float(pc.max_rpm) if pc.max_rpm > 0 else 6000.0
    final_ratio = float(pc.final_ratio) if pc.final_ratio > 0 else 3.5
    gear_ratios = [float(g.ratio) for g in pc.forward_gears] if pc.forward_gears else []
    if not gear_ratios:
        return _DEFAULTS['max_speed']
    top_gear = min(gear_ratios)
    if top_gear <= 0:
        return _DEFAULTS['max_speed']
    omega_engine = max_rpm * 2.0 * math.pi / 60.0
    omega_wheel = omega_engine / (top_gear * final_ratio)
    v_max = omega_wheel * wheel_radius
    return v_max

def _estimate_max_accel(pc) -> float:
    mass = float(pc.mass) if pc.mass > 0 else 1500.0
    wheels = pc.wheels
    if not wheels:
        return _DEFAULTS['max_accel']
    wheel_radius = wheels[0].radius / 100.0
    peak_torque = 0.0
    if pc.torque_curve:
        for pt in pc.torque_curve:
            if pt.y > peak_torque:
                peak_torque = pt.y
    if peak_torque <= 0:
        return _DEFAULTS['max_accel']
    final_ratio = float(pc.final_ratio) if pc.final_ratio > 0 else 3.5
    gear_ratios = [float(g.ratio) for g in pc.forward_gears] if pc.forward_gears else []
    first_gear = max(gear_ratios) if gear_ratios else 3.5
    wheel_force = peak_torque * first_gear * final_ratio / max(wheel_radius, 0.1)
    accel = wheel_force / mass
    return accel

def _estimate_max_decel(pc) -> float:
    mass = float(pc.mass) if pc.mass > 0 else 1500.0
    wheels = pc.wheels
    if not wheels:
        return _DEFAULTS['max_decel']
    wheel_radius = wheels[0].radius / 100.0
    total_brake_torque = 0.0
    for w in wheels:
        total_brake_torque += float(w.max_brake_torque)
    if total_brake_torque <= 0:
        return _DEFAULTS['max_decel']
    decel = total_brake_torque / (mass * max(wheel_radius, 0.1))
    return decel

def _estimate_max_yaw_rate(max_steer_angle: float, wheel_base: float) -> float:
    ref_speed = 10.0
    if wheel_base < 0.5:
        wheel_base = 2.8
    return ref_speed * math.tan(max_steer_angle) / wheel_base

def _estimate_max_lateral_accel(pc) -> float:
    wheels = pc.wheels
    if not wheels:
        return _DEFAULTS['max_lateral_accel']
    frictions = [float(w.tire_friction) for w in wheels]
    min_friction = min(frictions) if frictions else 1.0
    g = 9.81
    return min_friction * 0.7 * g

def extract_vehicle_dynamics(vehicle) -> Dict[str, float]:
    pc = vehicle.get_physics_control()
    wheel_base = _wheel_base_from_physics(pc)
    max_steer_angle = _max_steer_from_physics(pc)
    max_speed = _estimate_max_speed(pc)
    max_accel = _estimate_max_accel(pc)
    max_decel = _estimate_max_decel(pc)
    max_yaw_rate = _estimate_max_yaw_rate(max_steer_angle, wheel_base)
    max_lateral_accel = _estimate_max_lateral_accel(pc)
    return {'wheel_base': _clamp_or_default('wheel_base', wheel_base), 'max_steer_angle': _clamp_or_default('max_steer_angle', max_steer_angle), 'max_speed': _clamp_or_default('max_speed', max_speed), 'max_accel': _clamp_or_default('max_accel', max_accel), 'max_decel': _clamp_or_default('max_decel', max_decel), 'max_yaw_rate': _clamp_or_default('max_yaw_rate', max_yaw_rate), 'max_lateral_accel': _clamp_or_default('max_lateral_accel', max_lateral_accel)}

def get_defaults() -> Dict[str, float]:
    return dict(_DEFAULTS)
