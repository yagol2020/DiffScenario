from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Final, Protocol, TypeAlias
import numpy as np
import numpy.typing as npt
CsvScalar: TypeAlias = str | int | float | bool | None
CsvRow: TypeAlias = dict[str, CsvScalar]
NpcControlSource: TypeAlias = Mapping[str, object]
NpcControlSources: TypeAlias = Mapping[int, NpcControlSource | None]
TrajectoryValue: TypeAlias = npt.NDArray[np.float32] | npt.NDArray[np.float64] | Sequence[float] | Sequence[Sequence[float]]

class VectorLike(Protocol):

    @property
    def x(self) -> float:
        ...

    @property
    def y(self) -> float:
        ...

    @property
    def z(self) -> float:
        ...

class RotationLike(Protocol):

    @property
    def yaw(self) -> float:
        ...

class TransformLike(Protocol):

    @property
    def location(self) -> VectorLike:
        ...

    @property
    def rotation(self) -> RotationLike:
        ...

class ControlLike(Protocol):

    @property
    def throttle(self) -> float:
        ...

    @property
    def steer(self) -> float:
        ...

    @property
    def brake(self) -> float:
        ...

class WheelLike(Protocol):

    @property
    def max_steer_angle(self) -> float:
        ...

class PhysicsControlLike(Protocol):

    @property
    def wheels(self) -> Sequence[WheelLike]:
        ...

class ActorLike(Protocol):

    @property
    def id(self) -> int:
        ...

    @property
    def type_id(self) -> str:
        ...

    def get_location(self) -> VectorLike:
        ...

    def get_velocity(self) -> VectorLike:
        ...

    def get_acceleration(self) -> VectorLike:
        ...

    def get_transform(self) -> TransformLike:
        ...

    def get_control(self) -> ControlLike:
        ...

    def get_physics_control(self) -> PhysicsControlLike:
        ...

class TrajectoryProvider(Protocol):

    def get_npcs_vehicles_future_trajs(self) -> Mapping[int, Mapping[str, TrajectoryValue]]:
        ...
ACTOR_FIELDS: Final = ['scenario_idx', 'sample_idx', 'sim_time_s', 'role', 'npc_idx', 'actor_id', 'actor_type', 'x_m', 'y_m', 'z_m', 'speed_mps', 'velocity_x_mps', 'velocity_y_mps', 'velocity_z_mps', 'throttle', 'brake', 'steer_control', 'steering_angle_deg', 'steering_angle_rad', 'acceleration_x_mps2', 'acceleration_y_mps2', 'acceleration_z_mps2', 'acceleration_mps2', 'heading_yaw_deg', 'heading_rad', 'roll_deg', 'pitch_deg', 'carla_frame', 'carla_timestamp', 'bbox_extent_x_m', 'bbox_extent_y_m', 'bbox_extent_z_m', 'bbox_center_x_m', 'bbox_center_y_m', 'bbox_center_z_m', 'bbox_rotation_roll_deg', 'bbox_rotation_pitch_deg', 'bbox_rotation_yaw_deg', 'controlled_by_diffusion', 'npc_control_source', 'npc_control_source_generation_idx']
GENERATED_FIELDS: Final = ['scenario_idx', 'npc_controller', 'generation_idx', 'source_generation_idx', 'generation_sim_time_s', 'target_sim_time_s', 'npc_idx', 'actor_id', 'step_idx', 'generated_x_m', 'generated_y_m', 'generated_z_m', 'generated_speed_mps', 'generated_heading_rad', 'generated_heading_deg']
ERROR_FIELDS: Final = ['scenario_idx', 'npc_controller', 'generation_idx', 'source_generation_idx', 'generation_sim_time_s', 'target_sim_time_s', 'npc_idx', 'actor_id', 'step_idx', 'matched', 'actual_sim_time_s', 'actual_actor_id', 'controlled_by_diffusion', 'tracking_valid', 'generated_x_m', 'generated_y_m', 'actual_x_m', 'actual_y_m', 'actual_z_m', 'generated_speed_mps', 'actual_speed_mps', 'xy_error_m', 'path_error_m', 'speed_error_mps']
SUMMARY_FIELDS: Final = ['scenario_idx', 'npc_controller', 'generation_idx', 'source_generation_idx', 'npc_idx', 'actor_id', 'horizon_step_count', 'time_matched_step_count', 'matched_step_count', 'matched_fraction', 'controlled_step_count', 'controlled_coverage', 'after_handoff_step_count', 'mean_xy_error_m', 'rmse_xy_error_m', 'max_xy_error_m', 'final_xy_error_m', 'mean_path_error_m', 'max_path_error_m', 'mean_speed_error_mps', 'all_time_mean_xy_error_m', 'all_time_max_xy_error_m', 'all_time_mean_speed_error_mps']

@dataclass(frozen=True, slots=True)
class SimulationDataFiles:
    actor_states_file: str
    generated_trajectories_file: str
    trajectory_tracking_error_file: str
    trajectory_tracking_summary_file: str

    def to_metrics_fields(self) -> CsvRow:
        return {'actor_states_file': self.actor_states_file, 'generated_trajectories_file': self.generated_trajectories_file, 'trajectory_tracking_error_file': self.trajectory_tracking_error_file, 'trajectory_tracking_summary_file': self.trajectory_tracking_summary_file}

@dataclass(frozen=True, slots=True)
class ActorStateRecord:
    row: CsvRow

    @property
    def npc_idx(self) -> int | None:
        return _optional_int(self.row['npc_idx'])

    @property
    def actor_id(self) -> int:
        return _required_int(self.row['actor_id'])

    @property
    def sim_time_s(self) -> float:
        return _required_float(self.row['sim_time_s'])

    @property
    def controlled_by_diffusion(self) -> bool:
        return self.row['controlled_by_diffusion'] is True

    @property
    def npc_control_source(self) -> str | None:
        value = self.row.get('npc_control_source')
        return value if isinstance(value, str) and value else None

    @property
    def npc_control_source_generation_idx(self) -> int | None:
        return _optional_int(self.row.get('npc_control_source_generation_idx'))

    @property
    def x_m(self) -> float:
        return _required_float(self.row['x_m'])

    @property
    def y_m(self) -> float:
        return _required_float(self.row['y_m'])

    @property
    def z_m(self) -> float:
        return _required_float(self.row['z_m'])

    @property
    def speed_mps(self) -> float:
        return _required_float(self.row['speed_mps'])

@dataclass(frozen=True, slots=True)
class GeneratedTrajectoryPoint:
    row: CsvRow

    @property
    def generation_idx(self) -> int:
        return _required_int(self.row['generation_idx'])

    @property
    def source_generation_idx(self) -> int | None:
        return _optional_int(self.row['source_generation_idx'])

    @property
    def generation_sim_time_s(self) -> float:
        return _required_float(self.row['generation_sim_time_s'])

    @property
    def target_sim_time_s(self) -> float:
        return _required_float(self.row['target_sim_time_s'])

    @property
    def step_idx(self) -> int:
        return _required_int(self.row['step_idx'])

    @property
    def npc_idx(self) -> int:
        return _required_int(self.row['npc_idx'])

    @property
    def actor_id(self) -> int | None:
        return _optional_int(self.row['actor_id'])

    @property
    def generated_x_m(self) -> float:
        return _required_float(self.row['generated_x_m'])

    @property
    def generated_y_m(self) -> float:
        return _required_float(self.row['generated_y_m'])

    @property
    def generated_speed_mps(self) -> float | None:
        return _optional_float(self.row['generated_speed_mps'])

def _required_float(value: CsvScalar) -> float:
    if value is None:
        raise TypeError('required float field is missing')
    return float(value)

def _required_int(value: CsvScalar) -> int:
    if value is None:
        raise TypeError('required int field is missing')
    return int(value)

def _optional_float(value: CsvScalar) -> float | None:
    return None if value is None else float(value)

def _optional_int(value: CsvScalar) -> int | None:
    return None if value is None else int(value)
