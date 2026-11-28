import math
from bisect import bisect_left
from collections.abc import Mapping
from collections import defaultdict
from pathlib import Path
from simulation.simulation_data_schema import ACTOR_FIELDS, ERROR_FIELDS, GENERATED_FIELDS, SUMMARY_FIELDS, ActorLike, ActorStateRecord, ControlLike, CsvRow, CsvScalar, GeneratedTrajectoryPoint, NpcControlSources, SimulationDataFiles, TrajectoryProvider
from simulation.simulation_data_utils import actor_acceleration, actor_bbox_fields, actor_carla_snapshot, actor_control, controller_dt, error_row, finite, int_metadata, magnitude, max_steer_angle_deg, numeric_metadata, npc_control_source_metadata, speeds, summary_row, trajectory_heading, write_csv, xy_points

def _rotation_deg(rotation: object, name: str) -> float | None:
    try:
        return finite(float(getattr(rotation, name)))
    except (AttributeError, TypeError, ValueError):
        return None

class SimulationDataRecorder:

    def __init__(self, *, scenario_idx: int, npc_controller_type: str, output_dir: Path, match_tolerance_s: float=0.075) -> None:
        self.scenario_idx: int = int(scenario_idx)
        self.npc_controller_type: str = npc_controller_type
        self.output_dir: Path = Path(output_dir)
        self.match_tolerance_s: float = float(match_tolerance_s)
        self._sample_idx: int = 0
        self._generation_idx: int = 0
        self._last_trajectory_signatures: dict[int, tuple[CsvScalar, ...]] = {}
        self._steer_angle_cache: dict[int, float | None] = {}
        self._actor_rows: list[ActorStateRecord] = []
        self._generated_rows: list[GeneratedTrajectoryPoint] = []
        self._actual_rows_by_npc: dict[int, list[ActorStateRecord]] = defaultdict(list)

    def record_actor_states(self, sim_time_s: float, ego: ActorLike, npc_actors: Mapping[int, ActorLike], controlled_idxs: set[int], ego_control: ControlLike | None=None, npc_control_sources: NpcControlSources | None=None) -> None:
        sample_idx = self._sample_idx
        ego_row = self._actor_state_row(sim_time_s, sample_idx, 'ego', None, ego, False, ego_control)
        if ego_row is not None:
            self._actor_rows.append(ego_row)
        for (npc_idx, actor) in sorted(npc_actors.items()):
            (source, source_generation_idx) = npc_control_source_metadata(npc_control_sources, npc_idx)
            row = self._actor_state_row(sim_time_s, sample_idx, 'npc', npc_idx, actor, npc_idx in controlled_idxs, None, source, source_generation_idx)
            if row is None:
                continue
            self._actor_rows.append(row)
            self._actual_rows_by_npc[npc_idx].append(row)
        self._sample_idx += 1

    def capture_generated_trajectories(self, sim_time_s: float, controller: TrajectoryProvider, npc_actors: Mapping[int, ActorLike]) -> bool:
        default_dt = controller_dt(controller)
        rows: list[GeneratedTrajectoryPoint] = []
        for (npc_idx, trajectory) in sorted(controller.get_npcs_vehicles_future_trajs().items()):
            points = xy_points(trajectory.get('waypoints', []))
            target_speeds = speeds(trajectory.get('speeds', []), len(points))
            if not points:
                continue
            source_generation_idx = int_metadata(trajectory, 'generation_idx')
            generation_sim_time_s = numeric_metadata(trajectory, 'generation_sim_time_s')
            if generation_sim_time_s is None:
                generation_sim_time_s = float(sim_time_s)
            step_dt = numeric_metadata(trajectory, 'dt')
            if step_dt is None or step_dt <= 0.0:
                step_dt = default_dt
            start_offset_s = numeric_metadata(trajectory, 'target_start_offset_s')
            if start_offset_s is None:
                start_offset_s = step_dt
            (first_x, first_y) = points[0]
            (last_x, last_y) = points[-1]
            actor = npc_actors.get(npc_idx)
            actor_id = int(actor.id) if actor is not None else None
            signature = (actor_id, source_generation_idx) if source_generation_idx is not None else (actor_id, len(points), round(first_x, 4), round(first_y, 4), round(last_x, 4), round(last_y, 4))
            if self._last_trajectory_signatures.get(npc_idx) == signature:
                continue
            self._last_trajectory_signatures[npc_idx] = signature
            rows.extend(self._generated_rows_for_npc(generation_sim_time_s, step_dt, start_offset_s, source_generation_idx, npc_idx, actor_id, points, target_speeds))
        if not rows:
            return False
        self._generation_idx += 1
        self._generated_rows.extend(rows)
        return True

    def write_outputs(self) -> SimulationDataFiles:
        files = SimulationDataFiles(actor_states_file=f'scenario_{self.scenario_idx}_actor_states.csv', generated_trajectories_file=f'scenario_{self.scenario_idx}_generated_trajectories.csv', trajectory_tracking_error_file=f'scenario_{self.scenario_idx}_trajectory_tracking_error.csv', trajectory_tracking_summary_file=f'scenario_{self.scenario_idx}_trajectory_tracking_summary.csv')
        (error_rows, summary_rows) = self._tracking_outputs()
        write_csv(self.output_dir / files.actor_states_file, ACTOR_FIELDS, [r.row for r in self._actor_rows])
        write_csv(self.output_dir / files.generated_trajectories_file, GENERATED_FIELDS, [r.row for r in self._generated_rows])
        write_csv(self.output_dir / files.trajectory_tracking_error_file, ERROR_FIELDS, error_rows)
        write_csv(self.output_dir / files.trajectory_tracking_summary_file, SUMMARY_FIELDS, summary_rows)
        return files

    def _generated_rows_for_npc(self, generation_sim_time_s: float, dt: float, start_offset_s: float, source_generation_idx: int | None, npc_idx: int, actor_id: int | None, points: list[tuple[float, float]], target_speeds: list[float | None]) -> list[GeneratedTrajectoryPoint]:
        rows: list[GeneratedTrajectoryPoint] = []
        for (step_idx, (x_m, y_m)) in enumerate(points):
            heading_rad = trajectory_heading(points, step_idx)
            speed_mps = target_speeds[step_idx] if step_idx < len(target_speeds) else None
            rows.append(GeneratedTrajectoryPoint({'scenario_idx': self.scenario_idx, 'npc_controller': self.npc_controller_type, 'generation_idx': self._generation_idx + 1, 'source_generation_idx': source_generation_idx, 'generation_sim_time_s': float(generation_sim_time_s), 'target_sim_time_s': float(generation_sim_time_s) + float(start_offset_s) + float(step_idx) * dt, 'npc_idx': int(npc_idx), 'actor_id': actor_id, 'step_idx': int(step_idx), 'generated_x_m': finite(x_m), 'generated_y_m': finite(y_m), 'generated_z_m': None, 'generated_speed_mps': finite(speed_mps), 'generated_heading_rad': finite(heading_rad), 'generated_heading_deg': finite(math.degrees(heading_rad) if heading_rad is not None else None)}))
        return rows

    def _actor_state_row(self, sim_time_s: float, sample_idx: int, role: str, npc_idx: int | None, actor: ActorLike, controlled: bool, control_override: ControlLike | None, npc_control_source: str | None=None, npc_control_source_generation_idx: int | None=None) -> ActorStateRecord | None:
        try:
            loc = actor.get_location()
            vel = actor.get_velocity()
            tf = actor.get_transform()
        except RuntimeError:
            return None
        accel = actor_acceleration(actor)
        control = control_override or actor_control(actor)
        steer_deg = self._steering_angle_deg(actor, control)
        heading_deg = float(tf.rotation.yaw)
        (carla_frame, carla_timestamp) = actor_carla_snapshot(actor)
        return ActorStateRecord({'scenario_idx': self.scenario_idx, 'sample_idx': int(sample_idx), 'sim_time_s': float(sim_time_s), 'role': role, 'npc_idx': npc_idx, 'actor_id': int(actor.id), 'actor_type': actor.type_id, 'x_m': finite(loc.x), 'y_m': finite(loc.y), 'z_m': finite(loc.z), 'speed_mps': finite(magnitude(vel)), 'velocity_x_mps': finite(vel.x), 'velocity_y_mps': finite(vel.y), 'velocity_z_mps': finite(vel.z), 'throttle': finite(control.throttle if control is not None else None), 'brake': finite(control.brake if control is not None else None), 'steer_control': finite(control.steer if control is not None else None), 'steering_angle_deg': finite(steer_deg), 'steering_angle_rad': finite(math.radians(steer_deg) if steer_deg is not None else None), 'acceleration_x_mps2': finite(accel.x if accel is not None else None), 'acceleration_y_mps2': finite(accel.y if accel is not None else None), 'acceleration_z_mps2': finite(accel.z if accel is not None else None), 'acceleration_mps2': finite(magnitude(accel) if accel is not None else None), 'heading_yaw_deg': finite(heading_deg), 'heading_rad': finite(math.radians(heading_deg)), 'roll_deg': _rotation_deg(tf.rotation, 'roll'), 'pitch_deg': _rotation_deg(tf.rotation, 'pitch'), 'carla_frame': carla_frame, 'carla_timestamp': carla_timestamp, **actor_bbox_fields(actor), 'controlled_by_diffusion': controlled, 'npc_control_source': npc_control_source, 'npc_control_source_generation_idx': npc_control_source_generation_idx})

    def _steering_angle_deg(self, actor: ActorLike, control: ControlLike | None) -> float | None:
        if control is None:
            return None
        actor_id = int(actor.id)
        if actor_id not in self._steer_angle_cache:
            self._steer_angle_cache[actor_id] = max_steer_angle_deg(actor)
        max_steer = self._steer_angle_cache[actor_id]
        return None if max_steer is None else float(control.steer) * max_steer

    def _tracking_outputs(self) -> tuple[list[CsvRow], list[CsvRow]]:
        error_rows: list[CsvRow] = []
        groups: dict[tuple[int, int, int | None], list[GeneratedTrajectoryPoint]] = defaultdict(list)
        for generated in self._generated_rows:
            groups[generated.generation_idx, generated.npc_idx, generated.actor_id].append(generated)
        summary_rows: list[CsvRow] = []
        for key in sorted(groups):
            points = sorted(groups[key], key=lambda point: point.step_idx)
            path_points = [(point.generated_x_m, point.generated_y_m) for point in points]
            rows: list[CsvRow] = []
            for point in points:
                actual = self._nearest_actual(point.npc_idx, point.target_sim_time_s, point.actor_id)
                row = error_row(self.scenario_idx, self.npc_controller_type, point, actual, path_points)
                rows.append(row)
                error_rows.append(row)
            summary_rows.append(summary_row(self.scenario_idx, self.npc_controller_type, key, len(points), rows))
        return (error_rows, summary_rows)

    def _nearest_actual(self, npc_idx: int, target_time: float, actor_id: int | None=None) -> ActorStateRecord | None:
        rows = self._actual_rows_by_npc.get(npc_idx, [])
        if actor_id is not None:
            rows = [row for row in rows if row.actor_id == actor_id]
        if not rows:
            return None
        times = [row.sim_time_s for row in rows]
        pos = bisect_left(times, target_time)
        candidates = [idx for idx in (pos - 1, pos) if 0 <= idx < len(rows)]
        best = min(candidates, key=lambda idx: abs(rows[idx].sim_time_s - target_time))
        row = rows[best]
        return row if abs(row.sim_time_s - target_time) <= self.match_tolerance_s else None
