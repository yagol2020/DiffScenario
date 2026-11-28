from __future__ import annotations
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
import argparse
import csv
import inspect
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import carla
import cv2
import numpy as np

from agents.navigation.behavior_agent import BehaviorAgent
from diffscenario._diffscenario_bootstrap import get_phase2_ckpt_dir
from diffscenario._ego_route import remaining_route
from diffscenario._ego_route_coverage import prepare_sampling_route
from integrations.unicarla_runner import ADS_CONFIGS, create_ads_runner_and_ego, get_ads_config, validate_ads_setup
from simulation.carla_keeper import CARLAKeeper
from simulation.collision_attribution import attribute_collision_from_files
from simulation.collision_detector import CollisionDetector
from simulation.interaction_metrics import compute_takeover_metrics
from simulation.scenario_geometry import RouteProgress, actor_footprint, footprint_distance, initial_actor_issues
from simulation.simulation_data_recorder import SimulationDataRecorder

random.seed(2026)

DEFAULT_DIFFSCENARIO_CHECKPOINT_DIR = str(get_phase2_ckpt_dir())
DEFAULT_NPC_CONTROLLER = 'diffscenario_phase2'
PUBLIC_NPC_CONTROLLERS = ('diffscenario_phase2', 'diffscenario_phase1', 'behavior_agent')
DIFFUSION_NPC_CONTROLLER_TYPES = {'diffscenario', 'diffscenario_phase1', 'diffscenario_phase2'}
DEFAULT_NPC_COUNT = 20
DEFAULT_DIFFSCENARIO_CONTROLLED_NPC_COUNT = 4
DEFAULT_TIMEOUT_S = 180.0
SCENARIO_RECORDING_IMAGE_WIDTH = 800
SCENARIO_RECORDING_IMAGE_HEIGHT = 600
SCENARIO_RECORDING_FPS = 20


def _sanitize_output_tag(tag: Optional[str]) -> str:
    if not tag:
        return ''
    return ''.join(ch if ch.isalnum() or ch in {'-', '_'} else '_' for ch in tag)


def _build_run_dir_name(cur_time: str, output_tag: Optional[str]) -> str:
    run_dir_name = f'res-{cur_time}'
    safe_output_tag = _sanitize_output_tag(output_tag)
    if safe_output_tag:
        run_dir_name = f'{run_dir_name}-{safe_output_tag}'
    return run_dir_name


def _seed_scenario(seed: int, *, seed_diffusion: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch_module = None
    if seed_diffusion:
        import torch as torch_module
    else:
        torch_module = sys.modules.get('torch')
    if torch_module is not None:
        torch_module.manual_seed(seed)
        if getattr(torch_module, 'cuda', None) is not None and torch_module.cuda.is_available():
            torch_module.cuda.manual_seed_all(seed)


def _build_npc_controller(
    controller_type: str = DEFAULT_NPC_CONTROLLER,
    diffscenario_checkpoint_dir: Optional[str] = None,
    smoothness_guidance: bool = True,
):
    if controller_type == 'behavior_agent':
        return None
    if controller_type not in DIFFUSION_NPC_CONTROLLER_TYPES:
        raise ValueError(f"--npc_controller must be one of {', '.join(PUBLIC_NPC_CONTROLLERS)}")
    from diffscenario.diffscenario_controller import DiffScenarioController

    variant = 'phase1' if controller_type == 'diffscenario_phase1' else 'phase2'
    ckpt_dir = diffscenario_checkpoint_dir
    if variant == 'phase1' and ckpt_dir == DEFAULT_DIFFSCENARIO_CHECKPOINT_DIR:
        ckpt_dir = None
    return DiffScenarioController(
        num_controlled=DEFAULT_DIFFSCENARIO_CONTROLLED_NPC_COUNT,
        checkpoint_variant=variant,
        checkpoint_dir=ckpt_dir,
        smoothness_guidance=smoothness_guidance,
    )


def _carla_version_for_ads(ads_under_test: str) -> str:
    return get_ads_config(ads_under_test)['carla_version']


def _select_far_destination(carla_keeper: CARLAKeeper, ego_sp, min_distance: float = 100.0):
    spawn_points = list(carla_keeper.get_spawn_points())
    random.shuffle(spawn_points)
    best_dp = None
    best_dist = -1.0
    for dp in spawn_points:
        dist = dp.location.distance(ego_sp.location)
        if dist >= min_distance:
            return dp
        if dist > best_dist:
            best_dist = dist
            best_dp = dp
    return best_dp


def _advance_waypoint(waypoint, distance: float):
    if waypoint is None:
        return None
    candidates = waypoint.next(distance)
    return random.choice(candidates) if candidates else None


def _trace_route_waypoints(carla_map, origin, destination, sampling_resolution: float = 4.0):
    try:
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        try:
            planner = GlobalRoutePlanner(carla_map, sampling_resolution)
        except TypeError:
            from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO
            dao = GlobalRoutePlannerDAO(carla_map, sampling_resolution)
            planner = GlobalRoutePlanner(dao)
            setup = getattr(planner, 'setup', None)
            if callable(setup):
                setup()
        route = planner.trace_route(origin, destination)
        waypoints = [wp for wp, _road_option in route]
        if waypoints:
            return waypoints
    except Exception as exc:
        print(f'Failed to trace ego route, falling back to lane advance: {exc}')
    start_wp = carla_map.get_waypoint(origin, project_to_road=True, lane_type=carla.LaneType.Driving)
    if start_wp is None:
        return []
    waypoints = [start_wp]
    cur_wp = start_wp
    for _ in range(80):
        cur_wp = _advance_waypoint(cur_wp, sampling_resolution)
        if cur_wp is None:
            break
        waypoints.append(cur_wp)
        if cur_wp.transform.location.distance(destination) < 10.0:
            break
    return waypoints


def _global_ego_route(route_waypoints, ego, start_index: int = 0, max_distance: float = 120.0):
    if len(route_waypoints) < 2:
        return (None, start_index)
    try:
        ego_loc = ego.get_location()
    except RuntimeError:
        return (None, start_index)
    points = [[wp.transform.location.x, wp.transform.location.y] for wp in route_waypoints]
    points, start_index = remaining_route(points, [ego_loc.x, ego_loc.y], start_index, max_distance)
    snapshot = ego.get_world().get_snapshot()
    return (
        {
            'points': points,
            'coordinate_frame': 'carla_world',
            'source': 'global_route',
            'timestamp': snapshot.timestamp.elapsed_seconds,
            'frame_id': snapshot.frame,
        },
        start_index,
    )


def _behavior_agent_vehicle_location(behavior_agent):
    vehicle = getattr(behavior_agent, '_vehicle', None) or getattr(behavior_agent, 'vehicle', None)
    if vehicle is None:
        raise AttributeError('BehaviorAgent does not expose its controlled vehicle')
    return vehicle.get_location()


def _set_behavior_agent_destination(behavior_agent, destination_location) -> None:
    set_destination = behavior_agent.set_destination
    start_location = _behavior_agent_vehicle_location(behavior_agent)
    try:
        parameter_names = list(inspect.signature(set_destination).parameters)
    except (TypeError, ValueError):
        parameter_names = []
    if len(parameter_names) >= 2 and parameter_names[0] == 'start_location' and parameter_names[1] == 'end_location':
        set_destination(start_location, destination_location, clean=True)
        return
    if 'start_location' in parameter_names and 'clean_queue' in parameter_names:
        set_destination(destination_location, start_location=start_location, clean_queue=True)
        return
    try:
        set_destination(destination_location)
    except TypeError as exc:
        if 'end_location' not in str(exc):
            raise
        set_destination(start_location, destination_location, clean=True)


def _spawn_random_npc(carla_keeper: CARLAKeeper, npc_idx: int):
    spawn_points = carla_keeper.get_spawn_points()
    npc_sp = random.choice(spawn_points)
    npc_dp = random.choice(spawn_points)
    npc_bp = carla_keeper.get_default_vehicle_blueprints(role_name=f'npc_v_{npc_idx}')
    npc = carla_keeper.carla_world.try_spawn_actor(npc_bp, npc_sp)
    carla_keeper.world_tick()
    if not npc:
        return None
    behavior_agent = BehaviorAgent(npc)
    _set_behavior_agent_destination(behavior_agent, npc_dp.location)
    carla_keeper.world_tick()
    return (npc, behavior_agent, npc_dp)


def _spawn_random_npcs(carla_keeper: CARLAKeeper, target_count: int):
    npc_agents = {}
    actors = []
    npc_idx = 0
    attempts = 0
    max_attempts = target_count * 20
    while len(npc_agents) < target_count and attempts < max_attempts:
        attempts += 1
        spawned = _spawn_random_npc(carla_keeper, npc_idx)
        if spawned is None:
            continue
        npc_agents[npc_idx] = spawned
        actors.append(spawned[0])
        npc_idx += 1
    return (npc_agents, actors)


def _finite_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _collision_lane_route_relation(
    carla_map,
    ego,
    npc_actors_by_idx: dict[int, Any],
    collision_info: dict[str, Any] | None,
    route_waypoints,
    *,
    actor_states_file=None,
    scenario_start_time_s=None,
) -> dict[str, Any]:
    if collision_info is None:
        return {}
    other_actor_id = collision_info.get('other_actor_id')
    other_actor = next((actor for actor in npc_actors_by_idx.values() if int(actor.id) == int(other_actor_id)), None)
    if other_actor is None:
        return {'relation_source': 'actor_not_found'}
    try:
        ego_loc = ego.get_location()
        other_loc = other_actor.get_location()
        relation_time_basis = 'scenario_end'
        relative_time = collision_info.get('simulation_time_s')
        if relative_time is None and scenario_start_time_s is not None:
            relative_time = float(collision_info['timestamp']) - scenario_start_time_s
        if actor_states_file is not None and relative_time is not None:
            states = {}
            with Path(actor_states_file).open(newline='', encoding='utf-8') as state_file:
                for row in csv.DictReader(state_file):
                    if float(row['sim_time_s']) >= float(relative_time) - 1e-7:
                        continue
                    if row['role'] == 'ego':
                        states['ego'] = row
                    elif int(row['actor_id']) == int(other_actor_id):
                        states['other'] = row
            if 'ego' in states and 'other' in states:
                ego_loc, other_loc = [
                    carla.Location(x=float(states[role]['x_m']), y=float(states[role]['y_m']), z=float(states[role]['z_m']))
                    for role in ('ego', 'other')
                ]
                relation_time_basis = 'pre_collision_sample'
        ego_wp = carla_map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        other_wp = carla_map.get_waypoint(other_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
    except (RuntimeError, TypeError, ValueError):
        return {'relation_source': 'carla_map_lookup_failed'}
    if ego_wp is None or other_wp is None:
        return {'relation_source': 'waypoint_missing'}
    route_distance = None
    if route_waypoints:
        route_distance = min(
            (waypoint.transform.location.distance(other_loc) for waypoint in route_waypoints if getattr(waypoint, 'transform', None) is not None),
            default=None,
        )
    return {
        'relation_source': 'carla_waypoint',
        'relation_time_basis': relation_time_basis,
        'same_road': ego_wp.road_id == other_wp.road_id,
        'same_lane': ego_wp.road_id == other_wp.road_id and ego_wp.section_id == other_wp.section_id and ego_wp.lane_id == other_wp.lane_id,
        'ego_road_id': int(ego_wp.road_id),
        'ego_lane_id': int(ego_wp.lane_id),
        'other_road_id': int(other_wp.road_id),
        'other_lane_id': int(other_wp.lane_id),
        's_delta_m': _finite_or_none(float(other_wp.s) - float(ego_wp.s)),
        'other_to_ego_route_min_distance_m': _finite_or_none(route_distance),
    }


def _radial_ttc(ego_loc, ego_vel, npc_loc, npc_vel) -> float:
    rel_x = npc_loc.x - ego_loc.x
    rel_y = npc_loc.y - ego_loc.y
    rel_dist = math.sqrt(rel_x ** 2 + rel_y ** 2)
    if rel_dist < 1e-3:
        return 0.0
    closing_speed = -((npc_vel.x - ego_vel.x) * (rel_x / rel_dist) + (npc_vel.y - ego_vel.y) * (rel_y / rel_dist))
    if closing_speed <= 0.1:
        return float('inf')
    return rel_dist / closing_speed


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def _append_metrics_csv(path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        'scenario_idx', 'seed', 'status', 'town', 'ads_under_test', 'npc_controller', 'smoothness_guidance',
        'simulation_duration_s', 'sample_count', 'collision', 'collision_actor_id', 'collision_actor_type',
        'collision_part', 'collision_impulse', 'collision_attribution', 'ego_response_assessment',
        'collision_attribution_confidence', 'ego_initiated_collision', 'npc_initiated_collision',
        'collision_attribution_uncertain', 'diffusion_attributable_collision', 'collision_after_diffusion_handoff',
        'min_ego_npc_distance_m', 'min_ego_npc_clearance_m', 'min_ttc_s', 'near_miss_2m', 'near_miss_5m',
        'ttc_lt_1s', 'ttc_lt_3s', 'offroad', 'offroad_frame_count', 'offroad_frame_rate', 'max_lane_deviation_m',
        'initial_destination_distance_m', 'final_destination_distance_m', 'route_progress', 'route_completed_m',
        'route_remaining_m', 'ego_travelled_distance_m', 'max_ego_speed_mps', 'mean_ego_speed_mps',
        'controlled_frame_count', 'controlled_actor_steps', 'mean_controlled_npcs', 'npc_generation_count',
        'error', 'video_file', 'ads_video_file', 'metrics_file', 'actor_states_file',
        'generated_trajectories_file', 'trajectory_tracking_error_file', 'trajectory_tracking_summary_file',
        'scenario_start_carla_timestamp', 'initial_state_valid', 'metrics_schema_version',
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    if file_exists:
        with path.open(newline='', encoding='utf-8') as previous:
            fieldnames = next(csv.reader(previous))
    with path.open('a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        if not file_exists:
            writer.writeheader()
        writer.writerow({**row, **row.get('takeover_metrics', {})})


class ScenarioViewRecorder:

    def __init__(
        self,
        *,
        width: int = SCENARIO_RECORDING_IMAGE_WIDTH,
        height: int = SCENARIO_RECORDING_IMAGE_HEIGHT,
        fps: int = SCENARIO_RECORDING_FPS,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.frame_size = (self.width * 2, self.height)
        self.sensors = []
        self.frame_dir: Optional[tempfile.TemporaryDirectory] = None
        self.frame_dirs: dict[str, Path] = {}
        self.frames: dict[str, dict[int, Path]] = {'bev': {}, 'front': {}}
        self.frame_timestamps: dict[int, float] = {}
        self.lock = threading.Lock()
        self.recording_error: Optional[str] = None

    def start(self, ego) -> None:
        self.cleanup()
        self._prepare_storage()
        try:
            bev_camera = self._spawn_camera(
                ego, 'bev', 'scenario_record_bev',
                carla.Transform(carla.Location(x=0.0, y=0.0, z=10.0), carla.Rotation(pitch=-90.0, yaw=0.0)),
            )
            self.sensors.append(bev_camera)
            front_camera = self._spawn_camera(
                ego, 'front', 'scenario_record_front',
                carla.Transform(carla.Location(x=1.8, y=0.0, z=2.0), carla.Rotation(pitch=-8.0, yaw=0.0)),
            )
            self.sensors.append(front_camera)
        except Exception:
            self.cleanup()
            raise

    def stop(self) -> None:
        for sensor in self.sensors:
            try:
                if getattr(sensor, 'is_alive', True):
                    stop = getattr(sensor, 'stop', None)
                    if stop is not None:
                        stop()
                    sensor.destroy()
            except RuntimeError:
                pass
        self.sensors = []

    def cleanup(self) -> None:
        self.stop()
        with self.lock:
            self.frames = {'bev': {}, 'front': {}}
            self.frame_timestamps = {}
            self.frame_dirs = {}
            self.recording_error = None
        if self.frame_dir is not None:
            self.frame_dir.cleanup()
            self.frame_dir = None

    def save_video(self, video_save_path: Path) -> Optional[str]:
        with self.lock:
            bev_frames = dict(self.frames.get('bev', {}))
            front_frames = dict(self.frames.get('front', {}))
            frame_timestamps = dict(self.frame_timestamps)
        paired_frame_ids = sorted(set(bev_frames) & set(front_frames))
        if not paired_frame_ids:
            raise RuntimeError(f'No paired scenario view recording frames to save: {video_save_path}')
        output_path = Path(video_save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps, self.frame_size)
        if not video_writer.isOpened():
            raise RuntimeError(f'Unable to open scenario view video writer: {output_path}')
        written_frames = 0
        frame_rows = []
        try:
            for frame_id in paired_frame_ids:
                bev_frame = self._read_frame(bev_frames[frame_id])
                front_frame = self._read_frame(front_frames[frame_id])
                if bev_frame is None or front_frame is None:
                    continue
                video_writer.write(np.concatenate((bev_frame, front_frame), axis=1))
                frame_rows.append({'video_frame_idx': written_frames, 'carla_frame': frame_id, 'carla_timestamp': frame_timestamps[frame_id]})
                written_frames += 1
        finally:
            video_writer.release()
        if written_frames == 0:
            raise RuntimeError(f'No readable scenario view recording frames to save: {video_save_path}')
        with output_path.with_suffix('.frames.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['video_frame_idx', 'carla_frame', 'carla_timestamp'])
            writer.writeheader()
            writer.writerows(frame_rows)
        print(f'Saved scenario view video: {output_path} ({written_frames} paired frames)')
        return str(output_path)

    def _prepare_storage(self) -> None:
        self.frame_dir = tempfile.TemporaryDirectory(prefix='scenario_views_')
        root = Path(self.frame_dir.name)
        self.frame_dirs = {'bev': root / 'bev', 'front': root / 'front'}
        for frame_dir in self.frame_dirs.values():
            frame_dir.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.frames = {'bev': {}, 'front': {}}
            self.recording_error = None

    def _spawn_camera(self, ego, view_name: str, role_name: str, transform):
        bp = ego.get_world().get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('role_name', role_name)
        bp.set_attribute('image_size_x', str(self.width))
        bp.set_attribute('image_size_y', str(self.height))
        bp.set_attribute('sensor_tick', str(1.0 / max(1, self.fps)))
        camera = ego.get_world().spawn_actor(bp, transform, attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
        camera.listen(lambda image, name=view_name: self._save_image(name, image))
        return camera

    def _save_image(self, view_name: str, image) -> None:
        try:
            frame_dir = self.frame_dirs.get(view_name)
            if frame_dir is None:
                return
            frame_path = frame_dir / f'{int(image.frame):010d}.jpg'
            frame = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
            frame_bgr = np.ascontiguousarray(frame[:, :, :3])
            if not cv2.imwrite(str(frame_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f'Unable to save {view_name} frame: {frame_path}')
            with self.lock:
                self.frames.setdefault(view_name, {})[int(image.frame)] = frame_path
                self.frame_timestamps[int(image.frame)] = float(image.timestamp)
        except Exception as exc:
            with self.lock:
                self.recording_error = f"{view_name} frame {getattr(image, 'frame', 'unknown')}: {exc}"

    def _read_frame(self, frame_path: Path):
        frame = cv2.imread(str(frame_path))
        if frame is None:
            return None
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return frame


class ScenarioMetricsRecorder:

    def __init__(
        self,
        *,
        scenario_idx: int,
        seed: int,
        town: str,
        ads_under_test: str,
        npc_controller_type: str,
        carla_map,
        ego,
        npc_agents: dict,
        ego_destination,
        initial_destination_distance: float,
        route_waypoints=None,
    ):
        self.scenario_idx = scenario_idx
        self.seed = seed
        self.town = town
        self.ads_under_test = ads_under_test
        self.npc_controller_type = npc_controller_type
        self.carla_map = carla_map
        self.ego = ego
        self.npc_agents = npc_agents
        self.ego_destination = ego_destination
        self.initial_destination_distance = initial_destination_distance
        route_points = [[wp.transform.location.x, wp.transform.location.y] for wp in route_waypoints or []]
        location = ego.get_location()
        self.route = RouteProgress(route_points, [location.x, location.y])
        self._recent_progress = deque()
        self._stationary_since = None
        self.stationary_duration_s = 0.0
        self.max_stationary_duration_s = 0.0
        self._unexplained_stationary_since = None
        self.unexplained_stationary_duration_s = 0.0
        self.traffic_light_state = None
        self.waiting_for_traffic_light = False
        self.traffic_light_wait_frame_count = 0
        self.sample_count = 0
        self.last_sim_time = 0.0
        self.min_ego_npc_distance = float('inf')
        self.min_ego_npc_clearance = float('inf')
        self.clearance_sample_count = 0
        self.min_ttc = float('inf')
        self.near_miss_2m = False
        self.near_miss_5m = False
        self.ttc_lt_1s = False
        self.ttc_lt_3s = False
        self.offroad_frame_count = 0
        self.max_lane_deviation = 0.0
        self.max_ego_speed = 0.0
        self.ego_speed_sum = 0.0
        self.max_ego_brake = 0.0
        self.ego_brake_sum = 0.0
        self.ego_brake_frame_count = 0
        self.hard_brake_frame_count = 0
        self.max_ego_deceleration = 0.0
        self.hard_deceleration_frame_count = 0
        self.ego_stationary_frame_count = 0
        self._last_ego_speed: Optional[float] = None
        self._last_record_time: Optional[float] = None
        self.controlled_frame_count = 0
        self.controlled_actor_steps = 0

    def record(self, sim_time: float, controlled_idxs: set[int], ego_control=None) -> None:
        try:
            ego_loc = self.ego.get_location()
            ego_vel = self.ego.get_velocity()
            ego_speed = math.sqrt(ego_vel.x ** 2 + ego_vel.y ** 2)
        except RuntimeError:
            return
        self.sample_count += 1
        self.last_sim_time = max(self.last_sim_time, float(sim_time))
        self.max_ego_speed = max(self.max_ego_speed, ego_speed)
        self.ego_speed_sum += ego_speed
        self._record_ego_response(float(sim_time), ego_speed, ego_control)
        self.traffic_light_state = None
        try:
            if self.ego.is_at_traffic_light():
                self.traffic_light_state = str(self.ego.get_traffic_light_state()).split('.')[-1]
        except (AttributeError, RuntimeError):
            pass
        self.waiting_for_traffic_light = ego_speed < 0.2 and self.traffic_light_state in {'Red', 'Yellow'}
        if self.waiting_for_traffic_light:
            self.traffic_light_wait_frame_count += 1
        if ego_speed < 0.2 and not self.waiting_for_traffic_light:
            if self._unexplained_stationary_since is None:
                self._unexplained_stationary_since = float(sim_time)
            self.unexplained_stationary_duration_s = float(sim_time) - self._unexplained_stationary_since
        else:
            self._unexplained_stationary_since = None
            self.unexplained_stationary_duration_s = 0.0
        self.route.update([ego_loc.x, ego_loc.y])
        self._recent_progress.append((float(sim_time), self.route.completed_m))
        while len(self._recent_progress) > 1 and self._recent_progress[1][0] <= sim_time - 20.0:
            self._recent_progress.popleft()
        if controlled_idxs:
            self.controlled_frame_count += 1
            self.controlled_actor_steps += len(controlled_idxs)
        self._update_offroad_metrics(ego_loc)
        ego_shape = actor_footprint(self.ego)
        for npc, _npc_agent, _npc_dp in self.npc_agents.values():
            try:
                npc_loc = npc.get_location()
                npc_vel = npc.get_velocity()
            except RuntimeError:
                continue
            self.min_ego_npc_distance = min(self.min_ego_npc_distance, ego_loc.distance(npc_loc))
            npc_shape = actor_footprint(npc)
            if ego_shape is not None and npc_shape is not None:
                clearance = footprint_distance(ego_shape, npc_shape)
                self.clearance_sample_count += 1
                self.min_ego_npc_clearance = min(self.min_ego_npc_clearance, clearance)
                self.near_miss_2m = self.near_miss_2m or clearance < 2.0
                self.near_miss_5m = self.near_miss_5m or clearance < 5.0
            ttc = _radial_ttc(ego_loc, ego_vel, npc_loc, npc_vel)
            if math.isfinite(ttc):
                self.min_ttc = min(self.min_ttc, ttc)
                self.ttc_lt_1s = self.ttc_lt_1s or ttc < 1.0
                self.ttc_lt_3s = self.ttc_lt_3s or ttc < 3.0

    def _record_ego_response(self, sim_time: float, ego_speed: float, ego_control) -> None:
        if ego_control is not None:
            brake = float(getattr(ego_control, 'brake', 0.0) or 0.0)
        else:
            try:
                brake = float(getattr(self.ego.get_control(), 'brake', 0.0) or 0.0)
            except RuntimeError:
                brake = 0.0
        self.max_ego_brake = max(self.max_ego_brake, brake)
        self.ego_brake_sum += brake
        if brake >= 0.05:
            self.ego_brake_frame_count += 1
        if brake >= 0.5:
            self.hard_brake_frame_count += 1
        if self._last_ego_speed is not None and self._last_record_time is not None:
            dt = sim_time - self._last_record_time
            if dt > 1e-6:
                decel = max(0.0, -(ego_speed - self._last_ego_speed) / dt)
                self.max_ego_deceleration = max(self.max_ego_deceleration, decel)
                if decel >= 2.0:
                    self.hard_deceleration_frame_count += 1
        self._last_ego_speed = ego_speed
        self._last_record_time = sim_time
        if ego_speed < 0.2:
            self.ego_stationary_frame_count += 1
            if self._stationary_since is None:
                self._stationary_since = sim_time
            self.stationary_duration_s = max(0.0, sim_time - self._stationary_since)
            self.max_stationary_duration_s = max(self.max_stationary_duration_s, self.stationary_duration_s)
        else:
            self._stationary_since = None
            self.stationary_duration_s = 0.0

    def _update_offroad_metrics(self, ego_loc) -> None:
        try:
            on_road = self.carla_map.get_waypoint(ego_loc, project_to_road=False, lane_type=carla.LaneType.Driving)
            projected = self.carla_map.get_waypoint(ego_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        except RuntimeError:
            return
        if on_road is None:
            self.offroad_frame_count += 1
        if projected is not None:
            self.max_lane_deviation = max(self.max_lane_deviation, ego_loc.distance(projected.transform.location))

    def summary(
        self,
        *,
        status: str,
        collision_info: Optional[dict[str, Any]],
        error: Optional[str],
        video_file: Optional[str],
        metrics_file: str,
    ) -> dict[str, Any]:
        try:
            final_distance = self.ego.get_location().distance(self.ego_destination.location)
        except RuntimeError:
            final_distance = float('inf')
        destination_distance_progress = (
            (self.initial_destination_distance - final_distance) / self.initial_destination_distance
            if self.initial_destination_distance > 1e-6 and math.isfinite(final_distance)
            else None
        )
        route_progress = self.route.fraction
        recent_progress_m = self.route.completed_m - self._recent_progress[0][1] if self._recent_progress else None
        collision = status == 'collision' or collision_info is not None
        mean_ego_speed = self.ego_speed_sum / self.sample_count if self.sample_count else None
        mean_ego_brake = self.ego_brake_sum / self.sample_count if self.sample_count else None
        offroad_frame_rate = self.offroad_frame_count / self.sample_count if self.sample_count else None
        mean_controlled_npcs = self.controlled_actor_steps / self.sample_count if self.sample_count else 0.0
        return {
            'scenario_idx': self.scenario_idx,
            'seed': self.seed,
            'status': status,
            'town': self.town,
            'ads_under_test': self.ads_under_test,
            'npc_controller': self.npc_controller_type,
            'simulation_duration_s': _finite_or_none(self.last_sim_time),
            'sample_count': self.sample_count,
            'collision': collision,
            'collision_actor_id': collision_info.get('other_actor_id') if collision_info else None,
            'collision_actor_type': collision_info.get('other_actor_type') if collision_info else None,
            'collision_part': collision_info.get('collision_part') if collision_info else None,
            'collision_impulse': collision_info.get('normal_impulse') if collision_info else None,
            'collision_info': collision_info,
            'min_ego_npc_distance_m': _finite_or_none(self.min_ego_npc_distance),
            'min_ego_npc_clearance_m': _finite_or_none(self.min_ego_npc_clearance),
            'clearance_sample_count': self.clearance_sample_count,
            'min_ttc_s': _finite_or_none(self.min_ttc),
            'near_miss_2m': self.near_miss_2m,
            'near_miss_5m': self.near_miss_5m,
            'ttc_lt_1s': self.ttc_lt_1s,
            'ttc_lt_3s': self.ttc_lt_3s,
            'offroad': self.offroad_frame_count > 0,
            'offroad_frame_count': self.offroad_frame_count,
            'offroad_frame_rate': _finite_or_none(offroad_frame_rate),
            'max_lane_deviation_m': _finite_or_none(self.max_lane_deviation),
            'initial_destination_distance_m': _finite_or_none(self.initial_destination_distance),
            'final_destination_distance_m': _finite_or_none(final_distance),
            'route_progress': _finite_or_none(route_progress),
            'route_completed_m': _finite_or_none(self.route.completed_m),
            'route_remaining_m': _finite_or_none(self.route.remaining_m),
            'ego_travelled_distance_m': _finite_or_none(self.route.travelled_m),
            'destination_distance_progress': _finite_or_none(destination_distance_progress),
            'max_ego_speed_mps': _finite_or_none(self.max_ego_speed),
            'mean_ego_speed_mps': _finite_or_none(mean_ego_speed),
            'max_ego_brake': _finite_or_none(self.max_ego_brake),
            'mean_ego_brake': _finite_or_none(mean_ego_brake),
            'max_ego_deceleration_mps2': _finite_or_none(self.max_ego_deceleration),
            'ego_stationary_duration_s': self.stationary_duration_s,
            'ego_max_stationary_duration_s': self.max_stationary_duration_s,
            'ego_recent_route_progress_m': _finite_or_none(recent_progress_m),
            'ego_unexplained_stationary_duration_s': self.unexplained_stationary_duration_s,
            'ego_deadlock_like': (
                not collision
                and status != 'destination_reached'
                and self.unexplained_stationary_duration_s >= 20.0
                and recent_progress_m is not None
                and recent_progress_m < 1.0
            ),
            'controlled_frame_count': self.controlled_frame_count,
            'controlled_actor_steps': self.controlled_actor_steps,
            'mean_controlled_npcs': _finite_or_none(mean_controlled_npcs),
            'error': error,
            'video_file': video_file,
            'metrics_file': metrics_file,
        }


def _scenario_status(
    *,
    reached_destination: bool,
    collision_happened: bool,
    error_text: Optional[str],
    cur_sim_time: float,
    timeout_s: float,
) -> str:
    if error_text:
        return 'error'
    if collision_happened:
        return 'collision'
    if reached_destination:
        return 'destination_reached'
    if cur_sim_time >= timeout_s:
        return 'timeout'
    return 'stopped'


def _settle_scenario_actors(carla_keeper, actors):
    for actor in actors:
        actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
    stable_ticks = 0
    issues = []
    for tick in range(30):
        carla_keeper.world_tick()
        issues = [{'actor_id': actor.id, 'issues': reasons} for actor in actors if (reasons := initial_actor_issues(actor))]
        stable_ticks = stable_ticks + 1 if not issues else 0
        if tick >= 14 and stable_ticks >= 3:
            break
    for actor in actors:
        actor.apply_control(carla.VehicleControl(brake=1.0))
    return issues


def _validate_initial_actors(actors):
    issues = [{'actor_id': actor.id, 'issues': reasons} for actor in actors if (reasons := initial_actor_issues(actor))]
    shapes = [(actor.id, actor_footprint(actor)) for actor in actors]
    for i, (actor_id, shape) in enumerate(shapes):
        if shape is None:
            continue
        for other_id, other_shape in shapes[i + 1:]:
            if other_shape is not None and footprint_distance(shape, other_shape) <= 1e-6:
                issues.append({'actor_id': actor_id, 'other_actor_id': other_id, 'issues': ['overlapping_vehicles']})
    return issues


def run_one_scenario(
    idx: int,
    carla_keeper: CARLAKeeper,
    ads_under_test: str,
    output_dir_path: Path,
    npc_controller=None,
    npc_controller_type: str = DEFAULT_NPC_CONTROLLER,
    seed: int = 2026,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    smoothness_guidance: bool = True,
    save_video: bool = True,
    save_collision_video_only: bool = False,
    diffscenario_global_route_fallback: bool = True,
):
    if npc_controller is None and npc_controller_type != 'behavior_agent':
        npc_controller = _build_npc_controller(npc_controller_type, smoothness_guidance=smoothness_guidance)
    _seed_scenario(seed, seed_diffusion=npc_controller_type in DIFFUSION_NPC_CONTROLLER_TYPES)

    reached_destination = False
    scenario_error_text = None
    cur_sim_time = 0.0
    last_progress_log_time = -1.0
    should_be_destroy_actors = []
    ego_route_waypoints = []
    ego_route_progress = 0
    last_route_status = None
    initial_state_issues = []
    initial_state_valid = False
    start_sim_time = None

    ego_sp = random.choice(carla_keeper.get_spawn_points())
    ads_runner, ego, ego_sp = create_ads_runner_and_ego(carla_keeper, ads_under_test, ego_sp)
    ego_dp = _select_far_destination(carla_keeper, ego_sp)
    should_be_destroy_actors.append(ego)
    carla_keeper.world_tick()
    if ego_dp is not None:
        ego_route_waypoints = _trace_route_waypoints(carla_keeper.carla_world.get_map(), ego_sp.location, ego_dp.location)

    npc_agents, npc_actors = _spawn_random_npcs(carla_keeper, target_count=DEFAULT_NPC_COUNT)
    should_be_destroy_actors.extend(npc_actors)
    npc_actors_by_idx = {npc_idx: npc_tuple[0] for npc_idx, npc_tuple in npc_agents.items()}

    if npc_controller is not None:
        npc_controller.load_npcs(npc_agents)
        if hasattr(npc_controller, 'set_map'):
            npc_controller.set_map(carla_keeper.carla_world.get_map(), map_name=carla_keeper.town_name)
        npc_controller.reset()
        if hasattr(npc_controller, 'set_audit_context'):
            npc_controller.set_audit_context(output_dir_path, idx)

    collision_detector = CollisionDetector(
        carla_keeper,
        ego,
        npc_actors=npc_actors_by_idx if npc_controller is not None else None,
    )
    carla_keeper.world_tick()
    initial_destination_distance = ego.get_location().distance(ego_dp.location)
    recorder = ScenarioMetricsRecorder(
        scenario_idx=idx,
        seed=seed,
        town=carla_keeper.town_name,
        ads_under_test=ads_under_test,
        npc_controller_type=npc_controller_type,
        carla_map=carla_keeper.carla_world.get_map(),
        ego=ego,
        npc_agents=npc_agents,
        ego_destination=ego_dp,
        initial_destination_distance=initial_destination_distance,
        route_waypoints=ego_route_waypoints,
    )
    data_recorder = SimulationDataRecorder(scenario_idx=idx, npc_controller_type=npc_controller_type, output_dir=output_dir_path)
    scenario_view_recorder = ScenarioViewRecorder()

    try:
        initial_state_issues = _settle_scenario_actors(carla_keeper, [ego, *npc_actors])
        if initial_state_issues:
            raise RuntimeError(f'Invalid initial vehicle state: {initial_state_issues}')
        ads_runner.initialize(ego, ego_sp, ego_dp)
        if save_video:
            scenario_view_recorder.start(ego)
        carla_keeper.world_tick()
        start_sim_time = carla_keeper.get_timestamp().elapsed_seconds
        collision_detector.set_scenario_start_time(start_sim_time)
        initial_state_issues = _validate_initial_actors([ego, *npc_actors])
        if initial_state_issues or collision_detector.is_collided:
            if collision_detector.is_collided:
                initial_state_issues.append({'issues': ['contact_before_scenario_start']})
            raise RuntimeError(f'Invalid initial scene: {initial_state_issues}, contact={collision_detector.is_collided}')
        initial_state_valid = True

        cur_sim_time = carla_keeper.get_timestamp().elapsed_seconds - start_sim_time
        recorder.record(cur_sim_time, set())
        data_recorder.record_actor_states(
            cur_sim_time, ego, npc_actors_by_idx, set(),
            npc_control_sources={n_idx: {'source': 'settling'} for n_idx in npc_agents},
        )
        controlled_idxs: set[int] = set()

        while cur_sim_time < timeout_s and not collision_detector.collision_occurred():
            cur_sim_time = carla_keeper.get_timestamp().elapsed_seconds - start_sim_time
            dist_to_destination = ego.get_location().distance(ego_dp.location)
            cur_velocity = ego.get_velocity()
            cur_speed = math.sqrt(cur_velocity.x ** 2 + cur_velocity.y ** 2)
            if dist_to_destination < (18.0 if ads_under_test == 'autoware' and cur_speed < 0.25 else 10.0):
                print('Destination reached!')
                reached_destination = True
                break
            if cur_sim_time - last_progress_log_time >= 1.0:
                print(f'{cur_sim_time:.2f}s: dist_to_dest={dist_to_destination:.2f}m speed={cur_speed:.2f}m/s')
                last_progress_log_time = cur_sim_time

            ads_runner.process_each_step()
            control = ads_runner.run_control()
            if not ads_runner.inside_control_flag:
                ego.apply_control(control)

            previous_controlled_idxs = controlled_idxs
            controlled_idxs = set()
            if npc_controller is not None:
                ego_route = ads_runner.get_ego_route()
                route_status = ads_runner.ego_route_status
                global_route = None
                coverage_fallback_allowed = ego_route is None or (
                    ego_route.get('source') in ('interfuser.pred_waypoints', 'autoware.trajectory')
                    and float(getattr(control, 'brake', 0.0)) < 0.05
                )
                if diffscenario_global_route_fallback and coverage_fallback_allowed:
                    global_route, ego_route_progress = _global_ego_route(ego_route_waypoints, ego, ego_route_progress)
                    if global_route is not None and route_status != 'ok':
                        global_route['fallback_reason'] = route_status
                future_steps = getattr(npc_controller, 'future_steps', 80)
                trajectory_dt = getattr(npc_controller, 'dt', 0.1)
                horizon_s = float(future_steps) * float(trajectory_dt)
                location = ego.get_location()
                ego_route = prepare_sampling_route(
                    ego_route,
                    global_route if diffscenario_global_route_fallback and coverage_fallback_allowed else None,
                    [location.x, location.y],
                    cur_speed,
                    horizon_s,
                    ads_status=route_status,
                )
                if ego_route is not None:
                    route_status = ego_route['route_status']
                route_source = ego_route.get('source', 'unknown') if ego_route is not None else 'constant_velocity'
                if (route_source, route_status) != last_route_status:
                    print(f'[DiffScenario] ego route: {route_source} (ADS: {route_status})')
                    last_route_status = (route_source, route_status)
                controlled_idxs = npc_controller.update(
                    ego,
                    ego_route=ego_route,
                    ego_route_status=route_status,
                    allow_generation=True,
                    npc_vehicle_collisions=collision_detector.pop_npc_vehicle_collisions(),
                )
                data_recorder.capture_generated_trajectories(cur_sim_time, npc_controller, npc_actors_by_idx)

            sources = {}
            for npc_idx in list(npc_agents.keys()):
                npc, npc_agent, npc_dp = npc_agents[npc_idx]
                if npc_idx in controlled_idxs:
                    try:
                        ctrl_cmd = npc_controller.control_one_step(npc_idx)
                        npc.apply_control(ctrl_cmd)
                    except Exception as ds_err:
                        print(f'NPC {npc_idx} PID controller failed, falling back to BehaviorAgent: {ds_err}')
                        controlled_idxs.discard(npc_idx)
                    else:
                        cache = npc_controller.get_npcs_vehicles_future_trajs().get(npc_idx, {})
                        sources[npc_idx] = {'source': 'diffusion' if cache else 'unknown', 'generation_idx': cache.get('generation_idx')}
                        continue

                reset_flag = False
                if npc.get_location().distance(npc_dp.location) < 20.0:
                    reset_flag = True
                else:
                    try:
                        if npc_idx in previous_controlled_idxs:
                            _set_behavior_agent_destination(npc_agent, npc_dp.location)
                        npc_control = npc_agent.run_step()
                        npc.apply_control(npc_control)
                        sources[npc_idx] = {'source': 'behavior_agent'}
                    except Exception:
                        reset_flag = True
                if reset_flag:
                    new_dp = random.choice(carla_keeper.get_spawn_points())
                    _set_behavior_agent_destination(npc_agent, new_dp.location)
                    npc_agents[npc_idx] = (npc, npc_agent, new_dp)
                    sources[npc_idx] = {'source': 'retained_control'}

            carla_keeper.world_tick()
            cur_sim_time = carla_keeper.get_timestamp().elapsed_seconds - start_sim_time
            recorder.record(cur_sim_time, controlled_idxs, ego_control=control)
            data_recorder.record_actor_states(
                cur_sim_time, ego, npc_actors_by_idx, controlled_idxs,
                ego_control=control, npc_control_sources=sources,
            )
    except Exception as e:
        scenario_error_text = repr(e)
        print(f'An error occurred: {e}')
        traceback.print_exc()
        raise
    finally:
        collision_info = collision_detector.get_collision_info_dict()
        collision_happened = collision_info is not None or getattr(collision_detector, 'is_collided', False)
        status = _scenario_status(
            reached_destination=reached_destination,
            collision_happened=collision_happened,
            error_text=scenario_error_text,
            cur_sim_time=cur_sim_time,
            timeout_s=timeout_s,
        )
        should_save_video = save_video and (collision_happened or not save_collision_video_only)
        video_prefix = 'collision_scenario' if collision_happened else 'scenario'
        video_name = f'{video_prefix}_{idx}.mp4' if should_save_video else ''
        ads_video_name = f'{video_prefix}_{idx}_{ads_under_test}.mp4' if should_save_video else ''
        video_error_text = None
        ads_video_error_text = None
        try:
            scenario_view_recorder.stop()
            if should_save_video:
                try:
                    scenario_view_recorder.save_video(output_dir_path / video_name)
                except Exception as video_error:
                    video_error_text = repr(video_error)
                    video_name = ''
                if ads_video_name:
                    try:
                        ads_runner.save_video(output_dir_path / ads_video_name)
                    except Exception as video_error:
                        ads_video_error_text = repr(video_error)
                        ads_video_name = ''
        finally:
            try:
                scenario_view_recorder.cleanup()
            finally:
                ads_runner.cleanup()

        metrics_name = f'scenario_{idx}_metrics.json'
        data_files = data_recorder.write_outputs()
        audit_metrics = npc_controller.scenario_audit_metrics() if npc_controller is not None and hasattr(npc_controller, 'scenario_audit_metrics') else {}
        actor_file = output_dir_path / data_files.actor_states_file
        audit_metrics['takeover_metrics'] = compute_takeover_metrics(actor_file)

        attribution_fields = {}
        if collision_info is not None:
            attribution = attribute_collision_from_files(
                collision_info=collision_info,
                actor_states_file=actor_file,
                generated_trajectories_file=output_dir_path / data_files.generated_trajectories_file,
                trajectory_tracking_error_file=output_dir_path / data_files.trajectory_tracking_error_file,
                audit_records=audit_metrics.get('npc_trajectory_audit', []),
                lane_route_relation=_collision_lane_route_relation(
                    carla_keeper.carla_world.get_map(),
                    ego,
                    npc_actors_by_idx,
                    collision_info,
                    ego_route_waypoints,
                    actor_states_file=actor_file,
                    scenario_start_time_s=start_sim_time,
                ),
                scenario_start_time_s=start_sim_time,
            )
            if attribution is not None:
                attribution_fields = attribution.to_metrics_fields()
                collision_info['attribution'] = attribution.label
                collision_info['attribution_confidence'] = attribution.confidence
                collision_info['attribution_evidence'] = attribution.evidence

        metrics_summary = recorder.summary(
            status=status,
            collision_info=collision_info,
            error=scenario_error_text,
            video_file=video_name,
            metrics_file=metrics_name,
        )
        metrics_summary['smoothness_guidance'] = smoothness_guidance
        metrics_summary['bev_front_video_file'] = video_name
        metrics_summary['ads_video_file'] = ads_video_name
        metrics_summary['scenario_start_carla_timestamp'] = start_sim_time
        metrics_summary['initial_state_valid'] = initial_state_valid
        metrics_summary['initial_state_issues'] = initial_state_issues
        metrics_summary['metrics_schema_version'] = 2
        if ads_under_test == 'autoware':
            metrics_summary['autoware_control_frames'] = ads_runner.autoware_control_frames
        if video_error_text is not None:
            metrics_summary['video_error'] = video_error_text
        if ads_video_error_text is not None:
            metrics_summary['ads_video_error'] = ads_video_error_text
        metrics_summary.update(audit_metrics)
        metrics_summary.update(data_files.to_metrics_fields())
        metrics_summary.update(attribution_fields)
        if collision_info is None:
            metrics_summary['ego_response_assessment'] = 'no_collision' if not scenario_error_text else 'insufficient_evidence'
        elif metrics_summary.get('collision_actor_type') and not metrics_summary['collision_actor_type'].startswith('vehicle.'):
            metrics_summary['ego_response_assessment'] = 'non_vehicle_contact'

        _write_json(output_dir_path / metrics_name, metrics_summary)
        _append_metrics_csv(output_dir_path / 'scenario_metrics.csv', metrics_summary)
        if collision_happened and collision_info is not None:
            with open(output_dir_path / f'collision_scenario_{idx}.json', 'w', encoding='utf-8') as f:
                json.dump(collision_info, f, ensure_ascii=False, indent=2)
        if npc_controller is not None and hasattr(npc_controller, 'audit_summary'):
            print(npc_controller.audit_summary())

        try:
            carla_keeper.carla_client.set_timeout(3.0)
            collision_detector.destroy()
            if not scenario_error_text or 'Invalid initial' in scenario_error_text:
                carla_keeper.carla_client.apply_batch_sync([carla.command.DestroyActor(n.id) for n in should_be_destroy_actors])
                carla_keeper.world_tick()
        except Exception as cleanup_exc:
            print(f'Skipped CARLA actor cleanup: {cleanup_exc}')
        finally:
            try:
                carla_keeper.carla_client.set_timeout(60.0)
            except Exception:
                pass
        print('Scenario finished and cleaned up.')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Run DiffScenario closed-loop simulation testing in CARLA.')
    parser.add_argument('--ads_under_test', '--ads', dest='ads_under_test', choices=list(ADS_CONFIGS), default='interfuser', help='ADS under test (default: interfuser)')
    parser.add_argument('--npc_controller', choices=list(PUBLIC_NPC_CONTROLLERS), default=DEFAULT_NPC_CONTROLLER, help='NPC controller: diffscenario_phase2 (default), diffscenario_phase1, or behavior_agent')
    parser.add_argument('--town_name', '--town', dest='town_name', default='Town01', help='CARLA map name (default: Town01)')
    parser.add_argument('--num_scenario', '--num_scenarios', dest='num_scenario', type=int, default=2, help='Target number of completed scenarios (default: 2)')
    parser.add_argument('--timeout_s', '--duration', dest='timeout_s', type=float, default=DEFAULT_TIMEOUT_S, help='Per-scenario simulation timeout in seconds (default: 180.0)')
    parser.add_argument('--seed', type=int, default=2026, help='Random seed (default: 2026)')
    parser.add_argument('--disable_smoothness', action='store_true', help='Disable smoothness guidance during DDIM sampling (RQ3 ablation: Stage 2 w/o Smooth.).')
    parser.add_argument('--carla_port', type=int, default=2000, help='CARLA TCP port (default: 2000)')
    parser.add_argument('--diffscenario_checkpoint_dir', default=None, help='Optional DiffScenario diffusion checkpoint directory override.')
    parser.add_argument('--output_root', default='/path/to/carla_outputs', help='Root directory for simulation outputs (default: /path/to/carla_outputs)')
    parser.add_argument('--output_tag', default=None, help='Optional suffix for the output run folder.')
    parser.add_argument('--no_video', action='store_true', help='Disable video recording and write metrics only.')
    parser.add_argument('--save_collision_video_only', action='store_true', help='Only save videos for collision scenarios.')
    parser.add_argument('--preventive_restart_interval', type=int, default=0, help='Restart CARLA every N completed scenarios (0 disables).')
    parser.add_argument('--isolate_scenarios', action='store_true', help='Run each scenario in a fresh worker subprocess.')
    parser.add_argument('--no_isolate_scenarios', action='store_true', help='Disable default subprocess isolation for Autoware.')
    parser.add_argument('--max_subprocess_attempts', type=int, default=0, help='Maximum total worker attempts in isolated mode (0 = num_scenario * 3).')
    parser.add_argument('--disable_diffscenario_global_route_fallback', action='store_true', help='Disable CARLA global-route conditioning fallback.')
    parser.add_argument('--_subprocess_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--_run_dir_name', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--_scenario_index_offset', type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(
    ads_under_test: str = 'interfuser',
    npc_controller_type: str = DEFAULT_NPC_CONTROLLER,
    town_name: str = 'Town01',
    num_scenario: int = 2,
    seed: int = 2026,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    smoothness_guidance: bool = True,
    save_video: bool = True,
    save_collision_video_only: bool = False,
    preventive_restart_interval: int = 0,
    diffscenario_checkpoint_dir: Optional[str] = None,
    diffscenario_global_route_fallback: bool = True,
    output_tag: Optional[str] = None,
    output_root: str = '/path/to/carla_outputs',
    carla_port: int = 2000,
    run_dir_name: Optional[str] = None,
    scenario_index_offset: int = 0,
    abort_on_scenario_failure: bool = False,
):
    validate_ads_setup(ads_under_test, town_name, carla_port)
    random.seed(seed)
    cur_time = datetime.now().strftime('%m%d-%H%M%S')
    req_carla_version = _carla_version_for_ads(ads_under_test)
    npc_controller = _build_npc_controller(
        npc_controller_type,
        diffscenario_checkpoint_dir=diffscenario_checkpoint_dir,
        smoothness_guidance=smoothness_guidance,
    )
    carla_keeper = CARLAKeeper(1 / 20, req_carla_version, carla_port=carla_port)
    successes = 0
    try:
        carla_keeper.change_map(town_name)
        if run_dir_name is None:
            run_dir_name = _build_run_dir_name(cur_time, output_tag)
        output_dir_path = Path(output_root) / town_name / ads_under_test / npc_controller_type / run_dir_name
        output_dir_path.mkdir(parents=True, exist_ok=True)
        target_success = int(num_scenario)
        max_attempts = target_success * 3
        attempt = 0
        last_restart_at = 0
        while successes < target_success and attempt < max_attempts:
            attempt += 1
            if preventive_restart_interval > 0 and successes > 0 and (successes - last_restart_at >= preventive_restart_interval):
                carla_keeper.safe_cleanup()
                carla_keeper = CARLAKeeper.rebuild(1 / 20, req_carla_version, town_name, carla_port=carla_port)
                if carla_keeper is None:
                    break
                last_restart_at = successes
            try:
                scenario_seed = seed + attempt - 1
                run_one_scenario(
                    scenario_index_offset + successes,
                    carla_keeper,
                    ads_under_test,
                    output_dir_path,
                    npc_controller=npc_controller,
                    npc_controller_type=npc_controller_type,
                    seed=scenario_seed,
                    timeout_s=timeout_s,
                    smoothness_guidance=smoothness_guidance,
                    save_video=save_video,
                    save_collision_video_only=save_collision_video_only,
                    diffscenario_global_route_fallback=diffscenario_global_route_fallback,
                )
            except Exception as scenario_error:
                if 'Invalid initial' in str(scenario_error):
                    _remove_failed_worker_outputs(output_dir_path, scenario_index_offset + successes)
                    print(f'[{town_name}] {scenario_error}; retrying in-place ({successes}/{target_success} done).')
                    continue
                print(f'[{town_name}] scenario attempt {attempt} failed: {scenario_error}')
                traceback.print_exc()
                if abort_on_scenario_failure:
                    return False
                carla_keeper.safe_cleanup()
                carla_keeper = CARLAKeeper.rebuild(1 / 20, req_carla_version, town_name, carla_port=carla_port)
                if carla_keeper is None:
                    break
                last_restart_at = successes
                continue
            successes += 1
            print(f'[{town_name}] completed scenario {successes}/{target_success} (after {attempt} attempt(s)).')
    finally:
        if carla_keeper is not None:
            carla_keeper.safe_cleanup()
    return successes >= target_success


def _should_use_subprocess_supervisor(args) -> bool:
    if args._subprocess_worker or args.no_isolate_scenarios:
        return False
    if args.isolate_scenarios:
        return True
    return args.ads_under_test == 'autoware' and args.num_scenario > 1


def _append_optional_arg(command: list[str], flag: str, value) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def _build_worker_command(args, run_dir_name: str, scenario_index: int, scenario_seed: int) -> list[str]:
    command = [
        sys.executable, str(Path(__file__).resolve()),
        '--ads_under_test', args.ads_under_test,
        '--npc_controller', args.npc_controller,
        '--town_name', args.town_name,
        '--num_scenario', '1',
        '--seed', str(scenario_seed),
        '--timeout_s', str(args.timeout_s),
        '--preventive_restart_interval', '0',
        '--output_root', str(args.output_root),
        '--carla_port', str(args.carla_port),
        '--_subprocess_worker',
        '--_run_dir_name', run_dir_name,
        '--_scenario_index_offset', str(scenario_index),
    ]
    _append_optional_arg(command, '--output_tag', args.output_tag)
    _append_optional_arg(command, '--diffscenario_checkpoint_dir', args.diffscenario_checkpoint_dir)
    if args.disable_smoothness:
        command.append('--disable_smoothness')
    if args.no_video:
        command.append('--no_video')
    if args.save_collision_video_only:
        command.append('--save_collision_video_only')
    if args.disable_diffscenario_global_route_fallback:
        command.append('--disable_diffscenario_global_route_fallback')
    return command


def _remove_metrics_rows_for_scenario(metrics_path: Path, scenario_index: int) -> None:
    if not metrics_path.exists():
        return
    with open(metrics_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [row for row in reader if row.get('scenario_idx') != str(scenario_index)]
    if not fieldnames:
        metrics_path.unlink(missing_ok=True)
        return
    with open(metrics_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _remove_failed_worker_outputs(output_dir_path: Path, scenario_index: int) -> None:
    for prefix in ('scenario', 'collision_scenario'):
        for path in output_dir_path.glob(f'{prefix}_{scenario_index}[._]*'):
            if path.is_file():
                path.unlink(missing_ok=True)
    _remove_metrics_rows_for_scenario(output_dir_path / 'scenario_metrics.csv', scenario_index)


def run_subprocess_supervisor(args) -> bool:
    validate_ads_setup(args.ads_under_test, args.town_name, args.carla_port)
    target_success = max(0, int(args.num_scenario))
    if target_success == 0:
        return True
    run_dir_name = args._run_dir_name or _build_run_dir_name(datetime.now().strftime('%m%d-%H%M%S'), args.output_tag)
    max_attempts = int(args.max_subprocess_attempts) if args.max_subprocess_attempts > 0 else target_success * 3
    successes = 0
    attempt = 0
    env = dict(os.environ)
    env.setdefault('PYTHONUNBUFFERED', '1')
    output_dir_path = Path(args.output_root) / args.town_name / args.ads_under_test / args.npc_controller / run_dir_name
    output_dir_path.mkdir(parents=True, exist_ok=True)
    while successes < target_success and attempt < max_attempts:
        attempt += 1
        scenario_seed = args.seed + attempt - 1
        scenario_index = successes
        result = subprocess.run(
            _build_worker_command(args, run_dir_name, scenario_index, scenario_seed),
            cwd=PROJECT_ROOT,
            env=env,
            check=False,
        )
        if result.returncode == 0:
            successes += 1
            print(f'[{args.town_name}] completed scenario {successes}/{target_success} (after {attempt} worker attempt(s)).')
        else:
            _remove_failed_worker_outputs(output_dir_path, scenario_index)
            print(f'[{args.town_name}] worker attempt {attempt} failed with exit code {result.returncode}.')
    return successes >= target_success


if __name__ == '__main__':
    args = parse_args()
    if args._run_dir_name is None:
        args._run_dir_name = _build_run_dir_name(datetime.now().strftime('%m%d-%H%M%S'), args.output_tag)
    if _should_use_subprocess_supervisor(args):
        ok = run_subprocess_supervisor(args)
    else:
        ok = main(
            ads_under_test=args.ads_under_test,
            npc_controller_type=args.npc_controller,
            town_name=args.town_name,
            num_scenario=args.num_scenario,
            seed=args.seed,
            timeout_s=args.timeout_s,
            smoothness_guidance=not args.disable_smoothness,
            save_video=not args.no_video,
            save_collision_video_only=args.save_collision_video_only,
            preventive_restart_interval=args.preventive_restart_interval,
            diffscenario_checkpoint_dir=args.diffscenario_checkpoint_dir,
            diffscenario_global_route_fallback=not args.disable_diffscenario_global_route_fallback,
            output_tag=args.output_tag,
            output_root=args.output_root,
            carla_port=args.carla_port,
            run_dir_name=args._run_dir_name,
            scenario_index_offset=args._scenario_index_offset,
            abort_on_scenario_failure=args._subprocess_worker,
        )
    raise SystemExit(0 if ok else 1)
