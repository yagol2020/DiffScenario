from __future__ import annotations
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from diffscenario.abs_npcs_controller import ABSNPCsController
import diffscenario._diffscenario_bootstrap as ds_boot
from diffscenario._carla_dynamics import extract_vehicle_dynamics
from diffscenario._carla_map_features import CarlaMapFeatureExtractor
from diffscenario._ego_route import carla_route_to_ego_route, validate_ego_route
from diffscenario._ego_route_coverage import TIME_SEMANTICS
from diffscenario._geometry import ego_centric_xy_to_carla, reconstruct_xy_from_speed_heading
from diffscenario._history_buffer import HistoryBuffer
from diffscenario._pure_pursuit import PIDTrajectoryTracker


def _positive_finite_float(name: str, value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a positive finite float, got {value!r}') from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f'{name} must be a positive finite float, got {value!r}')
    return number


class DiffScenarioController(ABSNPCsController):
    """Online CARLA NPC controller for DiffScenario (Section 3.4 & Section 4.2).

    Selects up to K=4 nearest surrounding NPCs, encodes ego-centric histories,
    map lanes, and ego route, runs smoothness-guided DDIM sampling, transforms
    the generated trajectories back to global CARLA coordinates, and executes
    them with lateral/longitudinal PID tracking controllers.
    """

    def __init__(
        self,
        num_controlled: int = 4,
        resample_interval_ticks: int = 20,
        history_tick_stride: int = 2,
        min_history_frames: int = 21,
        trajectory_completion_distance: float = 3.0,
        device: Optional[str] = None,
        use_map: bool = True,
        checkpoint_variant: str = 'phase2',
        checkpoint_dir: Optional[str] = None,
        smoothness_guidance: bool = True,
        generation_start_delay_s: float = 2.2,
        max_sampling_distance_m: float = 38.0,
        stall_timeout_s: Optional[float] = 2.0,
        stall_min_target_speed_mps: float = 1.0,
        stall_movement_epsilon_m: float = 0.5,
    ):
        super().__init__()
        self.num_controlled = int(num_controlled)
        self.resample_interval_ticks = int(resample_interval_ticks)
        self.history_tick_stride = int(history_tick_stride)
        self.min_history_frames = int(min_history_frames)
        self.trajectory_completion_distance = float(trajectory_completion_distance)
        self._device_str = device
        self.use_map = bool(use_map)
        self.checkpoint_variant = str(checkpoint_variant)
        self.checkpoint_dir = checkpoint_dir
        self.smoothness_guidance = bool(smoothness_guidance)
        self.generation_start_delay_s = float(generation_start_delay_s)
        self.max_sampling_distance_m = _positive_finite_float('max_sampling_distance_m', max_sampling_distance_m)
        self.stall_timeout_s = None if stall_timeout_s is None else _positive_finite_float('stall_timeout_s', stall_timeout_s)
        self.stall_min_target_speed_mps = _positive_finite_float('stall_min_target_speed_mps', stall_min_target_speed_mps)
        self.stall_movement_epsilon_m = _positive_finite_float('stall_movement_epsilon_m', stall_movement_epsilon_m)

        self.sampler = None
        self._torch = None
        self.future_steps = 80
        self.dt = 0.1
        self.history: Optional[HistoryBuffer] = None
        self.trackers: Dict[int, PIDTrajectoryTracker] = {}
        self.map_extractor: Optional[CarlaMapFeatureExtractor] = None
        self._map_name: Optional[str] = None
        self._map_build_error: Optional[str] = None

        self._pending_ego_route = None
        self._ego_route_status = 'missing'
        self._tick_count = 0
        self._last_tick_dt = 0.05
        self._scenario_start_sim_time: Optional[float] = None
        self._frames_recorded = 0
        self._traj_cache: Dict[int, dict] = {}
        self._controlled_idxs: set[int] = set()
        self._sampling_attempt_counts: Counter[int] = Counter()
        self._anchor_ego_pose: Optional[tuple] = None
        self._dynamics_cache: Dict[int, Dict[str, float]] = {}
        self._last_generation_attempt_tick: Optional[int] = None

        self._audit_output_dir: Optional[Path] = None
        self._audit_scenario_idx: Optional[int] = None
        self._generation_count = 0
        self._audit_records: list[dict] = []
        self._audit_category_counts: Counter[str] = Counter()
        self._audit_min_route_distance = float('inf')
        self._audit_min_ttc = float('inf')
        self._current_sim_time: Optional[float] = None
        self._last_history_sim_time: Optional[float] = None
        self._current_scenario_time_s: Optional[float] = None
        self._release_records: list[dict] = []
        self._release_reason_counts: Counter[str] = Counter()
        self._stall_state: Dict[int, tuple] = {}
        self._npc_collision_times: Dict[int, float] = {}

    def reset(self) -> None:
        if self.sampler is None:
            self._lazy_init_model()
        past_steps = int(self.sampler.config['data'].get('past_steps', 20))
        self.history = HistoryBuffer(past_steps=past_steps, tick_stride=self.history_tick_stride)
        self.trackers.clear()
        self._tick_count = 0
        self._last_tick_dt = 0.05
        self._scenario_start_sim_time = None
        self._frames_recorded = 0
        self._traj_cache.clear()
        self._controlled_idxs.clear()
        self._sampling_attempt_counts.clear()
        self._anchor_ego_pose = None
        self._pending_ego_route = None
        self._ego_route_status = 'missing'
        self._dynamics_cache.clear()
        self._last_generation_attempt_tick = None
        self._generation_count = 0
        self._audit_records.clear()
        self._audit_category_counts.clear()
        self._audit_min_route_distance = float('inf')
        self._audit_min_ttc = float('inf')
        self._current_sim_time = None
        self._last_history_sim_time = None
        self._current_scenario_time_s = None
        self._release_records.clear()
        self._release_reason_counts.clear()
        self._stall_state.clear()
        self._npc_collision_times.clear()

    def set_audit_context(self, output_dir: Path | str, scenario_idx: int) -> None:
        self._audit_output_dir = Path(output_dir)
        self._audit_scenario_idx = int(scenario_idx)

    def set_map(self, carla_map, map_name: Optional[str] = None) -> None:
        if not self.use_map:
            self.map_extractor = None
            return
        name = map_name or getattr(carla_map, 'name', None) or 'carla_map'
        if self.map_extractor is not None and self._map_name == name:
            return
        try:
            max_lanes = int(self.sampler.config['data']['max_lanes']) if self.sampler else 128
            pts_per_lane = int(self.sampler.config['data']['points_per_lane']) if self.sampler else 10
            self.map_extractor = CarlaMapFeatureExtractor(
                carla_map,
                max_lanes=max_lanes,
                points_per_lane=pts_per_lane,
            )
            self._map_name = name
            self._map_build_error = None
            print(f'[DiffScenarioController] map features ready | {name} | lanes={self.map_extractor.num_lanes}')
        except Exception as exc:
            self.map_extractor = None
            self._map_build_error = str(exc)
            print(f'[DiffScenarioController] failed to build map features: {exc}')

    def _lazy_init_model(self) -> None:
        ds_boot.ensure_on_path()
        if self.checkpoint_dir is not None:
            ckpt_dir = ds_boot.validate_checkpoint_dir(Path(self.checkpoint_dir))
        else:
            ckpt_dir = ds_boot.validate_checkpoints(self.checkpoint_variant)
        import torch
        from my_utils.utils import load_config
        from diffusion.sampling import SmoothnessGuidedSampler

        self._torch = torch
        device = torch.device(self._device_str or ('cuda' if torch.cuda.is_available() else 'cpu'))
        config = load_config()
        config.setdefault('risk_guided', {}).setdefault('training', {})['rg_save_dir'] = str(ckpt_dir)
        self.sampler = SmoothnessGuidedSampler(config=config, device=device)
        self.future_steps = self.sampler.future_steps
        self.dt = self.sampler.dt
        print(
            f'[DiffScenarioController] ready | device={device} | controlled={self.num_controlled} '
            f'| future_steps={self.future_steps} | smoothness_guidance={self.smoothness_guidance} '
            f'| ckpt={ckpt_dir.name}'
        )

    def update(
        self,
        ego,
        ego_route=None,
        allow_generation: bool = True,
        ego_route_status: str = 'missing',
        npc_vehicle_collisions: Optional[Dict[int, float]] = None,
    ) -> set:
        tick_start = time.time()
        if self.history is None:
            self.reset()
        snapshot = ego.get_world().get_snapshot()
        sim_time = float(snapshot.timestamp.elapsed_seconds)
        tick_dt = float(getattr(snapshot.timestamp, 'delta_seconds', 0.05) or 0.05)
        if not math.isfinite(tick_dt) or tick_dt <= 0.0:
            tick_dt = 0.05
        self._last_tick_dt = tick_dt
        if self._scenario_start_sim_time is None:
            self._scenario_start_sim_time = sim_time
        elapsed_sim_time = sim_time - self._scenario_start_sim_time
        self._current_sim_time = sim_time
        self._current_scenario_time_s = elapsed_sim_time

        if npc_vehicle_collisions:
            for c_idx, c_ts in npc_vehicle_collisions.items():
                if c_ts is not None:
                    self._npc_collision_times[int(c_idx)] = float(c_ts)

        self._pending_ego_route, status = validate_ego_route(ego_route, sim_time)
        self._ego_route_status = (
            ego_route_status
            if ego_route is None
            else self._pending_ego_route.get('route_status', status)
            if self._pending_ego_route is not None
            else status
        )

        if self._tick_count % self.history_tick_stride == 0:
            self._record_frame(ego)

        completed_this_tick = False
        if self.has_active_trajectory():
            for npc_idx in list(self._controlled_idxs):
                cache = self._traj_cache.get(npc_idx, {})
                collision_time = (npc_vehicle_collisions or {}).get(npc_idx)
                generation_time = cache.get('generation_time_s')
                if collision_time is not None and generation_time is not None and collision_time > generation_time:
                    reason = 'non_ego_vehicle_collision'
                else:
                    reason = self._trajectory_release_reason(npc_idx, sim_time, tick_dt)
                if reason is not None:
                    self._release_npc(npc_idx, reason, sim_time)
            if not self.has_active_trajectory():
                self._last_generation_attempt_tick = None
                completed_this_tick = True
            elif len(self._controlled_idxs) >= self.num_controlled:
                self._tick_count += 1
                return set(self._controlled_idxs)

        attempt_due = (
            self._last_generation_attempt_tick is None
            or self._tick_count - self._last_generation_attempt_tick >= self.resample_interval_ticks
        )
        can_generate = (
            allow_generation
            and elapsed_sim_time >= self.generation_start_delay_s
            and self.history.is_warm()
            and self._frames_recorded >= self.min_history_frames
            and bool(self.npc_agents)
            and len(self._controlled_idxs) < self.num_controlled
            and (completed_this_tick or attempt_due)
        )
        if can_generate:
            self._last_generation_attempt_tick = self._tick_count
            sample_start = time.time()
            try:
                self._generate_npcs_traj(ego)
                print(f'[DiffScenario] tick {self._tick_count} ({elapsed_sim_time:.2f}s): sampled in {time.time() - sample_start:.3f}s')
            except Exception as exc:
                print(f'[DiffScenarioController] sampling failed: {exc}')
                if not self._controlled_idxs:
                    self._traj_cache.clear()
                    self._stall_state.clear()

        tick_elapsed = time.time() - tick_start
        if tick_elapsed > 0.05:
            print(f'[DiffScenario] tick {self._tick_count}: update() took {tick_elapsed:.3f}s')
        self._tick_count += 1
        return set(self._controlled_idxs)

    def _trajectory_release_reason(self, npc_idx: int, sim_time: float, tick_dt: float) -> Optional[str]:
        cache = self._traj_cache.get(npc_idx)
        if cache is None:
            return 'missing_cache'
        if self._trajectory_complete(npc_idx, self.trajectory_completion_distance):
            return 'completed'
        waypoints = np.asarray(cache.get('waypoints', []), dtype=np.float64)
        if waypoints.size:
            dt = float(cache.get('dt', self.dt) or self.dt)
            horizon = float(cache.get('horizon_s', len(waypoints.reshape(-1, 2)) * dt))
            generation_time = cache.get('generation_time_s')
            if generation_time is not None:
                elapsed = float(sim_time) - float(generation_time)
                if elapsed >= horizon + max(0.0, float(tick_dt)) - 1e-9:
                    return 'horizon_expired'
        if self._is_stalled(npc_idx, cache, sim_time):
            return 'stalled'
        return None

    def _current_target_speed(self, cache: dict, loc) -> float:
        waypoints = np.asarray(cache.get('waypoints', []), dtype=np.float64)
        speeds = np.asarray(cache.get('speeds', []), dtype=np.float64).reshape(-1)
        if waypoints.size == 0 or speeds.size == 0:
            return 0.0
        waypoints = waypoints.reshape(-1, 2)
        count = min(len(waypoints), len(speeds))
        if count == 0:
            return 0.0
        waypoints = waypoints[:count]
        speeds = np.abs(speeds[:count])
        nearest = int(np.argmin(np.hypot(waypoints[:, 0] - loc.x, waypoints[:, 1] - loc.y)))
        dt = float(getattr(self, 'dt', 0.1) or 0.1)
        window = max(1, int(round(0.5 / max(dt, 1e-3))))
        near_speeds = speeds[nearest:min(nearest + window, count)]
        return float(np.min(near_speeds)) if near_speeds.size else 0.0

    def _is_stalled(self, npc_idx: int, cache: dict, sim_time: float) -> bool:
        if self.stall_timeout_s is None:
            self._stall_state.pop(npc_idx, None)
            return False
        speeds = np.asarray(cache.get('speeds', []), dtype=np.float64).reshape(-1)
        if speeds.size == 0:
            self._stall_state.pop(npc_idx, None)
            return False
        loc = self.npc_agents[npc_idx][0].get_location()
        target_speed = self._current_target_speed(cache, loc)
        if not math.isfinite(target_speed) or target_speed < self.stall_min_target_speed_mps:
            self._stall_state.pop(npc_idx, None)
            return False
        state = self._stall_state.get(npc_idx)
        if state is None:
            self._stall_state[npc_idx] = (loc.x, loc.y, float(sim_time))
            return False
        ref_x, ref_y, ref_time = state
        if math.hypot(loc.x - ref_x, loc.y - ref_y) > self.stall_movement_epsilon_m:
            self._stall_state[npc_idx] = (loc.x, loc.y, float(sim_time))
            return False
        return float(sim_time) - float(ref_time) >= self.stall_timeout_s

    def _release_npc(self, npc_idx: int, reason: str, sim_time: float) -> None:
        cache = self._traj_cache.pop(npc_idx, None) or {}
        self._controlled_idxs.discard(npc_idx)
        self._stall_state.pop(npc_idx, None)
        tracker = self.trackers.pop(npc_idx, None)
        if tracker is not None:
            tracker.reset()
        scenario_time = (
            float(sim_time) - float(self._scenario_start_sim_time)
            if self._scenario_start_sim_time is not None
            else None
        )
        generation_time = cache.get('generation_time_s')
        record = {
            'npc_idx': int(npc_idx),
            'actor_id': int(self.npc_agents[npc_idx][0].id) if self.npc_agents and npc_idx in self.npc_agents else None,
            'reason': reason,
            'generation_idx': cache.get('generation_idx'),
            'generation_sim_time_s': cache.get('generation_sim_time_s'),
            'release_sim_time_s': scenario_time,
            'controlled_duration_s': float(sim_time) - float(generation_time) if generation_time is not None else None,
            'horizon_s': cache.get('horizon_s'),
        }
        self._release_records.append(record)
        self._release_reason_counts[reason] += 1

    def _record_frame(self, ego) -> None:
        ego_state = self._actor_to_world_state(ego)
        npc_states: Dict[int, tuple] = {}
        if self.npc_agents:
            for npc_idx in self.npc_agents:
                npc = self.npc_agents[npc_idx][0]
                npc_states[npc.id] = self._actor_to_world_state(npc)
        self.history.record(ego_state, npc_states)
        self._last_history_sim_time = self._current_sim_time
        self._frames_recorded += 1

    def _generate_npcs_traj(self, ego) -> None:
        K = self.sampler.predicted_agent_count
        slots = min(max(0, self.num_controlled - len(self._controlled_idxs)), K)
        if slots <= 0:
            return
        ranked_idxs = self._select_target_npcs(ego, len(self.npc_agents or {}))
        ego_loc = ego.get_location()
        now = float(self._current_sim_time or 0.0)
        candidates: List[int] = []
        for idx in ranked_idxs:
            if idx in self._controlled_idxs:
                continue
            actor = self.npc_agents[idx][0]
            loc = actor.get_location()
            if abs(loc.z - ego_loc.z) > 3.0:
                continue
            if ego_loc.distance(loc) > self.max_sampling_distance_m:
                continue
            last_col = self._npc_collision_times.get(int(idx))
            if last_col is not None and now - last_col < 5.0:
                continue
            candidates.append(idx)
        selected_idxs = candidates[:slots]
        if not selected_idxs:
            return
        self._sample_selected_npcs(ego, selected_idxs)

    def _sample_selected_npcs(self, ego, selected_idxs: List[int]) -> None:
        torch = self._torch
        K = self.sampler.predicted_agent_count
        selected_ids = [self.npc_agents[i][0].id for i in selected_idxs]
        anchor = self.history.latest_ego_world_pose()
        if anchor is None:
            return
        self._anchor_ego_pose = anchor

        ego_hist = self.history.build_ego_history()
        agent_hist, agent_mask = self.history.build_agent_history(selected_ids)
        agent_hist, agent_mask = self._fit_to_k(agent_hist, agent_mask, K)
        if not agent_mask.any():
            return

        ego_history_t = torch.from_numpy(ego_hist).unsqueeze(0).float()
        agent_history_t = torch.from_numpy(agent_hist).unsqueeze(0).float()
        agent_mask_t = torch.from_numpy(agent_mask).unsqueeze(0).bool()

        max_lanes = int(self.sampler.config['data']['max_lanes'])
        pts = int(self.sampler.config['data']['points_per_lane'])
        world = ego.get_world()
        if self.map_extractor is not None:
            rich = self.map_extractor.extract_features(anchor[0], -anchor[1], -math.degrees(anchor[2]), world=world)
            map_tensor_t = torch.from_numpy(rich).unsqueeze(0).float()
        else:
            map_tensor_t = torch.zeros(1, max_lanes, pts, 16)

        ego_route_t = None
        ego_route_source = 'constant_velocity'
        if self._pending_ego_route is not None:
            route_2xR = carla_route_to_ego_route(self._pending_ego_route['points'], anchor, self.future_steps)
            ego_route_t = torch.from_numpy(route_2xR).unsqueeze(0).float()
            ego_route_source = self._pending_ego_route.get('source', 'unknown')

        vehicle_dynamics = self._build_dynamics_tensors(selected_idxs, K)
        attempted_ids = [actor_id for k, actor_id in enumerate(selected_ids) if agent_mask[k]]
        self._sampling_attempt_counts.update(attempted_ids)

        traj = self.sampler.sample(
            ego_history=ego_history_t,
            map_tensor=map_tensor_t,
            agent_history=agent_history_t,
            agent_mask=agent_mask_t,
            ego_route=ego_route_t,
            vehicle_dynamics=vehicle_dynamics,
            smoothness_guidance=self.smoothness_guidance,
        )
        traj_cpu = traj.detach().cpu()
        traj_np = traj_cpu[0].numpy()
        K_out = traj_np.shape[0]
        diffusion_repr = getattr(getattr(self.sampler, 'normalizer', None), 'trajectory_repr', 'xy_heading_speed')
        ego_wx, ego_wy, ego_wh = anchor
        generation_time_s = float(self._current_sim_time if self._current_sim_time is not None else self._scenario_start_sim_time or 0.0)
        generation_sim_time_s = float(self._current_scenario_time_s or 0.0)
        history_age_s = generation_time_s - self._last_history_sim_time if self._last_history_sim_time is not None else 0.0
        target_start_offset_s = float(self.dt) - max(0.0, history_age_s)

        self._record_generation_audit(
            traj_np=traj_np,
            selected_idxs=selected_idxs,
            selected_ids=selected_ids,
            agent_mask=agent_mask,
            ego_route_t=ego_route_t,
            ego_route_source=ego_route_source,
            ego_hist=ego_hist,
        )
        self._write_model_io(
            ego=ego,
            selected_idxs=selected_idxs,
            selected_ids=selected_ids,
            ego_history=ego_history_t,
            agent_history=agent_history_t,
            agent_mask=agent_mask_t,
            map_tensor=map_tensor_t,
            ego_route=ego_route_t,
            ego_route_source=ego_route_source,
            vehicle_dynamics=vehicle_dynamics,
            trajectory=traj_cpu,
        )
        generation_idx = int(self._generation_count)
        new_controlled: set[int] = set()

        for k, npc_idx in enumerate(selected_idxs):
            if k >= K_out or not bool(agent_mask[k]):
                continue
            cand = traj_np[k]
            if not np.isfinite(cand).all():
                continue
            speeds = np.abs(cand[3, :])
            if diffusion_repr in {'xy_cos_sin', 'agent_local_xy_cos_sin', 'agent_local_delta_xy_cos_sin'}:
                local_xy = cand[:2, :].T
            else:
                local_xy = reconstruct_xy_from_speed_heading(
                    speeds,
                    cand[2, :],
                    float(agent_hist[k, 0, -1]),
                    float(agent_hist[k, 1, -1]),
                    self.dt,
                )
            carla_xy = ego_centric_xy_to_carla(local_xy, ego_wx, ego_wy, ego_wh)
            body_yaw_deg = -np.degrees(cand[2, :] + ego_wh)
            self._traj_cache[npc_idx] = {
                'waypoints': carla_xy.astype(np.float32),
                'body_yaw_deg': np.asarray(body_yaw_deg, dtype=np.float32),
                'speeds': speeds.astype(np.float32),
                'generation_idx': generation_idx,
                'generation_time_s': generation_time_s,
                'generation_sim_time_s': generation_sim_time_s,
                'dt': float(self.dt),
                'target_start_offset_s': target_start_offset_s,
                'horizon_s': float((len(carla_xy) - 1) * self.dt + target_start_offset_s),
            }
            new_controlled.add(npc_idx)
            loc = self.npc_agents[npc_idx][0].get_location()
            self._stall_state[npc_idx] = (loc.x, loc.y, generation_time_s)
            if npc_idx not in self.trackers:
                dyn = self._get_vehicle_dynamics(npc_idx)
                self.trackers[npc_idx] = PIDTrajectoryTracker(
                    wheel_base=dyn['wheel_base'],
                    max_steer_rad=dyn['max_steer_angle'],
                    dt=self._last_tick_dt,
                )
            else:
                self.trackers[npc_idx].reset()

        self._controlled_idxs.update(new_controlled)
        if self._audit_records:
            payload = self._audit_records[-1]
            payload['smoothness_guidance'] = self.smoothness_guidance
            payload['controlled_npc_count'] = len(new_controlled)
            payload['controlled_npc_idxs'] = sorted(new_controlled)
            self._write_generation_audit(payload)

    def get_npcs_vehicles_future_trajs(self) -> Dict[int, dict]:
        return dict(self._traj_cache)

    def _write_model_io(
        self,
        *,
        ego,
        selected_idxs,
        selected_ids,
        ego_history,
        agent_history,
        agent_mask,
        map_tensor,
        ego_route,
        ego_route_source,
        vehicle_dynamics,
        trajectory,
    ) -> None:
        if self._audit_output_dir is None or self._audit_scenario_idx is None:
            return
        try:
            snapshot = ego.get_world().get_snapshot()
            timestamp = snapshot.timestamp.elapsed_seconds
            history_timestamp = self._last_history_sim_time if self._last_history_sim_time is not None else timestamp
            route_info = self._pending_ego_route or {}
            effective_route = ego_route if ego_route is not None else self.sampler._default_ego_route(ego_history)
            tensors = dict(
                ego_history=ego_history,
                agent_history=agent_history,
                agent_mask=agent_mask,
                map_tensor=map_tensor,
                effective_ego_route=effective_route,
                trajectory=trajectory,
                **{f'dynamics_{key}': value for key, value in vehicle_dynamics.items()},
            )
            arrays = {key: value.detach().cpu().numpy() for key, value in tensors.items()}
            path = self._audit_output_dir / f'scenario_{self._audit_scenario_idx}_diffusion_io_{self._generation_count:03d}.npz'
            np.savez_compressed(
                path,
                **arrays,
                generation_idx=self._generation_count,
                tick=self._tick_count,
                carla_frame=snapshot.frame,
                carla_timestamp=timestamp,
                simulation_time_s=timestamp - self._scenario_start_sim_time,
                history_anchor_carla_timestamp=history_timestamp,
                history_anchor_sim_time_s=history_timestamp - self._scenario_start_sim_time,
                target_start_offset_s=self.dt - max(0.0, timestamp - history_timestamp),
                anchor_world_pose=np.asarray(self._anchor_ego_pose),
                selected_npc_idxs=np.asarray(selected_idxs, dtype=np.int64),
                selected_actor_ids=np.asarray(selected_ids, dtype=np.int64),
                ego_route_source=ego_route_source,
                ego_route_world=np.asarray(route_info.get('points', []), dtype=np.float64).reshape(-1, 2),
                ego_route_timestamp=route_info.get('timestamp', float('nan')),
                ego_route_frame=-1 if route_info.get('frame_id') is None else route_info['frame_id'],
                ego_route_status=self._ego_route_status,
                ego_route_fallback_reason=route_info.get('fallback_reason', ''),
                **self._route_coverage_audit_fields(),
                ego_route_was_none=ego_route is None,
                smoothness_guidance=self.smoothness_guidance,
                dt=self.dt,
                history_dt=self.history_tick_stride * snapshot.timestamp.delta_seconds,
            )
        except Exception as exc:
            print(f'[DiffScenarioController] failed to write model I/O: {exc}')

    def _route_coverage_audit_fields(self) -> dict:
        route = self._pending_ego_route or {}
        fields = {
            f'ego_route_{key}': route.get(key, '')
            for key in (
                'ads_source',
                'ads_status',
                'coverage_m',
                'ads_coverage_m',
                'ads_total_length_m',
                'required_coverage_m',
                'short_coverage',
                'stationary',
            )
        }
        fields['ego_route_time_semantics'] = route.get('time_semantics', TIME_SEMANTICS)
        return {key: '' if value is None else value for key, value in fields.items()}

    def _record_generation_audit(
        self,
        *,
        traj_np: np.ndarray,
        selected_idxs: List[int],
        selected_ids: List[int],
        agent_mask: np.ndarray,
        ego_route_t,
        ego_route_source: str,
        ego_hist: np.ndarray,
    ) -> None:
        self._generation_count += 1
        route_xy = self._audit_ego_route(ego_route_t, ego_hist, traj_np.shape[-1])
        records = []
        category_counts: Counter[str] = Counter()
        for k, npc_idx in enumerate(selected_idxs):
            if k >= traj_np.shape[0] or k >= len(agent_mask) or not bool(agent_mask[k]):
                continue
            local_xy = traj_np[k, :2, :].T.astype(np.float32)
            speeds = np.abs(traj_np[k, 3, :]).astype(np.float32)
            if local_xy.size == 0 or not np.isfinite(traj_np[k]).all():
                continue
            min_dist, min_ttc = self._trajectory_route_risk(local_xy, route_xy, speeds)
            labels = self._classify_audit_trajectory(
                local_xy=local_xy,
                headings=traj_np[k, 2, :],
                route_xy=route_xy,
                min_dist=min_dist,
                min_ttc=min_ttc,
            )
            for label in labels:
                category_counts[label] += 1
                self._audit_category_counts[label] += 1
            self._audit_min_route_distance = min(self._audit_min_route_distance, min_dist)
            if math.isfinite(min_ttc):
                self._audit_min_ttc = min(self._audit_min_ttc, min_ttc)
            records.append(
                {
                    'npc_idx': int(npc_idx),
                    'actor_id': int(selected_ids[k]) if k < len(selected_ids) else None,
                    'sampling_attempt': self._sampling_attempt_counts[selected_ids[k]],
                    'labels': labels,
                    'min_route_distance_m': self._finite_float(min_dist),
                    'min_route_ttc_s': self._finite_float(min_ttc),
                    'start_relative_xy_m': [
                        self._finite_float(float(local_xy[0, 0] - route_xy[0, 0])),
                        self._finite_float(float(local_xy[0, 1] - route_xy[1, 0])),
                    ],
                    'end_relative_xy_m': [
                        self._finite_float(float(local_xy[-1, 0] - route_xy[0, -1])),
                        self._finite_float(float(local_xy[-1, 1] - route_xy[1, -1])),
                    ],
                    'max_speed_mps': self._finite_float(float(np.max(speeds))),
                }
            )
        payload = {
            'scenario_idx': self._audit_scenario_idx,
            'generation_idx': self._generation_count,
            'tick': self._tick_count,
            'history_anchor_sim_time_s': (
                self._last_history_sim_time - self._scenario_start_sim_time
                if self._last_history_sim_time is not None and self._scenario_start_sim_time is not None
                else None
            ),
            'ego_route_source': ego_route_source,
            'ego_route_timestamp': (self._pending_ego_route or {}).get('timestamp'),
            'ego_route_status': self._ego_route_status,
            'ego_route_fallback_reason': (self._pending_ego_route or {}).get('fallback_reason', ''),
            **self._route_coverage_audit_fields(),
            'smoothness_guidance': self.smoothness_guidance,
            'selected_npc_count': len(selected_idxs),
            'valid_audited_npc_count': len(records),
            'category_counts': dict(category_counts),
            'min_route_distance_m': self._finite_float(
                min((r['min_route_distance_m'] for r in records if r['min_route_distance_m'] is not None), default=float('inf'))
            ),
            'min_route_ttc_s': self._finite_float(
                min((r['min_route_ttc_s'] for r in records if r['min_route_ttc_s'] is not None), default=float('inf'))
            ),
            'trajectories': records,
        }
        self._audit_records.append(payload)
        self._write_generation_audit(payload)

    def _write_generation_audit(self, payload: dict) -> None:
        if self._audit_output_dir is None or self._audit_scenario_idx is None:
            return
        try:
            self._audit_output_dir.mkdir(parents=True, exist_ok=True)
            path = self._audit_output_dir / f'scenario_{self._audit_scenario_idx}_diffscenario_generation_{self._generation_count:03d}.json'
            with path.open('w', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception as exc:
            print(f'[DiffScenarioController] failed to write generation audit: {exc}')

    def _audit_ego_route(self, ego_route_t, ego_hist: np.ndarray, horizon: int) -> np.ndarray:
        if ego_route_t is not None:
            route = ego_route_t[0].detach().cpu().numpy()
            if route.shape[0] == 2:
                return route[:, :horizon].astype(np.float32)
            if route.shape[-1] == 2:
                return route[:horizon].T.astype(np.float32)
        last = ego_hist[:, -1]
        steps = np.arange(1, horizon + 1, dtype=np.float32) * float(self.dt)
        route_x = float(last[0]) + float(last[3]) * math.cos(float(last[2])) * steps
        route_y = float(last[1]) + float(last[3]) * math.sin(float(last[2])) * steps
        return np.stack([route_x, route_y], axis=0).astype(np.float32)

    def _trajectory_route_risk(self, local_xy: np.ndarray, route_xy: np.ndarray, speeds: np.ndarray) -> tuple[float, float]:
        horizon = min(local_xy.shape[0], route_xy.shape[-1])
        npc_xy = local_xy[:horizon]
        ego_xy = route_xy[:, :horizon].T
        rel = npc_xy - ego_xy
        dist = np.linalg.norm(rel, axis=1)
        min_dist = float(np.min(dist)) if dist.size else float('inf')
        if horizon < 2:
            return (min_dist, float('inf'))
        npc_vel = np.diff(npc_xy, axis=0, prepend=npc_xy[:1]) / float(self.dt)
        ego_vel = np.diff(ego_xy, axis=0, prepend=ego_xy[:1]) / float(self.dt)
        rel_vel = npc_vel - ego_vel
        rel_dir = rel / np.maximum(dist, 1e-3)[:, None]
        closing = -np.sum(rel_vel * rel_dir, axis=1)
        valid = closing > 0.1
        if not np.any(valid):
            return (min_dist, float('inf'))
        ttc = dist[valid] / np.maximum(closing[valid], 1e-3)
        return (min_dist, float(np.min(ttc)))

    def _classify_audit_trajectory(
        self,
        *,
        local_xy: np.ndarray,
        headings: np.ndarray,
        route_xy: np.ndarray,
        min_dist: float,
        min_ttc: float,
    ) -> list[str]:
        horizon = min(local_xy.shape[0], route_xy.shape[-1])
        if horizon == 0:
            return ['non_interacting']
        rel = local_xy[:horizon] - route_xy[:, :horizon].T
        longitudinal = rel[:, 0]
        lateral = rel[:, 1]
        closest_idx = int(np.argmin(np.linalg.norm(rel, axis=1)))
        if not (min_dist <= 5.0 or min_ttc <= 3.0):
            return ['non_interacting']
        labels = []
        start_long, end_long = float(longitudinal[0]), float(longitudinal[-1])
        start_lat, end_lat = float(lateral[0]), float(lateral[-1])
        min_abs_lat = float(np.min(np.abs(lateral)))
        near_long = float(longitudinal[closest_idx])
        yaw_delta = self._angle_delta_np(float(headings[-1]), float(headings[0]))
        if abs(start_lat) >= 2.0 and start_long < -1.0 and end_long > 3.0 and min_abs_lat < 3.5:
            labels.append('side_overtake_pressure')
        if (start_lat * end_lat < 0.0 or (abs(start_lat) > 1.5 and abs(end_lat) < 1.2)) and -4.0 <= near_long <= 12.0:
            labels.append('non_yield_lane_change_pressure')
        if yaw_delta < -0.45 or (end_lat - start_lat < -3.0 and local_xy[-1, 0] - local_xy[0, 0] > 6.0):
            labels.append('right_turn_crossing_pressure')
        if not labels:
            labels.append('close_crossing_pressure')
        return labels

    @staticmethod
    def _angle_delta_np(a: float, b: float) -> float:
        return math.atan2(math.sin(a - b), math.cos(a - b))

    @staticmethod
    def _finite_float(value: float | None):
        if value is None:
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def scenario_audit_metrics(self) -> dict:
        return {
            'smoothness_guidance': self.smoothness_guidance,
            'npc_generation_count': self._generation_count,
            'npc_audit_min_route_distance_m': self._finite_float(self._audit_min_route_distance),
            'npc_audit_min_ttc_s': self._finite_float(self._audit_min_ttc),
            'npc_audit_side_overtake_count': int(self._audit_category_counts.get('side_overtake_pressure', 0)),
            'npc_audit_right_turn_count': int(self._audit_category_counts.get('right_turn_crossing_pressure', 0)),
            'npc_audit_non_yield_lane_change_count': int(self._audit_category_counts.get('non_yield_lane_change_pressure', 0)),
            'npc_audit_close_crossing_count': int(self._audit_category_counts.get('close_crossing_pressure', 0)),
            'npc_release_count': len(self._release_records),
            'npc_release_reason_counts': dict(self._release_reason_counts),
            'npc_release_records': self._release_records,
            'npc_trajectory_audit': self._audit_records,
        }

    def _get_vehicle_dynamics(self, npc_idx: int) -> Dict[str, float]:
        vehicle = self.npc_agents[npc_idx][0]
        vid = vehicle.id
        if vid not in self._dynamics_cache:
            try:
                self._dynamics_cache[vid] = extract_vehicle_dynamics(vehicle)
            except Exception:
                from diffscenario._carla_dynamics import get_defaults
                self._dynamics_cache[vid] = get_defaults()
        return self._dynamics_cache[vid]

    def _build_dynamics_tensors(self, selected_idxs: List[int], K: int) -> Dict[str, 'torch.Tensor']:
        torch = self._torch
        param_names = [
            'wheel_base',
            'max_steer_angle',
            'max_speed',
            'max_accel',
            'max_decel',
            'max_yaw_rate',
            'max_lateral_accel',
        ]
        all_dynamics = [self._get_vehicle_dynamics(idx) for idx in selected_idxs]
        result = {}
        for name in param_names:
            values = [d[name] for d in all_dynamics]
            while len(values) < K:
                values.append(values[-1] if values else 2.8)
            result[name] = torch.tensor(values[:K], dtype=torch.float32)
        return result

    def control_one_step(self, npc_idx: int):
        cache = self._traj_cache.get(npc_idx)
        npc = self.npc_agents[npc_idx][0]
        if cache is None:
            import carla
            ctrl = carla.VehicleControl()
            ctrl.throttle = 0.0
            ctrl.brake = 0.2
            return ctrl
        tf = npc.get_transform()
        vel = npc.get_velocity()
        cur_speed = math.sqrt(vel.x ** 2 + vel.y ** 2)
        tracker = self.trackers.setdefault(npc_idx, PIDTrajectoryTracker(dt=self._last_tick_dt))
        return tracker.compute_control(
            cur_x=tf.location.x,
            cur_y=tf.location.y,
            cur_yaw_deg=tf.rotation.yaw,
            cur_speed=cur_speed,
            waypoints=cache['waypoints'],
            target_speeds=cache['speeds'],
            dt=self._last_tick_dt,
        )

    def audit_summary(self) -> str:
        return (
            f'[DiffScenarioController] ticks={self._tick_count} frames={self._frames_recorded} '
            f'controlled_now={sorted(self._controlled_idxs)} generations={self._generation_count} '
            f'smoothness={self.smoothness_guidance} audit_labels={dict(self._audit_category_counts)}'
        )
