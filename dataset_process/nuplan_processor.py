from __future__ import annotations
import json
import math
import os
import random
import shutil
import sys
import warnings
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping
import numpy as np
from tqdm import tqdm
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from my_utils.utils import load_config, resolve_project_path
from dataset_process.map_features import build_rich_map_features
from world_model.risk_labels import compute_risk_labels
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from dataset_process.dataset import build_ego_route_from_trajectory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NPC_MOTION_TOP_FRACTION = 0.25
DEFAULT_NPC_MOTION_SCORE_TOP_AGENT_FRACTION = 0.25

def _parse_bool(value: Any, default: bool=False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {'1', 'true', 't', 'yes', 'y', 'on'}:
        return True
    if text in {'0', 'false', 'f', 'no', 'n', 'off'}:
        return False
    return default

def _stable_sample_seed(seed: int, split: str, scenario_type: str) -> int:
    text = f'{seed}:{split}:{scenario_type}'
    value = 0
    for byte in text.encode('utf-8'):
        value = (value * 131 + byte) % 2 ** 32
    return value

def transform_to_ego_centric(x: float, y: float, heading: float, ego_x: float, ego_y: float, ego_heading: float) -> tuple[float, float, float]:
    dx = x - ego_x
    dy = y - ego_y
    cos_h = math.cos(-ego_heading)
    sin_h = math.sin(-ego_heading)
    local_x = dx * cos_h - dy * sin_h
    local_y = dx * sin_h + dy * cos_h
    local_heading = heading - ego_heading
    local_heading = (local_heading + math.pi) % (2 * math.pi) - math.pi
    return (local_x, local_y, local_heading)

def _compute_scenario_npc_motion_summary(scenario: AbstractScenario, past_seconds: float, future_seconds: float, sample_rate: float, max_agents: int, top_agent_fraction: float) -> Dict[str, float]:
    past_steps = int(past_seconds / sample_rate)
    future_steps = int(future_seconds / sample_rate)
    ego_t0 = scenario.initial_ego_state
    (ego_x, ego_y) = (ego_t0.center.x, ego_t0.center.y)
    vehicles_t0 = [obj for obj in scenario.initial_tracked_objects.tracked_objects if obj.tracked_object_type == TrackedObjectType.VEHICLE]
    vehicles_t0.sort(key=lambda obj: math.hypot(obj.center.x - ego_x, obj.center.y - ego_y))
    candidate_tokens = {agent.track_token for agent in vehicles_t0[:max_agents]}
    if not candidate_tokens:
        return {'score': 0.0, 'top_agent_mean': 0.0, 'max': 0.0, 'mean': 0.0, 'num_candidate_npcs': 0.0, 'num_scored_npcs': 0.0}
    past_tracked_objects = list(scenario.get_past_tracked_objects(iteration=0, time_horizon=past_seconds, num_samples=past_steps))
    future_tracked_objects = list(scenario.get_future_tracked_objects(iteration=0, time_horizon=future_seconds, num_samples=future_steps))
    tracked_objects_sequence = list(reversed(past_tracked_objects)) + [scenario.initial_tracked_objects] + future_tracked_objects
    npc_distances = {token: 0.0 for token in candidate_tokens}
    last_positions: Dict[str, tuple[float, float]] = {}
    for tracked_objects_at_t in tracked_objects_sequence:
        for obj in tracked_objects_at_t.tracked_objects:
            token = obj.track_token
            if token not in candidate_tokens or obj.tracked_object_type != TrackedObjectType.VEHICLE:
                continue
            position = (obj.center.x, obj.center.y)
            if token in last_positions:
                (last_x, last_y) = last_positions[token]
                npc_distances[token] += math.hypot(position[0] - last_x, position[1] - last_y)
            last_positions[token] = position
    distances = sorted(npc_distances.values(), reverse=True)
    top_agent_count = max(1, math.ceil(len(distances) * top_agent_fraction))
    top_distances = distances[:top_agent_count]
    top_agent_mean = float(np.mean(top_distances)) if top_distances else 0.0
    return {'score': top_agent_mean, 'top_agent_mean': top_agent_mean, 'max': float(distances[0]) if distances else 0.0, 'mean': float(np.mean(distances)) if distances else 0.0, 'num_candidate_npcs': float(len(candidate_tokens)), 'num_scored_npcs': float(len(distances))}

def extract_scenario_data(scenario: AbstractScenario, past_seconds: float=2.0, future_seconds: float=8.0, sample_rate: float=1 / 10) -> Dict[str, Any]:
    config = load_config()
    data_cfg = config['data']
    wm_cfg = config['world_model']
    diff_cfg = config['diffusion']
    past_steps = int(past_seconds / sample_rate)
    future_steps = int(future_seconds / sample_rate)
    seq_len = past_steps + future_steps + 1
    MAX_AGENTS: int = data_cfg['max_agents']
    MAX_LANES: int = data_cfg['max_lanes']
    POINTS_PER_LANE: int = data_cfg['points_per_lane']
    MAP_RADIUS: float = data_cfg['map_radius']
    ego_t0 = scenario.initial_ego_state
    (ego_x, ego_y, ego_heading) = (ego_t0.center.x, ego_t0.center.y, ego_t0.center.heading)
    ego_past = list(scenario.get_ego_past_trajectory(iteration=0, num_samples=past_steps, time_horizon=past_seconds))
    ego_future = list(scenario.get_ego_future_trajectory(iteration=0, num_samples=future_steps, time_horizon=future_seconds))
    ego_tensor = np.zeros((seq_len, 4))
    ego_tensor[past_steps] = [0.0, 0.0, 0.0, ego_t0.dynamic_car_state.speed]
    for (i, state) in enumerate(reversed(ego_past)):
        idx = past_steps - 1 - i
        if idx >= 0:
            (lx, ly, lh) = transform_to_ego_centric(state.center.x, state.center.y, state.center.heading, ego_x, ego_y, ego_heading)
            ego_tensor[idx] = [lx, ly, lh, state.dynamic_car_state.speed]
    for (i, state) in enumerate(ego_future):
        idx = past_steps + 1 + i
        if idx < seq_len:
            (lx, ly, lh) = transform_to_ego_centric(state.center.x, state.center.y, state.center.heading, ego_x, ego_y, ego_heading)
            ego_tensor[idx] = [lx, ly, lh, state.dynamic_car_state.speed]
    agent_tensor = np.zeros((MAX_AGENTS, seq_len, 4))
    agent_masks = np.zeros((MAX_AGENTS, seq_len))
    tracked_objects_t0 = scenario.initial_tracked_objects.tracked_objects
    vehicles_t0 = [obj for obj in tracked_objects_t0 if obj.tracked_object_type == TrackedObjectType.VEHICLE]
    vehicles_t0.sort(key=lambda obj: math.hypot(obj.center.x - ego_x, obj.center.y - ego_y))
    vehicles_t0 = vehicles_t0[:MAX_AGENTS]
    agent_token_to_idx = {agent.track_token: i for (i, agent) in enumerate(vehicles_t0)}
    for agent in vehicles_t0:
        idx = agent_token_to_idx[agent.track_token]
        (lx, ly, lh) = transform_to_ego_centric(agent.center.x, agent.center.y, agent.center.heading, ego_x, ego_y, ego_heading)
        agent_tensor[idx, past_steps] = [lx, ly, lh, agent.velocity.magnitude()]
        agent_masks[idx, past_steps] = 1.0
    past_tracked_objects = list(scenario.get_past_tracked_objects(iteration=0, time_horizon=past_seconds, num_samples=past_steps))
    future_tracked_objects = list(scenario.get_future_tracked_objects(iteration=0, time_horizon=future_seconds, num_samples=future_steps))
    for (i, tracked_objects_at_t) in enumerate(reversed(past_tracked_objects)):
        t_idx = past_steps - 1 - i
        if t_idx < 0:
            continue
        for obj in tracked_objects_at_t.tracked_objects:
            if obj.track_token in agent_token_to_idx:
                idx = agent_token_to_idx[obj.track_token]
                (lx, ly, lh) = transform_to_ego_centric(obj.center.x, obj.center.y, obj.center.heading, ego_x, ego_y, ego_heading)
                agent_tensor[idx, t_idx] = [lx, ly, lh, obj.velocity.magnitude()]
                agent_masks[idx, t_idx] = 1.0
    for (i, tracked_objects_at_t) in enumerate(future_tracked_objects):
        t_idx = past_steps + 1 + i
        if t_idx >= seq_len:
            continue
        for obj in tracked_objects_at_t.tracked_objects:
            if obj.track_token in agent_token_to_idx:
                idx = agent_token_to_idx[obj.track_token]
                (lx, ly, lh) = transform_to_ego_centric(obj.center.x, obj.center.y, obj.center.heading, ego_x, ego_y, ego_heading)
                agent_tensor[idx, t_idx] = [lx, ly, lh, obj.velocity.magnitude()]
                agent_masks[idx, t_idx] = 1.0
    traffic_light_data = list(scenario.get_traffic_light_status_at_iteration(0))
    route_roadblock_ids = scenario.get_route_roadblock_ids()
    (map_tensor, map_features, map_masks) = build_rich_map_features(map_api=scenario.map_api, ref_pose=(ego_x, ego_y, ego_heading), radius=MAP_RADIUS, max_lanes=MAX_LANES, points_per_lane=POINTS_PER_LANE, route_roadblock_ids=route_roadblock_ids, traffic_light_data=traffic_light_data)
    agent_future_mask = agent_masks[:, past_steps + 1:].astype(np.bool_)
    future_counts = agent_future_mask.sum(axis=1)
    min_future_valid_steps = int(wm_cfg.get('wm_min_future_valid_steps', config['diffusion'].get('min_future_valid_steps', 1)))
    agent_valid = agent_masks[:, past_steps].astype(np.bool_) & (future_counts >= max(1, min_future_valid_steps))
    agent_future_mask = agent_future_mask & agent_valid[:, None]
    risk_npc_count = min(MAX_AGENTS, max(1, int(wm_cfg.get('wm_npc_count', diff_cfg.get('predicted_npc_count', MAX_AGENTS)))))
    risk_agent_future_mask = agent_future_mask.copy()
    risk_agent_future_mask[risk_npc_count:] = False
    risk = compute_risk_labels(ego_future=ego_tensor[past_steps + 1:], agent_future=agent_tensor[:, past_steps + 1:, :], agent_mask_future=risk_agent_future_mask, dt=sample_rate, ttc_threshold=wm_cfg.get('wm_ttc_threshold', 3.0), collision_distance=wm_cfg.get('wm_collision_distance', 2.0), collision_distance_scale=wm_cfg.get('wm_collision_distance_scale', 2.0))
    risk_labels = np.array([risk['collision_risk']], dtype=np.float32)
    return {'scenario_name': scenario.scenario_name, 'ego_traj': ego_tensor.astype(np.float32), 'ego_route': build_ego_route_from_trajectory(ego_tensor, past_steps, future_steps), 'agent_traj': agent_tensor.astype(np.float32), 'agent_mask': agent_masks.astype(np.bool_), 'map_lanes': map_tensor.astype(np.float32), 'map_features': map_features.astype(np.float32), 'map_mask': map_masks.astype(np.bool_), 'risk_labels': risk_labels, 'risk_npc_count': np.array(risk_npc_count, dtype=np.int64)}

def _extract_nuplan_scenario_job(scenario: AbstractScenario, past_seconds: float, future_seconds: float, sample_rate: float) -> Dict[str, Any]:
    try:
        data_dict = extract_scenario_data(scenario, past_seconds=past_seconds, future_seconds=future_seconds, sample_rate=sample_rate)
        return {'item_name': str(scenario.token), 'data': data_dict, 'error': None}
    except Exception as exc:
        return {'item_name': str(scenario.token), 'data': None, 'error': str(exc)}

def _score_nuplan_scenario_motion_job(scenario: AbstractScenario, past_seconds: float, future_seconds: float, sample_rate: float, max_agents: int, top_agent_fraction: float) -> Dict[str, Any]:
    try:
        motion_summary = _compute_scenario_npc_motion_summary(scenario=scenario, past_seconds=past_seconds, future_seconds=future_seconds, sample_rate=sample_rate, max_agents=max_agents, top_agent_fraction=top_agent_fraction)
        return {'item_name': str(scenario.token), 'summary': motion_summary, 'error': None}
    except Exception as exc:
        return {'item_name': str(scenario.token), 'summary': None, 'error': str(exc)}

class NuPlanProcessor:
    _SPLIT_DB_KEYS = {'train': ('nuplan_train_db_dir', 'nuplan_train'), 'val': ('nuplan_val_db_dir', 'nuplan_val'), 'test': ('nuplan_test_db_dir', 'nuplan_test')}

    def __init__(self, dataset_dir: Path | str | None=None, split: str='train'):
        if split not in self._SPLIT_DB_KEYS:
            raise ValueError(f'unknown split: {split}; expect one of {list(self._SPLIT_DB_KEYS)}')
        self.config = load_config()
        self.num_workers = int(os.environ.get('DIFFSCENARIO_NUM_WORKERS', self.config.get('num_workers', os.cpu_count() or 1)))
        data_cfg = self.config['data']
        self.dataset_dir = Path(dataset_dir).expanduser() if dataset_dir is not None else resolve_project_path(data_cfg['nuplan_raw_dataset_dir'])
        (db_key, out_subdir) = self._SPLIT_DB_KEYS[split]
        if db_key not in data_cfg:
            raise KeyError(f"config.yaml 的 data 分组缺少 '{db_key}' 键, 无法处理 {split} 划分的 nuPlan 数据")
        self._resume_processed_data = os.environ.get('DIFFSCENARIO_RESUME_PROCESSED_DATA', '0').lower() in {'1', 'true', 'yes', 'on'}
        self.saved_dir_path = resolve_project_path(data_cfg['data_dir']) / out_subdir
        if self.saved_dir_path.exists():
            if data_cfg['overwriting_processed_data'] and (not self._resume_processed_data):
                print(f'[warn]删除并覆盖已处理的数据: {self.saved_dir_path}')
                shutil.rmtree(self.saved_dir_path)
            else:
                print(f'[warn]继续写入数据, 可能会覆盖已有数据: {self.saved_dir_path}')
        self.saved_dir_path.mkdir(parents=True, exist_ok=True)
        self.dataset: List[Dict[str, Any]] = []
        self.output_names: List[str] = []
        self.split = split
        self.map_root = os.environ.get('DIFFSCENARIO_NUPLAN_MAPS_DIR', data_cfg['nuplan_maps_dir'])
        self.db_dir = data_cfg[db_key]
        self.past_seconds = data_cfg['past_seconds']
        self.future_seconds = data_cfg['future_seconds']
        self.sample_rate = data_cfg['sample_rate']
        self.max_agents = int(data_cfg['max_agents'])
        split_upper = split.upper()
        self._subset_seed = int(os.environ.get(f'DIFFSCENARIO_NUPLAN_SUBSET_SEED_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_SUBSET_SEED', data_cfg.get('nuplan_subset_seed', 2026))))
        self._selection_policy = str(os.environ.get(f'DIFFSCENARIO_NUPLAN_SELECTION_POLICY_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_SELECTION_POLICY', data_cfg.get('nuplan_selection_policy', 'deterministic_random_per_type')))).strip()
        self._high_motion_filter_enabled = _parse_bool(os.environ.get(f'DIFFSCENARIO_NUPLAN_HIGH_MOTION_FILTER_ENABLED_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_HIGH_MOTION_FILTER_ENABLED', data_cfg.get('nuplan_high_motion_filter_enabled', False))), default=False)
        if self._selection_policy == 'npc_motion_top_fraction':
            self._high_motion_filter_enabled = True
        self._scenario_filter_name = str(data_cfg.get('nuplan_scenario_filter_name', 'training_scenarios.yaml'))
        filter_num_raw = os.environ.get(f'DIFFSCENARIO_NUPLAN_FILTER_NUM_SCENARIOS_PER_TYPE_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_FILTER_NUM_SCENARIOS_PER_TYPE', data_cfg.get('nuplan_scenario_filter_num_scenarios_per_type')))
        self._scenario_filter_num_scenarios_per_type = None if filter_num_raw is None or str(filter_num_raw).strip().lower() in {'', 'null', 'none'} else int(filter_num_raw)
        self._scenario_filter_shuffle = _parse_bool(os.environ.get(f'DIFFSCENARIO_NUPLAN_FILTER_SHUFFLE_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_FILTER_SHUFFLE', data_cfg.get('nuplan_scenario_filter_shuffle', False))), default=False)
        self._npc_motion_top_fraction = float(os.environ.get(f'DIFFSCENARIO_NUPLAN_NPC_MOTION_TOP_FRACTION_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_NPC_MOTION_TOP_FRACTION', data_cfg.get('nuplan_npc_motion_top_fraction', DEFAULT_NPC_MOTION_TOP_FRACTION))))
        if not 0.0 < self._npc_motion_top_fraction <= 1.0:
            raise ValueError('data.nuplan_npc_motion_top_fraction must be in (0, 1]')
        self._npc_motion_score_top_agent_fraction = float(data_cfg.get('nuplan_npc_motion_score_top_agent_fraction', DEFAULT_NPC_MOTION_SCORE_TOP_AGENT_FRACTION))
        if not 0.0 < self._npc_motion_score_top_agent_fraction <= 1.0:
            raise ValueError('data.nuplan_npc_motion_score_top_agent_fraction must be in (0, 1]')
        per_type_split_key = f'nuplan_num_scenarios_per_type_{split}'
        self.num_scenarios_per_type = int(os.environ.get(f'DIFFSCENARIO_NUPLAN_NUM_SCENARIOS_PER_TYPE_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_NUM_SCENARIOS_PER_TYPE', data_cfg.get(per_type_split_key, data_cfg.get('nuplan_num_scenarios_per_type', 500)))))
        self._db_file_limit = int(os.environ.get(f'DIFFSCENARIO_NUPLAN_DB_FILE_LIMIT_{split_upper}', os.environ.get('DIFFSCENARIO_NUPLAN_DB_FILE_LIMIT', data_cfg.get('nuplan_db_file_limit', 0))))
        self._builder_use_process_pool = os.environ.get('DIFFSCENARIO_NUPLAN_BUILDER_USE_PROCESS_POOL', str(data_cfg.get('nuplan_builder_use_process_pool', True))).lower() in {'1', 'true', 'yes', 'on'}
        self._extraction_executor = str(os.environ.get('DIFFSCENARIO_NUPLAN_EXTRACTION_EXECUTOR', data_cfg.get('nuplan_extraction_executor', 'process'))).lower()
        self._flush_interval = int(data_cfg.get('nuplan_save_flush_interval', 1000))
        self._saved_count = 0
        print(f'[NuPlanProcessor] split={split} db_dir={self.db_dir} -> {self.saved_dir_path} | policy={self._selection_policy} seed={self._subset_seed}')

    def add_item(self, item_name: str, data: Mapping[str, Any]) -> None:
        self.output_names.append(str(item_name))
        self.dataset.append(dict(data))
        if self._flush_interval > 0 and len(self.dataset) >= self._flush_interval:
            self._flush_buffer()

    def _flush_buffer(self) -> None:
        if not self.dataset:
            return
        for (item_name, data) in zip(self.output_names, self.dataset):
            np.savez_compressed(self.saved_dir_path / f'{item_name}.npz', **data)
        self._saved_count += len(self.dataset)
        print(f'[NuPlanProcessor] flushed {len(self.dataset)} items (cumulative {self._saved_count}) -> {self.saved_dir_path}')
        self.dataset.clear()
        self.output_names.clear()

    def save(self) -> None:
        self._flush_buffer()
        print(f'Processed dataset saved to: {self.saved_dir_path} (total {self._saved_count} items) Successfully!')

    def _get_db_files(self) -> List[str]:
        files = sorted((os.path.join(self.db_dir, file_name) for file_name in os.listdir(self.db_dir) if file_name.endswith('.db')))
        limit = self._db_file_limit
        if limit and limit > 0:
            files = files[:limit]
        return files

    def build_scenarios(self) -> List[AbstractScenario]:
        db_files = self._get_db_files()
        print(f'找到 {len(db_files)} 个数据库文件，正在初始化 Builder...')
        resume_manifest = self._load_resume_selected_manifest()
        builder = NuPlanScenarioBuilder(data_root=str(self.dataset_dir), map_root=self.map_root, sensor_root=None, db_files=db_files, map_version='nuplan-maps-v1.0', vehicle_parameters=get_pacifica_parameters())
        scenario_filter_dir = Path(self.config['data']['nuplan_scenario_filter_dir_abs_path'])
        if not scenario_filter_dir.is_absolute():
            scenario_filter_dir = PROJECT_ROOT / scenario_filter_dir
        filter_num_override = 'null' if self._scenario_filter_num_scenarios_per_type is None else str(self._scenario_filter_num_scenarios_per_type)
        with initialize_config_dir(config_dir=str(scenario_filter_dir)):
            cfg = compose(config_name=self._scenario_filter_name, overrides=[f'num_scenarios_per_type={filter_num_override}', f'shuffle={str(self._scenario_filter_shuffle).lower()}'])
            scenario_filter = instantiate(cfg)
        if resume_manifest is not None:
            scenario_tokens = resume_manifest['scenario_tokens']
            log_names = resume_manifest['log_names']
            scenario_filter = replace(scenario_filter, scenario_tokens=scenario_tokens, log_names=log_names, num_scenarios_per_type=None, limit_total_scenarios=None, shuffle=False)
            print(f'[NuPlanProcessor] resume manifest token filter: tokens={len(scenario_tokens)} logs={len(log_names)}')
        print(f'ScenarioFilter(types={scenario_filter.scenario_types}, tokens={(len(scenario_filter.scenario_tokens) if scenario_filter.scenario_tokens else 0)}, logs={(len(scenario_filter.log_names) if scenario_filter.log_names else 0)}, per_type={scenario_filter.num_scenarios_per_type}, shuffle={scenario_filter.shuffle})')
        worker = SingleMachineParallelExecutor(use_process_pool=self._builder_use_process_pool, max_workers=self.num_workers)
        return builder.get_scenarios(scenario_filter, worker)

    def _load_resume_selected_manifest(self) -> Dict[str, Any] | None:
        if not self._resume_processed_data:
            return None
        manifest_path = self.saved_dir_path / 'selected_scenarios.json'
        if not manifest_path.exists():
            return None
        try:
            with manifest_path.open('r', encoding='utf-8') as f:
                payload = json.load(f)
        except Exception as exc:
            print(f'[warn]无法读取 resume manifest {manifest_path}: {exc}; 将回退到完整过滤流程')
            return None
        if payload.get('split') != self.split:
            print(f"[warn]resume manifest split={payload.get('split')} 与当前 split={self.split} 不一致, 忽略")
            return None
        scenario_tokens = payload.get('scenario_tokens') or []
        if not scenario_tokens:
            scenarios = payload.get('scenarios') or []
            scenario_tokens = [[entry['log_name'], entry['scenario_token']] for entry in scenarios if 'log_name' in entry and 'scenario_token' in entry]
        if not scenario_tokens:
            print(f'[warn]resume manifest {manifest_path} 不含 scenario token, 忽略')
            return None
        log_names = payload.get('log_names') or sorted({str(item[0]) for item in scenario_tokens})
        return {'scenario_tokens': [str(item[1]) for item in scenario_tokens], 'log_names': [str(name) for name in log_names]}

    @staticmethod
    def _scenario_sort_key(scenario: AbstractScenario) -> tuple[str, str, str]:
        return (str(scenario.scenario_type), str(scenario.log_name), str(scenario.token))

    def _scenario_manifest_entry(self, scenario: AbstractScenario, extra: Mapping[str, Any] | None=None) -> Dict[str, Any]:
        entry: Dict[str, Any] = {'split': self.split, 'scenario_type': str(scenario.scenario_type), 'scenario_token': str(scenario.token), 'log_name': str(scenario.log_name), 'seed': self._subset_seed, 'sampling_policy': self._selection_policy}
        if extra:
            entry.update(dict(extra))
        return entry

    def _save_selected_scenarios_manifest(self, scenarios: List[AbstractScenario], total_scenarios: int, candidate_counts_by_type: Mapping[str, int], policy_details: Mapping[str, Any], entry_extras: Mapping[str, Mapping[str, Any]] | None=None, compatibility_filename: str='selected_scenario_log_names.json') -> None:
        entry_extras = entry_extras or {}
        sorted_scenarios = sorted(scenarios, key=self._scenario_sort_key)
        scenario_entries = [self._scenario_manifest_entry(scenario, entry_extras.get(str(scenario.token))) for scenario in sorted_scenarios]
        selected_counts_by_type: Dict[str, int] = defaultdict(int)
        for entry in scenario_entries:
            selected_counts_by_type[str(entry['scenario_type'])] += 1
        log_names = sorted({entry['log_name'] for entry in scenario_entries})
        scenario_tokens = [[entry['log_name'], entry['scenario_token']] for entry in scenario_entries]
        payload = {'split': self.split, 'seed': self._subset_seed, 'sampling_policy': self._selection_policy, 'num_scenarios_per_type': self.num_scenarios_per_type, 'total_candidate_scenarios': total_scenarios, 'num_selected_scenarios': len(scenario_entries), 'num_selected_log_names': len(log_names), 'candidate_counts_by_type': dict(sorted(candidate_counts_by_type.items())), 'selected_counts_by_type': dict(sorted(selected_counts_by_type.items())), 'selection': dict(policy_details), 'log_names': log_names, 'scenario_tokens': scenario_tokens, 'scenarios': scenario_entries}
        output_path = self.saved_dir_path / 'selected_scenarios.json'
        with output_path.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(f'已保存 deterministic subset manifest: {output_path}')
        compatibility_path = self.saved_dir_path / compatibility_filename
        with compatibility_path.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write('\n')

    def _select_scenarios_deterministic_random(self, scenarios: List[AbstractScenario]) -> List[AbstractScenario]:
        grouped: Dict[str, List[AbstractScenario]] = defaultdict(list)
        for scenario in sorted(scenarios, key=self._scenario_sort_key):
            grouped[str(scenario.scenario_type)].append(scenario)
        candidate_counts_by_type = {scenario_type: len(items) for (scenario_type, items) in sorted(grouped.items())}
        selected: List[AbstractScenario] = []
        for (scenario_type, items) in sorted(grouped.items()):
            if self.num_scenarios_per_type > 0 and len(items) > self.num_scenarios_per_type:
                rng = random.Random(_stable_sample_seed(self._subset_seed, self.split, scenario_type))
                selected_for_type = rng.sample(items, self.num_scenarios_per_type)
            else:
                selected_for_type = list(items)
            selected.extend(selected_for_type)
        selected = sorted(selected, key=self._scenario_sort_key)
        print(f'按 scenario_type 确定性随机采样: seed={self._subset_seed}, per_type={self.num_scenarios_per_type}, selected={len(selected)}/{len(scenarios)}')
        self._save_selected_scenarios_manifest(scenarios=selected, total_scenarios=len(scenarios), candidate_counts_by_type=candidate_counts_by_type, policy_details={'policy': 'deterministic_random_per_type', 'seed': self._subset_seed, 'per_type_limit': self.num_scenarios_per_type, 'high_motion_filter_enabled': False, 'scenario_filter_name': self._scenario_filter_name, 'scenario_filter_num_scenarios_per_type': self._scenario_filter_num_scenarios_per_type, 'scenario_filter_shuffle': self._scenario_filter_shuffle})
        return selected

    def _select_scenarios_by_policy(self, scenarios: List[AbstractScenario]) -> List[AbstractScenario]:
        if self._high_motion_filter_enabled:
            return self._select_scenarios_by_npc_motion(scenarios)
        if self._selection_policy != 'deterministic_random_per_type':
            raise ValueError('data.nuplan_selection_policy must be one of: deterministic_random_per_type, npc_motion_top_fraction')
        return self._select_scenarios_deterministic_random(scenarios)

    def _select_scenarios_by_npc_motion(self, scenarios: List[AbstractScenario]) -> List[AbstractScenario]:
        if self._npc_motion_top_fraction >= 1.0:
            scored_scenarios = [(scenario, {'score': 0.0, 'top_agent_mean': 0.0, 'max': 0.0, 'mean': 0.0, 'num_candidate_npcs': 0.0, 'num_scored_npcs': 0.0}) for scenario in scenarios]
            self._save_selected_scenario_log_names(scored_scenarios=scored_scenarios, total_scenarios=len(scenarios), scoring_failures=0)
            return scenarios
        scored_scenarios: List[tuple[AbstractScenario, Dict[str, float]]] = []
        scoring_failures = 0
        max_workers = min(len(scenarios), self.num_workers)
        scenario_iter = iter(scenarios)
        max_pending = max_workers * 2
        pending: Dict[Any, AbstractScenario] = {}
        score_executor_cls = ProcessPoolExecutor if self._extraction_executor == 'process' else ThreadPoolExecutor
        with score_executor_cls(max_workers=max_workers) as executor:

            def submit_next() -> bool:
                try:
                    scenario = next(scenario_iter)
                except StopIteration:
                    return False
                future = executor.submit(_score_nuplan_scenario_motion_job, scenario, self.past_seconds, self.future_seconds, self.sample_rate, self.max_agents, self._npc_motion_score_top_agent_fraction)
                pending[future] = scenario
                return True
            for _ in range(min(max_pending, len(scenarios))):
                submit_next()
            with tqdm(total=len(scenarios), desc='score NPC motion') as progress_bar:
                while pending:
                    (done, _) = wait(set(pending), return_when=FIRST_COMPLETED)
                    for future in done:
                        scenario = pending.pop(future)
                        result = future.result()
                        if result.get('error') is not None:
                            scoring_failures += 1
                            print(f"计算场景 {result['item_name']} 的 NPC 移动距离失败，跳过。错误信息: {result['error']}")
                        else:
                            scored_scenarios.append((scenario, result['summary']))
                        progress_bar.update(1)
                        submit_next()
        if not scored_scenarios:
            print('没有成功计算 NPC 移动距离的 nuPlan 场景')
            return []
        scored_scenarios.sort(key=lambda item: item[1]['score'], reverse=True)
        keep_count = max(1, math.ceil(len(scored_scenarios) * self._npc_motion_top_fraction))
        selected_scenarios = scored_scenarios[:keep_count]
        threshold = selected_scenarios[-1][1]['score']
        print(f'按 NPC 移动距离筛选: 保留前 {self._npc_motion_top_fraction:.0%} ({len(selected_scenarios)}/{len(scored_scenarios)}), 场景分数阈值={threshold:.2f}m, 评分失败={scoring_failures}')
        self._save_selected_scenario_log_names(scored_scenarios=selected_scenarios, total_scenarios=len(scenarios), scoring_failures=scoring_failures)
        return [scenario for (scenario, _) in selected_scenarios]

    def _save_selected_scenario_log_names(self, scored_scenarios: List[tuple[AbstractScenario, Dict[str, float]]], total_scenarios: int, scoring_failures: int) -> None:
        scenario_entries = [{'split': self.split, 'log_name': str(scenario.log_name), 'scenario_token': str(scenario.token), 'scenario_type': str(scenario.scenario_type), 'seed': self._subset_seed, 'sampling_policy': 'npc_motion_top_fraction', 'npc_motion_score_m': float(motion_summary['score']), 'npc_motion_top_agent_mean_m': float(motion_summary['top_agent_mean']), 'npc_motion_max_m': float(motion_summary['max']), 'npc_motion_mean_m': float(motion_summary['mean']), 'num_candidate_npcs': int(motion_summary['num_candidate_npcs']), 'num_scored_npcs': int(motion_summary['num_scored_npcs'])} for (scenario, motion_summary) in scored_scenarios]
        log_names = sorted({entry['log_name'] for entry in scenario_entries})
        scenario_tokens = [[entry['log_name'], entry['scenario_token']] for entry in scenario_entries]
        output_path = self.saved_dir_path / 'selected_scenario_log_names.json'
        payload = {'split': self.split, 'total_scenarios_before_npc_motion_filter': total_scenarios, 'num_selected_scenarios': len(scenario_entries), 'num_selected_log_names': len(log_names), 'scoring_failures': scoring_failures, 'selection': {'npc_motion_top_fraction': self._npc_motion_top_fraction, 'npc_motion_score_top_agent_fraction': self._npc_motion_score_top_agent_fraction, 'metric': 'mean_top_agent_path_length_m_of_initial_nearest_vehicle_npcs_within_saved_agent_slots'}, 'log_names': log_names, 'scenario_tokens': scenario_tokens, 'scenarios': scenario_entries}
        with output_path.open('w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(f'已保存筛选后的 scenario log names: {output_path}')
        candidate_counts_by_type: Dict[str, int] = defaultdict(int)
        selected_counts_by_type: Dict[str, int] = defaultdict(int)
        for entry in scenario_entries:
            candidate_counts_by_type[str(entry['scenario_type'])] += 1
            selected_counts_by_type[str(entry['scenario_type'])] += 1
        manifest_payload = {'split': self.split, 'seed': self._subset_seed, 'sampling_policy': 'npc_motion_top_fraction', 'num_scenarios_per_type': self.num_scenarios_per_type, 'total_candidate_scenarios': total_scenarios, 'num_selected_scenarios': len(scenario_entries), 'num_selected_log_names': len(log_names), 'candidate_counts_by_type': dict(sorted(candidate_counts_by_type.items())), 'selected_counts_by_type': dict(sorted(selected_counts_by_type.items())), 'selection': payload['selection'], 'log_names': log_names, 'scenario_tokens': scenario_tokens, 'scenarios': scenario_entries}
        selected_manifest_path = self.saved_dir_path / 'selected_scenarios.json'
        with selected_manifest_path.open('w', encoding='utf-8') as f:
            json.dump(manifest_payload, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(f'已保存 selected_scenarios manifest: {selected_manifest_path}')

    def extract_scenario(self, scenario: AbstractScenario) -> Dict[str, Any]:
        return extract_scenario_data(scenario, past_seconds=self.past_seconds, future_seconds=self.future_seconds, sample_rate=self.sample_rate)

    def process_multiprocess(self):
        self.dataset = []
        self.output_names = []
        scenarios = self.build_scenarios()
        print(f'经过 nuPlan 过滤，共得到 {len(scenarios)} 个 Scenario。')
        if not scenarios:
            print('没有可处理的 nuPlan 场景')
            return
        scenarios = self._select_scenarios_by_policy(scenarios)
        if not scenarios:
            print('nuPlan 场景选择后没有可处理的场景')
            return
        if self._resume_processed_data:
            existing_tokens = {path.stem for path in self.saved_dir_path.glob('*.npz')}
            if existing_tokens:
                before = len(scenarios)
                scenarios = [scenario for scenario in scenarios if str(scenario.token) not in existing_tokens]
                self._saved_count = len(existing_tokens)
                print(f'[NuPlanProcessor] resume enabled: skip existing {len(existing_tokens)} / selected {before}; remaining {len(scenarios)}')
            if not scenarios:
                print('所有已选择场景均已存在, 跳过提取。')
                return
        print(f'开始并行提取 {len(scenarios)} 个已选择 nuPlan Scenario 的特征...')
        max_workers = min(len(scenarios), self.num_workers)
        if self._extraction_executor not in {'thread', 'process', 'sequential'}:
            raise ValueError('data.nuplan_extraction_executor must be one of: thread, process, sequential')
        print(f'使用 {self._extraction_executor} executor 处理, max_workers={max_workers}...')
        success_count = 0
        fail_count = 0
        if self._extraction_executor == 'sequential':
            result_iter = (_extract_nuplan_scenario_job(scenario, self.past_seconds, self.future_seconds, self.sample_rate) for scenario in tqdm(scenarios, desc='extract nuPlan scenarios'))
            for result in result_iter:
                if result.get('error') is not None:
                    fail_count += 1
                    print(f"提取场景 {result['item_name']} 失败，跳过。错误信息: {result['error']}")
                    continue
                self.add_item(result['item_name'], result['data'])
                success_count += 1
        else:
            executor_cls = ThreadPoolExecutor if self._extraction_executor == 'thread' else ProcessPoolExecutor
            with executor_cls(max_workers=max_workers) as executor:
                if self._extraction_executor == 'process':
                    scenario_iter = iter(scenarios)
                    max_pending = max_workers * 2
                    pending = set()

                    def submit_next() -> bool:
                        try:
                            scenario = next(scenario_iter)
                        except StopIteration:
                            return False
                        pending.add(executor.submit(_extract_nuplan_scenario_job, scenario, self.past_seconds, self.future_seconds, self.sample_rate))
                        return True
                    for _ in range(min(max_pending, len(scenarios))):
                        submit_next()
                    with tqdm(total=len(scenarios), desc='extract nuPlan scenarios') as progress_bar:
                        while pending:
                            (done, pending) = wait(pending, return_when=FIRST_COMPLETED)
                            for future in done:
                                result = future.result()
                                if result.get('error') is not None:
                                    fail_count += 1
                                    print(f"提取场景 {result['item_name']} 失败，跳过。错误信息: {result['error']}")
                                else:
                                    self.add_item(result['item_name'], result['data'])
                                    success_count += 1
                                progress_bar.update(1)
                                submit_next()
                    print(f'[NuPlanProcessor] ProcessPool bounded submit: max_pending={max_pending}')
                else:
                    futures = [executor.submit(_extract_nuplan_scenario_job, scenario, self.past_seconds, self.future_seconds, self.sample_rate) for scenario in scenarios]
                    for future in tqdm(as_completed(futures), total=len(futures), desc='extract nuPlan scenarios'):
                        result = future.result()
                        if result.get('error') is not None:
                            fail_count += 1
                            print(f"提取场景 {result['item_name']} 失败，跳过。错误信息: {result['error']}")
                            continue
                        self.add_item(result['item_name'], result['data'])
                        success_count += 1
        print(f'所有 nuPlan 数据并行提取完毕，待统一保存: 成功 {success_count}, 失败 {fail_count}')

def process_split(split: str) -> None:
    processor = NuPlanProcessor(split=split)
    processor.process_multiprocess()
    processor.save()

def process_splits(splits: list[str]) -> None:
    for split in splits:
        process_split(split)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='处理 nuPlan 数据集 (train/val/test)')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'], help='要处理的 nuPlan 划分')
    args = parser.parse_args()
    process_split(args.split)
if __name__ == '__main__':
    main()
