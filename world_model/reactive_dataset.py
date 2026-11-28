from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from dataset_process.npz_files import find_scene_npz_files
from dataset_process.trajectory_representation import REP_XY_COS_SIN, REP_XY_HEADING_SPEED, convert_representation
from world_model.risk_labels import compute_risk_labels
from world_model.route_features import DEFAULT_MAX_ROUTE_LANES, extract_route_lanes
REACTIVE_CACHE_VERSION = 1
REACTIVE_CACHE_META_FILENAME = 'meta.json'
REACTIVE_CACHE_ARRAY_KEYS = ('ego_traj', 'agent_traj', 'agent_mask', 'map_features', 'map_mask', 'risk_label')

def reactive_dataset_params(*, past_steps: int=20, future_steps: int=80, context_agents: int=32, npc_count: int=4, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=16, max_route_lanes: int=DEFAULT_MAX_ROUTE_LANES, dt: float=0.1, ttc_threshold: float=3.0, collision_distance: float=2.0, collision_distance_scale: float=2.0, min_future_valid_steps: int=32) -> dict:
    return {'past_steps': int(past_steps), 'future_steps': int(future_steps), 'context_agents': int(context_agents), 'npc_count': int(npc_count), 'max_lanes': int(max_lanes), 'points_per_lane': int(points_per_lane), 'map_feature_dim': int(map_feature_dim), 'max_route_lanes': int(max_route_lanes), 'dt': float(dt), 'ttc_threshold': float(ttc_threshold), 'collision_distance': float(collision_distance), 'collision_distance_scale': float(collision_distance_scale), 'min_future_valid_steps': int(min_future_valid_steps)}

def select_npc_slots(agent_traj: np.ndarray, agent_mask: np.ndarray, *, past_steps: int, future_steps: int, npc_count: int, min_future_valid_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = int(past_steps)
    future_slice = slice(t0 + 1, t0 + 1 + int(future_steps))
    k = int(npc_count)
    total_steps = agent_traj.shape[1]
    future_counts = agent_mask[:, future_slice].astype(bool, copy=False).sum(axis=1)
    eligible = agent_mask[:, t0].astype(bool, copy=False) & (future_counts >= int(min_future_valid_steps))
    selected = np.flatnonzero(eligible)[:k]
    npc_traj = np.zeros((k, total_steps, agent_traj.shape[2]), dtype=agent_traj.dtype)
    npc_mask = np.zeros((k, agent_mask.shape[1]), dtype=bool)
    if selected.size > 0:
        npc_traj[:selected.size] = agent_traj[selected]
        npc_mask[:selected.size] = agent_mask[selected].astype(bool, copy=False)
    npc_valid = npc_mask[:, t0]
    return (npc_traj, npc_mask, npc_valid)

def compute_reactive_risk_label(ego_future_raw: np.ndarray, npc_future_raw: np.ndarray, npc_future_valid: np.ndarray, *, dt: float, ttc_threshold: float, collision_distance: float, collision_distance_scale: float) -> np.ndarray:
    risk = compute_risk_labels(ego_future=ego_future_raw, agent_future=npc_future_raw, agent_mask_future=npc_future_valid, dt=dt, ttc_threshold=ttc_threshold, collision_distance=collision_distance, collision_distance_scale=collision_distance_scale)
    return np.array([risk['collision_risk']], dtype=np.float32)

def _fit_agent_axis(array: np.ndarray, target_agents: int) -> np.ndarray:
    if array.shape[0] == target_agents:
        return array
    fitted = np.zeros((target_agents, *array.shape[1:]), dtype=array.dtype)
    count = min(target_agents, array.shape[0])
    if count > 0:
        fitted[:count] = array[:count]
    return fitted

def _fit_feature_dim(array: np.ndarray, target_dim: int) -> np.ndarray:
    current_dim = array.shape[-1]
    if current_dim == target_dim:
        return array
    if current_dim > target_dim:
        return array[..., :target_dim]
    fitted = np.zeros((*array.shape[:-1], target_dim), dtype=array.dtype)
    fitted[..., :current_dim] = array
    return fitted

def build_reactive_sample(*, ego_traj: np.ndarray, agent_traj: np.ndarray, agent_mask: np.ndarray, map_features: np.ndarray, map_mask: np.ndarray, risk_label: np.ndarray | None, past_steps: int, future_steps: int, context_agents: int, npc_count: int, map_feature_dim: int, max_route_lanes: int, min_future_valid_steps: int, dt: float, ttc_threshold: float, collision_distance: float, collision_distance_scale: float) -> dict:
    t0 = int(past_steps)
    total_future = int(future_steps)
    future_slice = slice(t0 + 1, t0 + 1 + total_future)
    if ego_traj.shape[0] < t0 + 1 + total_future:
        raise ValueError(f'ego_traj length {ego_traj.shape[0]} is shorter than {t0 + 1 + total_future} required steps')
    if ego_traj.shape[-1] != 4 or agent_traj.shape[-1] != 4:
        raise ValueError('raw trajectories must be x,y,heading,speed with 4 channels')
    ego_history_np = ego_traj[:t0 + 1]
    ego_future_raw_np = ego_traj[future_slice]
    ego_future_speed_np = ego_future_raw_np[..., 3]
    (npc_traj, npc_mask_full, npc_valid_np) = select_npc_slots(agent_traj, agent_mask, past_steps=t0, future_steps=total_future, npc_count=npc_count, min_future_valid_steps=min_future_valid_steps)
    npc_history_np = npc_traj[:, :t0 + 1, :]
    npc_future_raw_np = npc_traj[:, future_slice, :]
    npc_future_valid_np = npc_mask_full[:, future_slice].astype(bool, copy=False)
    if risk_label is None:
        risk_np = compute_reactive_risk_label(ego_future_raw_np, npc_future_raw_np, npc_future_valid_np, dt=dt, ttc_threshold=ttc_threshold, collision_distance=collision_distance, collision_distance_scale=collision_distance_scale)
    else:
        risk_np = np.asarray(risk_label, dtype=np.float32).reshape(1)
    agent_traj_fit = _fit_agent_axis(agent_traj, int(context_agents))
    agent_mask_fit = _fit_agent_axis(agent_mask, int(context_agents))
    agent_history_np = agent_traj_fit[:, :t0 + 1, :]
    agent_valid_np = agent_mask_fit[:, t0].astype(bool, copy=False)
    map_lanes_np = _fit_feature_dim(map_features, int(map_feature_dim))
    ego_future_raw_t = torch.from_numpy(np.ascontiguousarray(ego_future_raw_np))
    ego_future_t = convert_representation(ego_future_raw_t, source=REP_XY_HEADING_SPEED, target=REP_XY_COS_SIN, channel_dim=-1).T.contiguous()
    npc_future_raw_t = torch.from_numpy(np.ascontiguousarray(npc_future_raw_np))
    npc_future_mask_t = torch.from_numpy(np.ascontiguousarray(npc_future_valid_np))
    npc_future_t = convert_representation(npc_future_raw_t, source=REP_XY_HEADING_SPEED, target=REP_XY_COS_SIN, channel_dim=-1)
    npc_future_t = npc_future_t * npc_future_mask_t.unsqueeze(-1).to(npc_future_t.dtype)
    npc_future_t = npc_future_t.permute(0, 2, 1).contiguous()
    map_features_t = torch.from_numpy(np.ascontiguousarray(map_features)).unsqueeze(0)
    map_mask_t = torch.from_numpy(np.ascontiguousarray(map_mask.astype(bool)))
    (route_lanes_t, route_mask_t) = extract_route_lanes(map_features_t, map_mask_t.unsqueeze(0), max_route_lanes=max_route_lanes)
    return {'ego_history': torch.from_numpy(np.ascontiguousarray(ego_history_np)).to(torch.float32).T.contiguous(), 'ego_future': ego_future_t.to(torch.float32), 'ego_future_speed': torch.from_numpy(np.ascontiguousarray(ego_future_speed_np)).to(torch.float32), 'agent_history': torch.from_numpy(np.ascontiguousarray(agent_history_np)).to(torch.float32).permute(0, 2, 1).contiguous(), 'agent_mask': torch.from_numpy(np.ascontiguousarray(agent_valid_np)), 'npc_history': torch.from_numpy(np.ascontiguousarray(npc_history_np)).to(torch.float32).permute(0, 2, 1).contiguous(), 'npc_valid': torch.from_numpy(np.ascontiguousarray(npc_valid_np)), 'npc_future': npc_future_t.to(torch.float32), 'npc_future_mask': npc_future_mask_t, 'map_lanes': torch.from_numpy(np.ascontiguousarray(map_lanes_np)).to(torch.float32), 'map_mask': map_mask_t, 'route_lanes': route_lanes_t[0].to(torch.float32), 'route_mask': route_mask_t[0], 'risk_label': torch.from_numpy(np.ascontiguousarray(risk_np)).to(torch.float32)}

class ReactiveWorldModelDataset(Dataset):

    def __init__(self, data_dir: str | Path | None=None, cache_dir: str | Path | None=None, past_steps: int=20, future_steps: int=80, context_agents: int=32, npc_count: int=4, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=16, max_route_lanes: int=DEFAULT_MAX_ROUTE_LANES, dt: float=0.1, ttc_threshold: float=3.0, collision_distance: float=2.0, collision_distance_scale: float=2.0, min_future_valid_steps: int=32, max_samples: int | None=None, subset_seed: int=2026):
        super().__init__()
        if (data_dir is None) == (cache_dir is None):
            raise ValueError('exactly one of data_dir/cache_dir must be provided')
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.params = reactive_dataset_params(past_steps=past_steps, future_steps=future_steps, context_agents=context_agents, npc_count=npc_count, max_lanes=max_lanes, points_per_lane=points_per_lane, map_feature_dim=map_feature_dim, max_route_lanes=max_route_lanes, dt=dt, ttc_threshold=ttc_threshold, collision_distance=collision_distance, collision_distance_scale=collision_distance_scale, min_future_valid_steps=min_future_valid_steps)
        self.past_steps = self.params['past_steps']
        self.future_steps = self.params['future_steps']
        self.context_agents = self.params['context_agents']
        self.npc_count = self.params['npc_count']
        self.max_lanes = self.params['max_lanes']
        self.points_per_lane = self.params['points_per_lane']
        self.map_feature_dim = self.params['map_feature_dim']
        self.max_route_lanes = self.params['max_route_lanes']
        self.dt = self.params['dt']
        self.min_future_valid_steps = self.params['min_future_valid_steps']
        self.max_samples = None if max_samples is None else int(max_samples)
        self.subset_seed = int(subset_seed)
        self._cache_meta: dict | None = None
        self._cache_arrays: dict[str, np.ndarray] | None = None
        if self.data_dir is not None:
            self.file_list = find_scene_npz_files(self.data_dir)
            if len(self.file_list) == 0:
                raise ValueError(f'No .npz files found in {self.data_dir}')
            self._indices = self._build_subset_indices(len(self.file_list))
        else:
            assert self.cache_dir is not None
            self._load_cache_meta()
            self.file_list = []
            scene_count = int(self._cache_meta['scene_count'])
            self._indices = self._build_subset_indices(scene_count)

    def __len__(self) -> int:
        return len(self._indices)

    def _build_subset_indices(self, total: int) -> np.ndarray:
        if self.max_samples is None or self.max_samples >= total:
            return np.arange(total, dtype=np.int64)
        rng = np.random.default_rng(self.subset_seed)
        selected = rng.permutation(total)[:self.max_samples]
        return np.sort(selected).astype(np.int64)

    def _load_cache_meta(self) -> None:
        assert self.cache_dir is not None
        meta_path = self.cache_dir / REACTIVE_CACHE_META_FILENAME
        if not meta_path.exists():
            raise RuntimeError(f'reactive cache metadata is missing: {meta_path}. Run world_model.build_reactive_cache first.')
        import json
        with open(meta_path, 'r', encoding='utf-8') as file:
            meta = json.load(file)
        if int(meta.get('version', -1)) != REACTIVE_CACHE_VERSION:
            raise RuntimeError(f"reactive cache version mismatch: {meta.get('version')} vs {REACTIVE_CACHE_VERSION}")
        cached_params = meta.get('params', {})
        mismatched = {key: (cached_params.get(key), value) for (key, value) in self.params.items() if cached_params.get(key) != value}
        if mismatched:
            raise RuntimeError('reactive cache parameters do not match the dataset: ' + ', '.join((f'{key}: cache={cached!r} requested={requested!r}' for (key, (cached, requested)) in mismatched.items())))
        self._cache_meta = meta
        self._cache_arrays = {key: np.load(self.cache_dir / f'{key}.npy', mmap_mode='r') for key in REACTIVE_CACHE_ARRAY_KEYS}

    def _read_npz(self, index: int) -> dict:
        file_path = self.file_list[index]
        with np.load(file_path) as data:
            map_features = data['map_features'] if 'map_features' in data else data['map_lanes']
            return {'ego_traj': np.asarray(data['ego_traj'], dtype=np.float32), 'agent_traj': np.asarray(data['agent_traj'], dtype=np.float32), 'agent_mask': np.asarray(data['agent_mask'], dtype=bool), 'map_features': np.asarray(map_features, dtype=np.float32), 'map_mask': np.asarray(data['map_mask'], dtype=bool), 'risk_label': None}

    def _read_cache(self, index: int) -> dict:
        assert self._cache_arrays is not None
        return {key: np.array(array[index]) for (key, array) in self._cache_arrays.items()}

    def risk_label_values(self, limit: int | None=None) -> np.ndarray:
        indices = self._indices if limit is None else self._indices[:int(limit)]
        if self._cache_arrays is not None:
            return np.asarray(self._cache_arrays['risk_label'][indices], dtype=np.float32)
        values = np.empty((len(indices), 1), dtype=np.float32)
        for position in range(len(indices)):
            values[position] = self[position]['risk_label'].numpy()
        return values

    def _read_arrays(self, index: int) -> dict:
        scene_index = int(self._indices[index])
        if self.data_dir is not None:
            return self._read_npz(scene_index)
        return self._read_cache(scene_index)

    def _build_sample(self, arrays: dict) -> dict:
        return build_reactive_sample(ego_traj=arrays['ego_traj'], agent_traj=arrays['agent_traj'], agent_mask=arrays['agent_mask'], map_features=arrays['map_features'], map_mask=arrays['map_mask'], risk_label=arrays['risk_label'], past_steps=self.past_steps, future_steps=self.future_steps, context_agents=self.context_agents, npc_count=self.npc_count, map_feature_dim=self.map_feature_dim, max_route_lanes=self.max_route_lanes, min_future_valid_steps=self.min_future_valid_steps, dt=self.dt, ttc_threshold=self.params['ttc_threshold'], collision_distance=self.params['collision_distance'], collision_distance_scale=self.params['collision_distance_scale'])

    def __getitem__(self, index: int) -> dict:
        return self._build_sample(self._read_arrays(index))
