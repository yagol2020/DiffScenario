from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset
from dataset_process.normalizer import TrajectoryNormalizer
from dataset_process.map_arrays import repair_legacy_boundary_offsets
from dataset_process.npz_files import find_scene_npz_files
from dataset_process.trajectory_representation import REP_AGENT_LOCAL_DELTA_XY_COS_SIN, REP_XY_COS_SIN, REP_XY_HEADING_SPEED, convert_representation

def build_ego_route_from_trajectory(ego_traj: np.ndarray, past_steps: int, future_steps: int) -> np.ndarray:
    route_points = ego_traj[past_steps:past_steps + future_steps + 1, :2]
    if route_points.shape[0] == 0:
        return np.zeros((future_steps, 2), dtype=np.float32)
    if route_points.shape[0] == 1:
        return np.repeat(route_points.astype(np.float32), future_steps, axis=0)
    src = np.arange(route_points.shape[0], dtype=np.float32)
    dst = np.linspace(0.0, float(route_points.shape[0] - 1), future_steps)
    route_x = np.interp(dst, src, route_points[:, 0])
    route_y = np.interp(dst, src, route_points[:, 1])
    return np.stack([route_x, route_y], axis=-1).astype(np.float32)

class NpzDataset(Dataset):

    def __init__(self, data_dir: str, past_steps: int=20, future_steps: int=60, max_lanes: int=128, points_per_lane: int=10, normalizer: Optional[TrajectoryNormalizer]=None):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.file_list = find_scene_npz_files(self.data_dir)
        if len(self.file_list) == 0:
            raise ValueError(f'No .npz files found in {self.data_dir}')
        self.past_steps = past_steps
        self.future_steps = future_steps
        self.max_lanes = max_lanes
        self.points_per_lane = points_per_lane
        self.normalizer = normalizer
        print(f'成功加载 {len(self.file_list)} 个场景数据。')

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.file_list[idx]) as data:
            ego_traj = data['ego_traj']
            map_lanes = data['map_lanes']
        seq_len = ego_traj.shape[0]
        expected_len = self.past_steps + self.future_steps + 1
        if seq_len < expected_len:
            raise ValueError(f'文件 {self.file_list[idx]} 的 seq_len={seq_len} 小于期望的 {expected_len}')
        t0_idx = self.past_steps
        history_traj = ego_traj[:t0_idx + 1]
        future_traj = ego_traj[t0_idx + 1:]
        history_traj = torch.tensor(history_traj, dtype=torch.float32).transpose(0, 1)
        future_traj = torch.tensor(future_traj, dtype=torch.float32).transpose(0, 1)
        if self.normalizer is not None:
            future_traj = self.normalizer.normalize(future_traj)
        map_tensor = torch.tensor(map_lanes, dtype=torch.float32).view(self.max_lanes, -1)
        map_coords = torch.tensor(map_lanes, dtype=torch.float32)
        return (history_traj, future_traj, map_tensor, map_coords)

def build_diffusion_map_tensor(map_features: np.ndarray, map_mask: np.ndarray | None=None, *, feature_dim: int=2, max_lanes: int | None=None, points_per_lane: int | None=None, source_name: str='map_features') -> np.ndarray:
    feature_dim = int(feature_dim)
    if feature_dim not in (2, 16):
        raise ValueError(f'diffusion map feature_dim must be 2 or 16, got {feature_dim}')
    features = np.asarray(map_features, dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f'{source_name} must be [L, P, F], got {features.shape}')
    if max_lanes is not None and points_per_lane is not None:
        if tuple(features.shape[:2]) != (int(max_lanes), int(points_per_lane)):
            raise ValueError(f'{source_name} shape {tuple(features.shape[:2])} does not match (max_lanes, points_per_lane)={(int(max_lanes), int(points_per_lane))}')
    if features.shape[-1] < feature_dim:
        raise ValueError(f'{source_name} has {features.shape[-1]} channels, but diffusion_map_feature_dim={feature_dim} requires at least {feature_dim}')
    if feature_dim == 2:
        return np.ascontiguousarray(features[..., :2]).reshape(features.shape[0], -1)
    rich = np.array(features[..., :16], dtype=np.float32, copy=True)
    rich = repair_legacy_boundary_offsets(rich, map_mask)
    if map_mask is not None:
        valid = np.asarray(map_mask, dtype=bool)
        if valid.shape != rich.shape[:2]:
            raise ValueError(f'map_mask shape {valid.shape} does not match {source_name} lane/point axes {rich.shape[:2]}')
    else:
        valid = np.abs(rich[..., :8]).sum(axis=-1) > 1e-05
    rich[~valid] = 0.0
    if not np.isfinite(rich).all():
        raise ValueError(f'{source_name} contains NaN or inf on valid points')
    lane_valid = valid.any(axis=-1)
    boundary_present = (np.abs(rich[..., 4:8]).sum(axis=-1) > 1e-05) & valid
    lane_boundary_known = boundary_present.any(axis=-1)
    if lane_valid.any() and (not lane_boundary_known[lane_valid].any()):
        raise ValueError(f'rich {source_name} is missing boundary metadata (channels 4:8 are all zero on every valid lane)')
    return np.ascontiguousarray(rich).reshape(features.shape[0], -1)

class MultiAgentDiffusionDataset(Dataset):

    def __init__(self, data_dir: str, past_steps: int=20, future_steps: int=60, max_agents: int=32, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=2, predicted_agent_count: int=10, target_repr: str=REP_AGENT_LOCAL_DELTA_XY_COS_SIN, min_future_valid_steps: int=1, return_world_future: bool=False, diffusion_map_feature_dim: int=2):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.past_steps = past_steps
        self.future_steps = future_steps
        self.max_agents = max_agents
        self.max_lanes = max_lanes
        self.points_per_lane = points_per_lane
        self.map_feature_dim = map_feature_dim
        diffusion_map_feature_dim = int(diffusion_map_feature_dim)
        if diffusion_map_feature_dim not in (2, 16):
            raise ValueError(f'diffusion_map_feature_dim must be 2 or 16, got {diffusion_map_feature_dim}')
        self.diffusion_map_feature_dim = diffusion_map_feature_dim
        self.predicted_agent_count = min(predicted_agent_count, max_agents)
        self.target_repr = target_repr
        self.min_future_valid_steps = max(1, int(min_future_valid_steps))
        self.return_world_future = return_world_future
        self.file_list = find_scene_npz_files(self.data_dir)
        if len(self.file_list) == 0:
            raise ValueError(f'No .npz files found in {self.data_dir}')
        print(f'[MultiAgentDiffusionDataset] 加载了 {len(self.file_list)} 个场景 | denoise_npc={self.predicted_agent_count}')

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.file_list[idx]) as data:
            ego_traj = data['ego_traj']
            agent_traj = data['agent_traj']
            agent_mask_full = data['agent_mask']
            map_lanes = data['map_lanes']
            rich_map_features = data['map_features'] if 'map_features' in data else None
            map_mask = data['map_mask'] if 'map_mask' in data else None
            if rich_map_features is not None:
                rich_array = np.asarray(rich_map_features)
                if rich_array.ndim == 3 and rich_array.shape[-1] >= 8:
                    rich_map_features = repair_legacy_boundary_offsets(rich_array, map_mask)
            world_map = rich_map_features if rich_map_features is not None else map_lanes
            if 'ego_route' in data:
                ego_route = data['ego_route']
                current_xy = ego_traj[self.past_steps, :2]
                has_current_start = ego_route.shape[0] > 0 and np.linalg.norm(ego_route[0, :2] - current_xy) < 0.001
                if not has_current_start:
                    ego_route = build_ego_route_from_trajectory(ego_traj, self.past_steps, self.future_steps)
            else:
                ego_route = build_ego_route_from_trajectory(ego_traj, self.past_steps, self.future_steps)
        t0 = self.past_steps
        k = self.predicted_agent_count
        future_slice = slice(t0 + 1, t0 + 1 + self.future_steps)
        future_counts = agent_mask_full[:, future_slice].astype(bool).sum(axis=1)
        eligible = agent_mask_full[:, t0].astype(bool) & (future_counts >= self.min_future_valid_steps)
        selected = np.flatnonzero(eligible)[:k]
        selected_traj = np.zeros((k, agent_traj.shape[1], agent_traj.shape[2]), dtype=agent_traj.dtype)
        selected_mask = np.zeros((k, agent_mask_full.shape[1]), dtype=bool)
        if selected.size > 0:
            selected_traj[:selected.size] = agent_traj[selected]
            selected_mask[:selected.size] = agent_mask_full[selected].astype(bool)
        ego_history = ego_traj[:t0 + 1]
        agent_history = selected_traj[:, :t0 + 1, :]
        agent_future_raw = selected_traj[:, future_slice, :]
        agent_future = convert_representation(agent_future_raw, source=REP_XY_HEADING_SPEED, target=self.target_repr, channel_dim=-1, current_state=selected_traj[:, t0, :])
        agent_valid = selected_mask[:, t0]
        agent_future_valid = selected_mask[:, future_slice]
        agent_future = np.where(agent_future_valid[:, :, None], agent_future, 0.0)
        if ego_route.shape[0] < self.future_steps:
            padded_route = np.zeros((self.future_steps, 2), dtype=np.float32)
            padded_route[:ego_route.shape[0]] = ego_route[:, :2]
            ego_route = padded_route
        else:
            ego_route = ego_route[:self.future_steps, :2]
        ego_history_t = torch.tensor(ego_history, dtype=torch.float32).T
        ego_route_t = torch.tensor(ego_route, dtype=torch.float32).T
        agent_history_t = torch.tensor(agent_history, dtype=torch.float32).permute(0, 2, 1)
        agent_future_t = torch.tensor(agent_future, dtype=torch.float32).permute(0, 2, 1)
        agent_valid_t = torch.tensor(agent_valid, dtype=torch.bool)
        agent_future_valid_t = torch.tensor(agent_future_valid, dtype=torch.bool)
        map_tensor_np = self._build_diffusion_map_tensor(map_lanes, rich_map_features, map_mask)
        map_tensor_t = torch.from_numpy(map_tensor_np).to(torch.float32)
        world_map_t = self._adapt_map_features(torch.tensor(world_map, dtype=torch.float32))
        item = (ego_history_t, ego_route_t, agent_history_t, agent_future_t, agent_valid_t, agent_future_valid_t, map_tensor_t, world_map_t)
        if self.return_world_future:
            agent_future_for_wm = convert_representation(agent_future_raw, source=REP_XY_HEADING_SPEED, target=REP_XY_COS_SIN, channel_dim=-1)
            agent_future_for_wm = np.where(agent_future_valid[:, :, None], agent_future_for_wm, 0.0)
            agent_future_for_wm_t = torch.tensor(agent_future_for_wm, dtype=torch.float32).permute(0, 2, 1)
            item = item + (agent_future_for_wm_t,)
        return item

    def _build_diffusion_map_tensor(self, map_lanes: np.ndarray, rich_map_features: np.ndarray | None, map_mask: np.ndarray | None=None) -> np.ndarray:
        if self.diffusion_map_feature_dim == 2:
            return build_diffusion_map_tensor(map_lanes, feature_dim=2, max_lanes=self.max_lanes, points_per_lane=self.points_per_lane, source_name='map_lanes')
        if rich_map_features is None:
            raise ValueError("diffusion_map_feature_dim=16 requires 'map_features' in the scene npz; refusing to pad map_lanes xy into fake rich features")
        return build_diffusion_map_tensor(rich_map_features, map_mask, feature_dim=16, max_lanes=self.max_lanes, points_per_lane=self.points_per_lane)

    def _adapt_map_features(self, map_features: torch.Tensor) -> torch.Tensor:
        current_dim = map_features.shape[-1]
        if current_dim == self.map_feature_dim:
            return map_features
        if current_dim > self.map_feature_dim:
            return map_features[..., :self.map_feature_dim]
        result = torch.zeros(*map_features.shape[:-1], self.map_feature_dim, dtype=map_features.dtype, device=map_features.device)
        result[..., :current_dim] = map_features
        return result

class RiskGuidedDataset(Dataset):

    def __init__(self, data_dir: str, past_steps: int=20, future_steps: int=60, max_agents: int=32, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=2):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.past_steps = past_steps
        self.future_steps = future_steps
        self.max_agents = max_agents
        self.max_lanes = max_lanes
        self.points_per_lane = points_per_lane
        self.map_feature_dim = map_feature_dim
        self.file_list = find_scene_npz_files(self.data_dir, recursive=False)
        if len(self.file_list) == 0:
            raise ValueError(f'No .npz files found in {data_dir}')
        print(f'[RiskGuidedDataset] 加载了 {len(self.file_list)} 个场景')

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.file_list[idx]) as data:
            ego_traj = data['ego_traj']
            agent_traj = data['agent_traj']
            agent_mask_full = data['agent_mask']
            map_lanes = data['map_lanes']
            world_map = data['map_features'] if 'map_features' in data else map_lanes
        t0 = self.past_steps
        ego_history = ego_traj[:t0 + 1]
        ego_future = ego_traj[t0 + 1:]
        agent_history = agent_traj[:, :t0 + 1, :]
        agent_future = agent_traj[:, t0 + 1:, :]
        agent_valid = agent_mask_full[:, t0]
        ego_history_t = torch.tensor(ego_history, dtype=torch.float32).T
        ego_future_t = torch.tensor(ego_future, dtype=torch.float32).T
        agent_history_t = torch.tensor(agent_history, dtype=torch.float32).permute(0, 2, 1)
        agent_future_t = torch.tensor(agent_future, dtype=torch.float32).permute(0, 2, 1)
        agent_valid_t = torch.tensor(agent_valid, dtype=torch.bool)
        map_lanes_t = torch.tensor(map_lanes, dtype=torch.float32)
        map_tensor_t = map_lanes_t.view(self.max_lanes, -1)
        world_map_t = self._adapt_map_features(torch.tensor(world_map, dtype=torch.float32))
        return (ego_history_t, ego_future_t, agent_history_t, agent_future_t, agent_valid_t, map_tensor_t, world_map_t)

    def _adapt_map_features(self, map_features: torch.Tensor) -> torch.Tensor:
        current_dim = map_features.shape[-1]
        if current_dim == self.map_feature_dim:
            return map_features
        if current_dim > self.map_feature_dim:
            return map_features[..., :self.map_feature_dim]
        result = torch.zeros(*map_features.shape[:-1], self.map_feature_dim, dtype=map_features.dtype, device=map_features.device)
        result[..., :current_dim] = map_features
        return result
