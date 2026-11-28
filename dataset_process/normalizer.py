from __future__ import annotations
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from dataset_process.npz_files import find_scene_npz_files
from dataset_process.trajectory_representation import REP_XY_HEADING_SPEED, convert_representation

class TrajectoryNormalizer:

    def __init__(self, data_dir: str, past_steps: int, future_steps: int, include_agents: bool=True, trajectory_repr: str=REP_XY_HEADING_SPEED, min_future_valid_steps: int=1):
        self.trajectory_repr = trajectory_repr
        self.min_future_valid_steps = max(1, int(min_future_valid_steps))
        data_dir_path = Path(data_dir)
        files = find_scene_npz_files(data_dir_path)
        if len(files) == 0:
            raise ValueError(f'No .npz files found in {data_dir_path}')
        all_future = []
        for f in files:
            with np.load(f) as data:
                if include_agents and 'agent_traj' in data and ('agent_mask' in data):
                    agent_traj = data['agent_traj']
                    agent_mask = data['agent_mask']
                    future = agent_traj[:, past_steps + 1:past_steps + 1 + future_steps]
                    future_mask = agent_mask[:, past_steps + 1:past_steps + 1 + future_steps].astype(bool)
                    current_state = agent_traj[:, past_steps, :]
                    future_counts = future_mask.sum(axis=1)
                    eligible = agent_mask[:, past_steps].astype(bool) & (future_counts >= self.min_future_valid_steps)
                    valid_mask = future_mask & eligible[:, None]
                    if future[valid_mask].size > 0:
                        converted = convert_representation(future, source=REP_XY_HEADING_SPEED, target=self.trajectory_repr, channel_dim=-1, current_state=current_state)
                        valid_future = converted[valid_mask]
                        if valid_future.size > 0:
                            all_future.append(valid_future)
                            continue
                ego = data['ego_traj']
                future = ego[past_steps + 1:past_steps + 1 + future_steps]
                all_future.append(convert_representation(future, source=REP_XY_HEADING_SPEED, target=self.trajectory_repr, channel_dim=-1, current_state=ego[past_steps]))
        all_future = np.concatenate(all_future, axis=0).astype(np.float64, copy=False)
        self.mean = torch.tensor(all_future.mean(axis=0), dtype=torch.float32)
        self.std = torch.tensor(all_future.std(axis=0).clip(min=1e-06), dtype=torch.float32)
        print(f'TrajectoryNormalizer[{self.trajectory_repr}]: mean={self.mean.tolist()}, std={self.std.tolist()}')

    def normalize(self, traj: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(traj.device)
        std = self.std.to(traj.device)
        if traj.dim() == 4:
            return (traj - mean[None, None, :, None]) / std[None, None, :, None]
        if traj.dim() == 3 and traj.shape[1] % mean.shape[0] == 0:
            repeats = traj.shape[1] // mean.shape[0]
            mean_flat = mean.repeat(repeats)
            std_flat = std.repeat(repeats)
            return (traj - mean_flat[None, :, None]) / std_flat[None, :, None]
        if traj.dim() == 3:
            return (traj - mean[None, :, None]) / std[None, :, None]
        return (traj - mean[:, None]) / std[:, None]

    def denormalize(self, traj: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(traj.device)
        std = self.std.to(traj.device)
        if traj.dim() == 4:
            return traj * std[None, None, :, None] + mean[None, None, :, None]
        if traj.dim() == 3 and traj.shape[1] % mean.shape[0] == 0:
            repeats = traj.shape[1] // mean.shape[0]
            mean_flat = mean.repeat(repeats)
            std_flat = std.repeat(repeats)
            return traj * std_flat[None, :, None] + mean_flat[None, :, None]
        if traj.dim() == 3:
            return traj * std[None, :, None] + mean[None, :, None]
        return traj * std[:, None] + mean[:, None]

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {'mean': self.mean, 'std': self.std, 'trajectory_repr': self.trajectory_repr, 'min_future_valid_steps': self.min_future_valid_steps}

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.mean = state['mean']
        self.std = state['std']
        self.trajectory_repr = state.get('trajectory_repr', REP_XY_HEADING_SPEED)
        self.min_future_valid_steps = int(state.get('min_future_valid_steps', 1))

    @classmethod
    def from_state_dict(cls, state: Dict[str, torch.Tensor]) -> 'TrajectoryNormalizer':
        obj = object.__new__(cls)
        obj.mean = state['mean']
        obj.std = state['std']
        obj.trajectory_repr = state.get('trajectory_repr', REP_XY_HEADING_SPEED)
        obj.min_future_valid_steps = int(state.get('min_future_valid_steps', 1))
        return obj
