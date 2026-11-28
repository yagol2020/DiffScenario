from __future__ import annotations
import json
import math
from pathlib import Path
from typing import Optional, Tuple
import torch
import torch.nn as nn
from dataset_process.normalizer import TrajectoryNormalizer
from diffusion.map_tensor import map_tensor_xy

class DDPMPipeline:

    def __init__(self, num_timesteps: int=1000, device: Optional[torch.device]=None, *, noise_schedule: str='legacy_linear', betas=None, sample_clip_range: Optional[float]=5.0):
        self.num_timesteps = int(num_timesteps)
        self.noise_schedule = str(noise_schedule)
        if sample_clip_range is not None and (not math.isfinite(sample_clip_range) or sample_clip_range <= 0):
            raise ValueError('sample_clip_range must be positive and finite, or None')
        self.sample_clip_range = sample_clip_range
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self.num_timesteps < 2:
            raise ValueError('num_timesteps must be at least 2')
        if betas is not None:
            self.betas = torch.as_tensor(betas, dtype=torch.float32, device=self.device)
        elif self.noise_schedule in ('legacy_linear', 'scaled_linear'):
            scale = 1000.0 / self.num_timesteps if self.noise_schedule == 'scaled_linear' else 1.0
            self.betas = torch.linspace(0.0001 * scale, 0.02 * scale, self.num_timesteps).to(self.device)
        else:
            raise ValueError(f'Unsupported diffusion noise schedule: {self.noise_schedule}')
        if self.betas.shape != (self.num_timesteps,) or not bool((torch.isfinite(self.betas) & (self.betas > 0) & (self.betas < 1)).all()):
            raise ValueError('betas must contain num_timesteps finite values strictly between 0 and 1')
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

    def state_dict(self) -> dict:
        return {'num_timesteps': self.num_timesteps, 'noise_schedule': self.noise_schedule, 'prediction_type': 'epsilon', 'sample_clip_range': self.sample_clip_range, 'betas': self.betas.detach().cpu().tolist()}

    @classmethod
    def from_config(cls, diffusion_config: dict, *, device=None):
        return cls(int(diffusion_config.get('num_timesteps', 200)), device=device, noise_schedule=diffusion_config.get('noise_schedule', 'legacy_linear'), sample_clip_range=None if diffusion_config.get('sample_clip_range') == 0 else diffusion_config.get('sample_clip_range', 5.0))

    @classmethod
    def from_checkpoint(cls, directory, diffusion_config: dict, *, device=None):
        path = Path(directory) / 'diffusion_architecture.json'
        metadata = json.loads(path.read_text()) if path.is_file() else {}
        process = metadata.get('diffusion_process')
        if process is None:
            return cls(int(diffusion_config.get('num_timesteps', 200)), device=device)
        if process.get('prediction_type') != 'epsilon':
            raise ValueError('This denoiser requires epsilon prediction checkpoints')
        return cls(int(process['num_timesteps']), device=device, noise_schedule=process['noise_schedule'], betas=process['betas'], sample_clip_range=process.get('sample_clip_range', 5.0))

    def clip_sample(self, sample: torch.Tensor) -> torch.Tensor:
        if self.sample_clip_range is None:
            return sample
        return sample.clamp(-self.sample_clip_range, self.sample_clip_range)

    def add_noise(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_alpha_prod * x_start + sqrt_one_minus_alpha_prod * noise

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, predicted_noise: torch.Tensor) -> torch.Tensor:
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        return (x_t - sqrt_one_minus_alpha_prod * predicted_noise) / (sqrt_alpha_prod + 1e-08)

    def reverse_step(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: int) -> torch.Tensor:
        alpha = self.alphas[t]
        alpha_cumprod = self.alphas_cumprod[t]
        beta = self.betas[t]
        noise = torch.randn_like(x_t) if t > 0 else torch.zeros_like(x_t)
        x_prev = 1 / torch.sqrt(alpha) * (x_t - (1 - alpha) / torch.sqrt(1 - alpha_cumprod) * predicted_noise) + torch.sqrt(beta) * noise
        return x_prev

    def ddim_step(self, x_t: torch.Tensor, predicted_noise: torch.Tensor, t: int, t_prev: int, eta: float=0.0) -> torch.Tensor:
        alpha_t = self.alphas_cumprod[t]
        alpha_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=self.device)
        pred_x0 = (x_t - torch.sqrt(1 - alpha_t) * predicted_noise) / (torch.sqrt(alpha_t) + 1e-08)
        pred_x0 = self.clip_sample(pred_x0)
        sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t + 1e-08) * (1 - alpha_t / (alpha_prev + 1e-08)))
        dir_xt = torch.sqrt(torch.clamp(1 - alpha_prev - sigma ** 2, min=0)) * predicted_noise
        noise = torch.randn_like(x_t) if t_prev > 0 else torch.zeros_like(x_t)
        return torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma * noise

    def get_ddim_schedule(self, num_steps: int, schedule: str='strided') -> list:
        steps = max(1, min(int(num_steps), int(self.num_timesteps)))
        schedule = str(schedule).lower()
        if schedule == 'linspace':
            if steps == 1:
                return [int(self.num_timesteps - 1)]
            timesteps = torch.linspace(self.num_timesteps - 1, 0, steps=steps, device='cpu').round().long()
            return [int(t) for t in timesteps.tolist()]
        if schedule != 'strided':
            raise ValueError(f'Unsupported DDIM schedule: {schedule}')
        step_size = max(self.num_timesteps // steps, 1)
        timesteps = list(range(0, self.num_timesteps, step_size))
        return timesteps[::-1]

def map_lane_distance_loss(predicted_xy: torch.Tensor, map_coords: torch.Tensor, normalizer: Optional[TrajectoryNormalizer]=None, *, map_feature_dim: int | None=None) -> torch.Tensor:
    (B, _, T) = predicted_xy.shape
    map_xy = map_tensor_xy(map_coords, map_feature_dim=map_feature_dim)
    raw_map_points = map_xy.reshape(B, -1, 2)
    map_valid = (raw_map_points.abs().sum(dim=-1) > 1e-05).float()
    if normalizer is not None:
        mean = normalizer.mean[:2].to(predicted_xy.device)
        std = normalizer.std[:2].to(predicted_xy.device)
        map_norm = (map_xy - mean[None, None, None, :]) / (std[None, None, None, :] + 1e-06)
    else:
        map_norm = map_xy
    traj_points = predicted_xy.permute(0, 2, 1)
    map_points = map_norm.reshape(B, -1, 2)
    diff = traj_points.unsqueeze(2) - map_points.unsqueeze(1)
    dist_sq = (diff ** 2).sum(dim=-1)
    invalid_mask = (1.0 - map_valid).unsqueeze(1).bool()
    dist_sq = dist_sq.masked_fill(invalid_mask, 1000000.0)
    (min_dist_sq, _) = dist_sq.min(dim=-1)
    min_dist = torch.sqrt(min_dist_sq + 1e-06)
    return min_dist.mean()

def origin_loss(predicted_x0: torch.Tensor, history_traj: torch.Tensor, normalizer: Optional[TrajectoryNormalizer]=None) -> torch.Tensor:
    t0_state = history_traj[:, :, -1]
    pred_first = predicted_x0[:, :, 0]
    if normalizer is not None:
        mean = normalizer.mean.to(t0_state.device)
        std = normalizer.std.to(t0_state.device)
        t0_state_norm = (t0_state - mean) / std
    else:
        t0_state_norm = t0_state
    return nn.functional.mse_loss(pred_first, t0_state_norm)

def smoothness_loss(predicted_x0: torch.Tensor) -> torch.Tensor:
    velocity = predicted_x0[:, :, 1:] - predicted_x0[:, :, :-1]
    acceleration = velocity[:, :, 1:] - velocity[:, :, :-1]
    return (acceleration ** 2).mean()

def velocity_continuity_loss(predicted_x0: torch.Tensor, history_traj: torch.Tensor, normalizer: Optional[TrajectoryNormalizer]=None) -> torch.Tensor:
    t0_velocity = history_traj[:, 3, -1]
    pred_v = predicted_x0[:, 3, 0]
    if normalizer is not None:
        mean = normalizer.mean.to(t0_velocity.device)
        std = normalizer.std.to(t0_velocity.device)
        t0_velocity_norm = (t0_velocity - mean[3]) / (std[3] + 1e-06)
    else:
        t0_velocity_norm = t0_velocity
    return torch.abs(pred_v - t0_velocity_norm).mean()

def heading_consistency_loss(predicted_x0: torch.Tensor, history_traj: torch.Tensor, normalizer: Optional[TrajectoryNormalizer]=None) -> torch.Tensor:
    t0_heading = history_traj[:, 2, -1]
    pred_first = predicted_x0[:, :, 0]
    if normalizer is not None:
        mean = normalizer.mean.to(pred_first.device)
        std = normalizer.std.to(pred_first.device)
        pred_first = pred_first * std + mean
    pred_heading = pred_first[:, 2]
    heading_diff = pred_heading - t0_heading
    heading_diff = torch.atan2(torch.sin(heading_diff), torch.cos(heading_diff))
    return (heading_diff ** 2).mean()
