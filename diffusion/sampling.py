from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch

from my_utils.utils import load_config, resolve_project_path
from diffusion.models import TemporalUNet
from diffusion.encoders import EgoRouteEncoder, MapEncoder, NPCPastTrajectoryEncoder, npc_history_xy_heading_speed_to_xy_cos_sin
from diffusion.pipeline import DDPMPipeline
from dataset_process.normalizer import TrajectoryNormalizer
from dataset_process.trajectory_representation import REP_XY_HEADING_SPEED, convert_representation
from world_model.interaction import rollout_constant_velocity

MAP_CHECKPOINT_METADATA_FILES = ('diffusion_architecture.json', 'training_metadata.json')


def load_map_checkpoint_metadata(directory: Path) -> dict:
    for name in MAP_CHECKPOINT_METADATA_FILES:
        path = Path(directory) / name
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f'Map checkpoint metadata {path} exists but cannot be parsed: {exc}') from exc
        if not isinstance(payload, dict):
            raise ValueError(f'Map checkpoint metadata {path} must contain a JSON object.')
        nested = payload.get('architecture')
        if isinstance(nested, dict):
            return {**nested, **payload}
        return payload
    return {}


def validate_map_checkpoint_metadata(metadata: dict, checkpoint_map_feature_dim: int, directory: Path) -> None:
    metadata_map_feature_dim = metadata.get('map_feature_dim')
    if metadata_map_feature_dim is None:
        return
    metadata_dim = int(metadata_map_feature_dim)
    if metadata_dim != int(checkpoint_map_feature_dim):
        raise ValueError(
            f'Map checkpoint metadata at {directory} declares map_feature_dim={metadata_dim}, '
            f'but best_map_encoder.pth expects {int(checkpoint_map_feature_dim)}.'
        )


def assert_map_checkpoint_inference_ready(
    metadata: dict,
    *,
    allow_untrained: bool,
    directory: Path,
    checkpoint_map_feature_dim: Optional[int] = None,
    allow_legacy_xy: bool = False,
) -> None:
    if bool(metadata.get('requires_training', False)) and not allow_untrained:
        raise ValueError(f'Map checkpoint at {directory} is marked requires_training=true; retrain before inference.')
    if checkpoint_map_feature_dim == 2 and not allow_legacy_xy:
        raise ValueError(
            f'Legacy 2-channel map encoder checkpoint detected at {directory}. '
            f'Set constraint_guided_sampling.allow_legacy_xy_map=true to allow legacy XY map checkpoints.'
        )


class ConstraintGuidedSampler:
    """Deterministic DDIM sampler with trajectory smoothness guidance (Section 3.4, Eqs. 8-9)."""

    def __init__(self, config: Optional[dict] = None, device: Optional[torch.device] = None):
        if config is None:
            config = load_config()
            from diffscenario._diffscenario_bootstrap import get_phase2_ckpt_dir
            config.setdefault('risk_guided', {}).setdefault('training', {})['rg_save_dir'] = str(get_phase2_ckpt_dir())
        self.config = config
        data_cfg = config['data']
        diff_cfg = config['diffusion']
        sampling_cfg = config.get('constraint_guided_sampling', {})
        phase2_cfg = config.get('risk_guided', {}).get('training', {})

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.base_feature_dim = int(diff_cfg['feature_dim'])
        self.configured_map_feature_dim = int(diff_cfg.get('map_feature_dim', 16))
        self.predicted_agent_count = min(int(diff_cfg.get('predicted_npc_count', 4)), int(data_cfg.get('max_agents', 32)))
        self.diffusion_feature_dim = self.base_feature_dim * self.predicted_agent_count
        self.future_steps = int(data_cfg['future_steps'])
        self.past_steps = int(data_cfg['past_steps'])
        self.dt = max(float(data_cfg.get('sample_rate', 0.1)), 0.001)
        self.ddim_steps = int(diff_cfg.get('ddim_steps', 50))
        self.ddim_eta = float(diff_cfg.get('ddim_eta', 0.0))
        self.ddim_schedule = str(diff_cfg.get('ddim_schedule', 'strided')).lower()

        # Smoothness guidance hyperparameters (Section 3.4, Table 1)
        self.constraint_step_size = float(sampling_cfg.get('constraint_step_size', 0.03))
        self.constraint_grad_normalize = bool(sampling_cfg.get('constraint_grad_normalize', True))
        self.constraint_grad_clip = float(sampling_cfg.get('constraint_grad_clip', 2.0))
        self.constraint_grad_eps = float(sampling_cfg.get('constraint_grad_eps', 1e-6))
        self.kinematic_smooth_weight = float(sampling_cfg.get('kinematic_smooth_weight', 1.0))
        self.dynamics_weight = float(sampling_cfg.get('vehicle_dynamics_weight', 1.0))
        self.speed_violation_weight = float(sampling_cfg.get('speed_violation_weight', 1.0))
        self.accel_violation_weight = float(sampling_cfg.get('accel_violation_weight', 1.0))
        self.decel_violation_weight = float(sampling_cfg.get('decel_violation_weight', 1.0))
        self.jerk_violation_weight = float(sampling_cfg.get('jerk_violation_weight', 1.0))
        self.yaw_rate_violation_weight = float(sampling_cfg.get('yaw_rate_violation_weight', 1.0))
        self.steer_violation_weight = float(sampling_cfg.get('steer_violation_weight', 1.0))
        self.lateral_accel_violation_weight = float(sampling_cfg.get('lateral_accel_violation_weight', 1.0))
        self.allow_untrained_map_checkpoint = bool(sampling_cfg.get('allow_untrained_map_checkpoint', False))
        self.allow_legacy_xy_map = bool(sampling_cfg.get('allow_legacy_xy_map', False))

        self.default_vehicle_dynamics = {
            'max_speed': float(sampling_cfg.get('default_max_speed', 64.0)),
            'max_accel': float(sampling_cfg.get('default_max_accel', 9.0)),
            'max_decel': float(sampling_cfg.get('default_max_decel', 4.0)),
            'max_jerk': float(sampling_cfg.get('default_max_jerk', 40.0)),
            'max_yaw_rate': float(sampling_cfg.get('default_max_yaw_rate', 0.8)),
            'wheel_base': float(sampling_cfg.get('default_wheel_base', 3.0)),
            'max_steer_angle': float(sampling_cfg.get('default_max_steer_angle', 0.6)),
            'max_lateral_accel': float(sampling_cfg.get('default_max_lateral_accel', 7.0)),
        }

        ckpt_dir = resolve_project_path(phase2_cfg.get('rg_save_dir', diff_cfg.get('stage2_save_dir', diff_cfg['model_save_dir'])))
        unet_state = torch.load(ckpt_dir / 'best_unet.pth', map_location=self.device, weights_only=True)
        self.unet = TemporalUNet(
            feature_dim=self.diffusion_feature_dim,
            map_embed_dim=int(diff_cfg['map_embed_dim']),
            history_embed_dim=int(diff_cfg['history_embed_dim']),
            base_channels=int(diff_cfg['base_channels']),
            cross_attn_heads=int(diff_cfg.get('cross_attn_heads', 4)),
            ordered_npc_count=self.predicted_agent_count if 'npc_slot_proj.weight' in unet_state else None,
        ).to(self.device)
        self.unet.load_state_dict(unet_state)
        self.unet.eval()

        map_state = torch.load(ckpt_dir / 'best_map_encoder.pth', map_location=self.device, weights_only=True)
        map_metadata = load_map_checkpoint_metadata(ckpt_dir)
        checkpoint_map_feature_dim = int(map_state['point_mlp.0.weight'].shape[-1])
        if checkpoint_map_feature_dim not in (2, 16):
            raise ValueError(f'Unsupported map feature dim {checkpoint_map_feature_dim}; expected 2 or 16.')
        assert_map_checkpoint_inference_ready(
            map_metadata,
            allow_untrained=self.allow_untrained_map_checkpoint,
            directory=ckpt_dir,
            checkpoint_map_feature_dim=checkpoint_map_feature_dim,
            allow_legacy_xy=self.allow_legacy_xy_map,
        )
        validate_map_checkpoint_metadata(map_metadata, checkpoint_map_feature_dim, ckpt_dir)
        self.map_checkpoint_metadata = map_metadata
        self.map_encoder_feature_dim = checkpoint_map_feature_dim
        self.map_encoder = MapEncoder(
            points_per_lane=int(data_cfg['points_per_lane']),
            embed_dim=int(diff_cfg['map_embed_dim']),
            max_lanes=int(data_cfg['max_lanes']),
            map_feature_dim=self.map_encoder_feature_dim,
        ).to(self.device)
        self.map_encoder.load_state_dict(map_state)
        self.map_encoder.eval()

        self.npc_history_encoder = NPCPastTrajectoryEncoder(
            feature_dim=self.base_feature_dim,
            hidden_dim=int(diff_cfg['history_hidden_dim']),
            embed_dim=int(diff_cfg['history_embed_dim']),
            max_agents=self.predicted_agent_count,
            max_history_len=self.past_steps + 1,
        ).to(self.device)
        self.npc_history_encoder.load_state_dict(torch.load(ckpt_dir / 'best_npc_history_encoder.pth', map_location=self.device, weights_only=True))
        self.npc_history_encoder.eval()

        self.ego_route_encoder = EgoRouteEncoder(
            hidden_dim=int(diff_cfg['history_hidden_dim']),
            embed_dim=int(diff_cfg['history_embed_dim']),
            max_route_len=self.future_steps,
        ).to(self.device)
        self.ego_route_encoder.load_state_dict(torch.load(ckpt_dir / 'best_ego_route_encoder.pth', map_location=self.device, weights_only=True))
        self.ego_route_encoder.eval()

        normalizer_path = ckpt_dir / 'normalizer.pth'
        if not normalizer_path.exists():
            normalizer_path = ckpt_dir / 'last_normalizer.pth'
        if not normalizer_path.exists():
            fallback_dir = resolve_project_path(diff_cfg['model_save_dir'])
            normalizer_path = next((p for p in (fallback_dir / 'normalizer.pth', fallback_dir / 'last_normalizer.pth') if p.exists()), normalizer_path)
        self.normalizer = TrajectoryNormalizer.from_state_dict(torch.load(normalizer_path, map_location=self.device, weights_only=False))
        self.ddpm = DDPMPipeline.from_checkpoint(ckpt_dir, diff_cfg, device=self.device)
        print(
            f'[SmoothnessGuidedSampler] ready | K={self.predicted_agent_count} | ddim_steps={self.ddim_steps} '
            f'| eta_t={self.constraint_step_size} | ckpt={ckpt_dir.name}'
        )

    def _map_points_per_lane(self) -> int:
        return int(self.config['data'].get('points_per_lane', 10))

    def _map_features_4d(self, map_tensor: torch.Tensor) -> torch.Tensor:
        if map_tensor.dim() == 4:
            return map_tensor
        if map_tensor.dim() != 3:
            raise ValueError(f'map_tensor must be [B, L, P, F] or [B, L, P*F], got {tuple(map_tensor.shape)}')
        (B, lanes, flat_dim) = map_tensor.shape
        points = self._map_points_per_lane()
        if points <= 0 or flat_dim % points != 0:
            raise ValueError(f'flat map_tensor last dim {flat_dim} is not divisible by points_per_lane={points}')
        feature_dim = flat_dim // points
        if feature_dim not in (2, 16):
            raise ValueError(f'map_tensor feature dim must be 2 or 16, got {feature_dim}')
        return map_tensor.view(B, lanes, points, feature_dim)

    def _map_point_mask(self, map_tensor: torch.Tensor) -> torch.Tensor:
        features = self._map_features_4d(map_tensor)
        geometry = features[..., :8] if features.shape[-1] >= 8 else features[..., :2]
        return geometry.abs().sum(dim=-1) > 1e-5

    def _map_encoder_input(self, map_tensor: torch.Tensor) -> torch.Tensor:
        features = self._map_features_4d(map_tensor)
        if self.map_encoder_feature_dim == 2:
            return features[..., :2]
        if features.shape[-1] != 16:
            raise ValueError(f'Loaded map encoder expects 16-channel map features, got {features.shape[-1]}.')
        return features

    def _map_token_padding_mask(self, map_tensor: torch.Tensor, map_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if map_mask is not None:
            valid = map_mask.to(device=map_tensor.device, dtype=torch.bool)
            valid_lane = valid.any(dim=-1) if valid.dim() == 3 else valid
        else:
            valid_lane = self._map_point_mask(map_tensor).any(dim=-1)
        mask = ~valid_lane
        all_masked = mask.all(dim=-1)
        if all_masked.any():
            mask = mask.clone()
            mask[all_masked] = False
        return mask

    def _flatten_agents(self, traj: torch.Tensor) -> torch.Tensor:
        (B, K, C, T) = traj.shape
        return traj.reshape(B, K * C, T)

    def _unflatten_agents(self, traj: torch.Tensor) -> torch.Tensor:
        (B, _, T) = traj.shape
        return traj.view(B, self.predicted_agent_count, self.base_feature_dim, T)

    def _denormalize_agents(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalizer.denormalize(self._unflatten_agents(x))

    def _diffusion_to_world_agents(self, traj: torch.Tensor, agent_history: Optional[torch.Tensor] = None) -> torch.Tensor:
        current_state = agent_history[:, :, :, -1] if agent_history is not None else None
        return convert_representation(
            traj,
            source=getattr(self.normalizer, 'trajectory_repr', REP_XY_HEADING_SPEED),
            target=REP_XY_HEADING_SPEED,
            channel_dim=2,
            current_state=current_state,
            dt=self.dt,
        )

    def _default_ego_route(self, ego_history: torch.Tensor) -> torch.Tensor:
        route = rollout_constant_velocity(ego_history, future_steps=self.future_steps, dt=self.dt)
        return route[:, :2, :]

    def _pad_agent_inputs(
        self,
        ego_history: torch.Tensor,
        agent_history: Optional[torch.Tensor],
        agent_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = ego_history.shape[0]
        if agent_history is None:
            agent_history = torch.zeros(B, self.predicted_agent_count, self.base_feature_dim, self.past_steps + 1, device=self.device, dtype=ego_history.dtype)
        else:
            agent_history = agent_history.to(self.device)[:, :self.predicted_agent_count]
            if agent_history.shape[1] < self.predicted_agent_count:
                pad = torch.zeros(B, self.predicted_agent_count - agent_history.shape[1], self.base_feature_dim, agent_history.shape[-1], device=self.device, dtype=agent_history.dtype)
                agent_history = torch.cat([agent_history, pad], dim=1)
        if agent_mask is None:
            agent_mask = agent_history[..., -1].abs().sum(dim=2) > 1e-5
        else:
            agent_mask = agent_mask.to(self.device, dtype=torch.bool)[:, :self.predicted_agent_count]
            if agent_mask.shape[1] < self.predicted_agent_count:
                pad = torch.zeros(B, self.predicted_agent_count - agent_mask.shape[1], device=self.device, dtype=torch.bool)
                agent_mask = torch.cat([agent_mask, pad], dim=1)
        return (agent_history, agent_mask)

    def _zero_invalid_agents(self, x: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        agents = self._unflatten_agents(x) * agent_mask[:, :, None, None].float()
        return self._flatten_agents(agents)

    @staticmethod
    def _angle_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d = a - b
        return torch.atan2(torch.sin(d), torch.cos(d))

    @staticmethod
    def _safe_norm(value: torch.Tensor, dim: int, eps: float = 1e-6) -> torch.Tensor:
        return torch.sqrt(value.pow(2).sum(dim=dim) + eps)

    @staticmethod
    def _masked_mean(term: torch.Tensor, agent_mask: torch.Tensor) -> torch.Tensor:
        if term.numel() == 0:
            return term.sum()
        weight = agent_mask.float()
        while weight.dim() < term.dim():
            weight = weight.unsqueeze(-1)
        return (term * weight).sum() / weight.expand_as(term).sum().clamp_min(1.0)

    def _limit_tensor(
        self,
        name: str,
        vehicle_dynamics: Optional[Dict[str, Any]],
        B: int,
        K: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        value: Any = self.default_vehicle_dynamics[name]
        if vehicle_dynamics is not None and name in vehicle_dynamics:
            value = vehicle_dynamics[name]
        if torch.is_tensor(value):
            tensor = value.to(device=device, dtype=dtype)
            if tensor.dim() == 0:
                tensor = tensor.view(1, 1).expand(B, K)
            elif tensor.dim() == 1:
                tensor = tensor.view(1, -1).expand(B, -1)[:, :K]
            else:
                tensor = tensor[:, :K]
            if tensor.shape[1] < K:
                tensor = torch.cat([tensor, tensor[:, -1:].expand(-1, K - tensor.shape[1])], dim=1)
            return tensor
        return torch.full((B, K), float(value), device=device, dtype=dtype)

    def _vehicle_limits(self, vehicle_dynamics: Optional[Dict[str, Any]], B: int, K: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        return {name: self._limit_tensor(name, vehicle_dynamics, B, K, device, dtype) for name in self.default_vehicle_dynamics}

    def _smoothness_energy(
        self,
        traj: torch.Tensor,
        agent_mask: torch.Tensor,
        vehicle_dynamics: Optional[Dict[str, Any]] = None,
        agent_history: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Smoothness energy g(x0_hat) (Eq. 8): sum (a_{i,k}^2 + j_{i,k}^2) + g_bound(x0_hat)."""
        (B, K, _, T) = traj.shape
        if T < 2 or not agent_mask.any():
            return traj.sum() * 0.0
        pos = traj[:, :, :2, :]
        heading = traj[:, :, 2, :]
        speed = traj[:, :, 3, :]
        if agent_history is not None:
            current = agent_history[:, :K, :, -1].to(device=traj.device, dtype=traj.dtype)
            prev_pos = torch.cat([current[:, :, :2].unsqueeze(-1), pos[:, :, :, :-1]], dim=-1)
            prev_heading = torch.cat([current[:, :, 2:3], heading[:, :, :-1]], dim=-1)
            initial_speed = current[:, :, 3].abs().unsqueeze(-1)
        else:
            prev_pos = torch.cat([pos[:, :, :, :1], pos[:, :, :, :-1]], dim=-1)
            prev_heading = torch.cat([heading[:, :, :1], heading[:, :, :-1]], dim=-1)
            initial_speed = torch.zeros(B, K, 1, device=traj.device, dtype=traj.dtype)

        xy_vel = (pos - prev_pos) / self.dt
        xy_speed = self._safe_norm(xy_vel, dim=2)
        speed_abs = speed.abs()
        prev_xy_speed = torch.cat([initial_speed, xy_speed[:, :, :-1]], dim=-1)
        accel = (xy_speed - prev_xy_speed) / self.dt
        jerk = (accel[:, :, 1:] - accel[:, :, :-1]) / self.dt
        yaw_rate = self._angle_diff(heading, prev_heading) / self.dt

        energy = traj.sum() * 0.0
        # Acceleration and jerk smoothness: sum (a_{i,k}^2 + j_{i,k}^2)
        if self.kinematic_smooth_weight > 0:
            xy_accel = (xy_vel[:, :, :, 1:] - xy_vel[:, :, :, :-1]) / self.dt
            smooth_term = self._masked_mean(xy_accel.pow(2).sum(dim=2), agent_mask)
            if T >= 3:
                xy_jerk = (xy_accel[:, :, :, 1:] - xy_accel[:, :, :, :-1]) / self.dt
                smooth_term = smooth_term + self._masked_mean(xy_jerk.pow(2).sum(dim=2), agent_mask)
            energy = energy + self.kinematic_smooth_weight * smooth_term

        # Physical vehicle bounds: g_bound(x0_hat)
        if self.dynamics_weight > 0:
            limits = self._vehicle_limits(vehicle_dynamics, B, K, traj.device, traj.dtype)
            max_speed = limits['max_speed'].unsqueeze(-1)
            max_accel = limits['max_accel'].unsqueeze(-1)
            max_decel = limits['max_decel'].unsqueeze(-1)
            max_jerk = limits['max_jerk'].unsqueeze(-1)
            max_yaw_rate = limits['max_yaw_rate'].unsqueeze(-1)
            wheel_base = limits['wheel_base'].clamp_min(0.5).unsqueeze(-1)
            max_steer = limits['max_steer_angle'].abs().unsqueeze(-1)
            max_lat_acc = limits['max_lateral_accel'].unsqueeze(-1)

            curvature = yaw_rate / xy_speed.clamp_min(0.5)
            steer_proxy = torch.atan(wheel_base * curvature)
            curv_valid = (xy_speed > 0.5).to(dtype=traj.dtype)
            curvature_limit = torch.tan(max_steer).abs() / wheel_base
            yaw_limit_curve = xy_speed.clamp_min(0.5) * curvature_limit
            yaw_limit_lat = max_lat_acc / xy_speed.clamp_min(0.5)
            yaw_limit = torch.minimum(max_yaw_rate, torch.minimum(yaw_limit_curve, yaw_limit_lat)).clamp_min(0.05)
            lateral_accel = xy_speed * yaw_rate.abs()

            bound = (
                self.speed_violation_weight * (torch.relu(xy_speed - max_speed).pow(2) + torch.relu(speed_abs - max_speed).pow(2))
                + self.accel_violation_weight * torch.relu(accel - max_accel).pow(2)
                + self.decel_violation_weight * torch.relu(-accel - max_decel).pow(2)
                + self.yaw_rate_violation_weight * torch.relu(yaw_rate.abs() - yaw_limit).pow(2)
                + self.steer_violation_weight * torch.relu(steer_proxy.abs() - max_steer).pow(2) * curv_valid
                + self.lateral_accel_violation_weight * torch.relu(lateral_accel - max_lat_acc).pow(2)
            )
            bound_energy = self._masked_mean(bound, agent_mask)
            if jerk.numel() > 0 and self.jerk_violation_weight > 0:
                bound_energy = bound_energy + self.jerk_violation_weight * self._masked_mean(
                    torch.relu(jerk.abs() - max_jerk).pow(2),
                    agent_mask,
                )
            energy = energy + self.dynamics_weight * bound_energy
        return energy

    def _compute_smoothness_gradient(
        self,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        predicted_noise: torch.Tensor,
        agent_mask: torch.Tensor,
        agent_history: Optional[torch.Tensor] = None,
        vehicle_dynamics: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        """Compute normalized and clipped gradient bar_nabla g(x0_hat) w.r.t. x_t (Eq. 9)."""
        with torch.enable_grad():
            x_req = x_t.detach().requires_grad_(True)
            pred_x0 = self.ddpm.predict_x0(x_req, t_tensor, predicted_noise.detach())
            diffusion_traj = self._denormalize_agents(pred_x0)
            traj = self._diffusion_to_world_agents(diffusion_traj, agent_history=agent_history)
            energy = self._smoothness_energy(traj, agent_mask, vehicle_dynamics=vehicle_dynamics, agent_history=agent_history)
            grad = torch.autograd.grad(energy, x_req, retain_graph=False)[0]
        grad_agents = self._unflatten_agents(grad) * agent_mask[:, :, None, None].float()
        grad = self._flatten_agents(grad_agents).detach()
        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
        if self.constraint_grad_normalize:
            grad_norm = grad.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
            grad = grad / grad_norm.clamp_min(self.constraint_grad_eps)
        if self.constraint_grad_clip > 0:
            grad = grad.clamp(-self.constraint_grad_clip, self.constraint_grad_clip)
        return grad

    def sample(
        self,
        ego_history: torch.Tensor,
        map_tensor: torch.Tensor,
        agent_history: Optional[torch.Tensor] = None,
        agent_mask: Optional[torch.Tensor] = None,
        initial_noise: Optional[torch.Tensor] = None,
        ego_route: Optional[torch.Tensor] = None,
        vehicle_dynamics: Optional[Dict[str, Any]] = None,
        smoothness_guidance: bool = True,
    ) -> torch.Tensor:
        """Deterministic DDIM sampling with smoothness guidance (Eqs. 8-9)."""
        B = ego_history.shape[0]
        ego_history = ego_history.to(self.device)
        map_tensor = map_tensor.to(self.device)
        (agent_history, agent_mask) = self._pad_agent_inputs(ego_history, agent_history, agent_mask)
        ego_route = self._default_ego_route(ego_history) if ego_route is None else ego_route.to(self.device)

        with torch.no_grad():
            npc_context = self.npc_history_encoder(npc_history_xy_heading_speed_to_xy_cos_sin(agent_history), agent_mask)
            route_context = self.ego_route_encoder(ego_route)
            map_tokens = self.map_encoder(self._map_encoder_input(map_tensor))
            map_kpm = self._map_token_padding_mask(map_tensor)

        if initial_noise is None:
            x = torch.randn(B, self.diffusion_feature_dim, self.future_steps, device=self.device)
        else:
            x = initial_noise.to(self.device)
            if x.dim() == 4:
                x = self._flatten_agents(x)
        x = self._zero_invalid_agents(x, agent_mask)

        timesteps = self.ddpm.get_ddim_schedule(self.ddim_steps, self.ddim_schedule)
        total_steps = len(timesteps)
        apply_guidance = bool(smoothness_guidance) and self.constraint_step_size > 0.0 and (self.kinematic_smooth_weight > 0.0 or self.dynamics_weight > 0.0)

        for (i, t) in enumerate(timesteps):
            t_tensor = torch.full((B,), t, device=self.device, dtype=torch.long)
            with torch.no_grad():
                predicted_noise = self.unet(x, t_tensor, map_tokens, route_context, npc_context, map_context_mask=map_kpm)
            t_prev = timesteps[i + 1] if i + 1 < total_steps else -1
            x_next = self.ddpm.ddim_step(x, predicted_noise, t, t_prev, eta=self.ddim_eta)
            if apply_guidance:
                grad = self._compute_smoothness_gradient(
                    x,
                    t_tensor,
                    predicted_noise,
                    agent_mask,
                    agent_history=agent_history,
                    vehicle_dynamics=vehicle_dynamics,
                )
                x_next = torch.nan_to_num(x_next - self.constraint_step_size * grad, nan=0.0, posinf=5.0, neginf=-5.0)
            x = self._zero_invalid_agents(self.ddpm.clip_sample(x_next), agent_mask).detach()

        trajectory_diffusion = self._denormalize_agents(x)
        trajectory = self._diffusion_to_world_agents(trajectory_diffusion, agent_history=agent_history)
        return trajectory * agent_mask[:, :, None, None].float()

    def kinodynamic_feasibility_mask(
        self,
        trajectory: torch.Tensor,
        max_speed: float = 35.0,
        max_accel: float = 8.0,
        max_jerk: float = 40.0,
    ) -> torch.Tensor:
        if trajectory.dim() != 4:
            raise ValueError(f'trajectory must be [B, K, C, T], got {tuple(trajectory.shape)}')
        dt = self.dt
        vel = torch.diff(trajectory[:, :, :2], dim=-1) / dt
        implied_speed = torch.linalg.norm(vel, dim=2)
        ok_speed = implied_speed.max(dim=-1).values <= max_speed
        if implied_speed.shape[-1] < 2:
            return ok_speed
        accel = torch.diff(implied_speed, dim=-1) / dt
        ok_accel = accel.abs().max(dim=-1).values <= max_accel
        if accel.shape[-1] < 2:
            return ok_speed & ok_accel
        jerk = torch.diff(accel, dim=-1) / dt
        ok_jerk = jerk.abs().max(dim=-1).values <= max_jerk
        return ok_speed & ok_accel & ok_jerk


SmoothnessGuidedSampler = ConstraintGuidedSampler


def demo_constraint_guided_sampling() -> None:
    from dataset_process.dataset import MultiAgentDiffusionDataset
    from diffscenario._diffscenario_bootstrap import get_phase2_ckpt_dir

    config = load_config()
    config.setdefault('risk_guided', {}).setdefault('training', {})['rg_save_dir'] = str(get_phase2_ckpt_dir())
    data_cfg = config['data']
    diff_cfg = config['diffusion']
    sampling_cfg = config.get('constraint_guided_sampling', {})
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    map_feature_dim = int(diff_cfg.get('map_feature_dim', 16))
    dataset = MultiAgentDiffusionDataset(
        data_dir=str(resolve_project_path(data_cfg['data_dir']) / 'nuplan_test'),
        past_steps=int(data_cfg['past_steps']),
        future_steps=int(data_cfg['future_steps']),
        max_agents=int(data_cfg.get('max_agents', 32)),
        max_lanes=int(data_cfg['max_lanes']),
        points_per_lane=int(data_cfg['points_per_lane']),
        map_feature_dim=int(data_cfg.get('map_feature_dim', 16)),
        predicted_agent_count=int(diff_cfg.get('predicted_npc_count', 4)),
        diffusion_map_feature_dim=map_feature_dim,
    )
    sampler = SmoothnessGuidedSampler(config=config, device=device)
    num_samples = int(sampling_cfg.get('demo_num_samples', 5))
    for idx in range(min(num_samples, len(dataset))):
        (ego_history, ego_route, agent_history, _agent_future, agent_mask, _agent_future_mask, map_tensor, _world_map) = dataset[idx]
        points = int(data_cfg['points_per_lane'])
        feature_dim = int(map_tensor.shape[-1]) // points
        map_tensor = map_tensor.reshape(1, int(data_cfg['max_lanes']), points, feature_dim).to(device).float()
        traj = sampler.sample(
            ego_history=ego_history.unsqueeze(0),
            ego_route=ego_route.unsqueeze(0),
            agent_history=agent_history.unsqueeze(0),
            agent_mask=agent_mask.unsqueeze(0),
            map_tensor=map_tensor,
        )
        feas = sampler.kinodynamic_feasibility_mask(traj)
        print(f'Scene {idx}: generated={tuple(traj.shape)} | valid_npcs={int(agent_mask.sum())} | kinodynamic_feasible={int((feas[0] & agent_mask.to(device)).sum())}')


if __name__ == '__main__':
    demo_constraint_guided_sampling()
