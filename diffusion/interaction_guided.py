from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

from dataset_process.dataset import build_diffusion_map_tensor, build_ego_route_from_trajectory
from dataset_process.map_arrays import repair_legacy_boundary_offsets
from dataset_process.trajectory_representation import REP_XY_COS_SIN, REP_XY_HEADING_SPEED, convert_representation
from world_model.interaction_metric import InteractionConfig, generated_interaction
from world_model.reactive_dataset import ReactiveWorldModelDataset, select_npc_slots
from world_model.reactive_model import reactive_backprop_forward_context

RISK_GRAD_PATHS = ('full', 'detach_ego_response')


@dataclass(frozen=True)
class InteractionLossConfig:
    metric: InteractionConfig = InteractionConfig()
    risk_grad_path: str = 'full'

    def __post_init__(self) -> None:
        if self.risk_grad_path not in RISK_GRAD_PATHS:
            raise ValueError(f'unknown risk_grad_path {self.risk_grad_path!r}; expected one of {RISK_GRAD_PATHS}')


def predict_npc_future_from_noise(
    predicted_noise: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    ddpm,
    normalizer,
    npc_history: torch.Tensor,
    npc_count: int,
    dt: float = 0.1,
) -> torch.Tensor:
    """Reconstruct one-step clean NPC future trajectories X_A_hat^+ from eps_theta(x_t, t, c)."""
    B = predicted_noise.shape[0]
    C = normalizer.mean.numel()
    K = min(int(npc_count), npc_history.shape[1])
    predicted_x0 = ddpm.predict_x0(x_t, t, predicted_noise)
    predicted_x0 = ddpm.clip_sample(predicted_x0)
    pred_agents_norm = predicted_x0[:, :K * C].reshape(B, K, C, -1)
    pred_agents = normalizer.denormalize(pred_agents_norm)
    return convert_representation(
        pred_agents,
        source=getattr(normalizer, 'trajectory_repr', REP_XY_HEADING_SPEED),
        target=REP_XY_COS_SIN,
        channel_dim=2,
        current_state=npc_history[:, :K, :, -1],
        dt=dt,
    )


def _connected_zero(reference: torch.Tensor) -> torch.Tensor:
    return reference.sum() * 0.0


def _ensure_connected(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if value.requires_grad:
        return value
    return value + _connected_zero(reference)


def _fixed_denominator_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.bool(), value, 0.0).mean()


def _masked_mean(value: torch.Tensor, mask: torch.Tensor) -> float:
    weights = mask.to(device=value.device, dtype=value.dtype)
    denom = weights.sum()
    if float(denom.detach()) <= 0.0:
        return 0.0
    return float((value * weights).sum().detach() / denom)


def _scene_risk_score(risk: torch.Tensor) -> torch.Tensor:
    if risk.dim() == 1:
        return risk
    if risk.dim() == 2:
        return risk.amax(dim=-1)
    raise ValueError(f'risk head output must be [B] or [B, num_risk_types], got {tuple(risk.shape)}')


def _risk_on_observed_steps(world_model, context: dict, batch: dict, response: dict, grad_path: str):
    valid = batch['npc_valid'].bool()
    mask = valid.unsqueeze(-1) & batch['npc_future_mask'].bool()
    candidate = response['npc_candidate']
    ego = response['ego_cond']
    if not torch.equal(mask, response['npc_mask']):
        candidate = torch.where(mask.unsqueeze(2), candidate, batch['npc_future'].detach().to(candidate))
        ego = world_model.decode_ego(
            context,
            batch['ego_history'],
            batch['npc_history'],
            valid,
            candidate,
            mask,
            batch['route_lanes'],
            batch['route_mask'],
        )['traj']
    ego_for_risk = ego if grad_path == 'full' else ego.detach()
    risk = world_model.predict_risk_from(context, candidate, mask, ego_response=ego_for_risk)
    finite = (torch.isfinite(candidate).all(dim=2) | ~mask).all(dim=(1, 2)) & torch.isfinite(ego).all(dim=(1, 2))
    return (risk, finite)


def compute_risk_interaction_objective(
    world_model,
    batch: dict,
    pred_npc_future: torch.Tensor,
    cfg: InteractionLossConfig = InteractionLossConfig(),
    compute_interaction: bool = True,
    *,
    dt: float | None = None,
) -> dict:
    """Evaluate differentiable scenario risk R and counterfactual interaction intensity I using frozen W_phi."""
    trainable = [name for (name, parameter) in world_model.named_parameters() if parameter.requires_grad]
    if trainable:
        raise RuntimeError(f'World model parameters must be frozen during Stage 2 fine-tuning: {trainable[:3]}')
    module_dt = float(dt) if dt is not None else float(getattr(world_model, 'dt', 0.1))
    npc_valid = batch['npc_valid'].to(dtype=torch.bool)
    npc_future_mask = batch['npc_future_mask'].to(dtype=torch.bool)
    controlled = batch.get('controlled_mask', npc_valid).to(dtype=torch.bool) & npc_valid

    with reactive_backprop_forward_context(world_model):
        with torch.no_grad():
            context = world_model.encode_context(
                batch['ego_history'],
                batch['agent_history'],
                batch['agent_mask'],
                batch['map_lanes'],
                batch['map_mask'],
            )
            context = {key: value.detach() if torch.is_tensor(value) else value for (key, value) in context.items()}

        response = generated_interaction(world_model, context, batch, pred_npc_future, cfg.metric, dt=module_dt)
        npc_future = response['npc_candidate']
        valid_time = response['npc_mask']
        controlled_time = controlled.unsqueeze(-1) & valid_time
        score = response['score']
        npc_baseline = response['npc_baseline']
        baseline_support = response['baseline_support']
        ego_baseline = response['ego_base']
        ego_candidate = response['ego_cond']

        (risk, risk_inputs_finite) = _risk_on_observed_steps(world_model, context, batch, response, cfg.risk_grad_path)
        scene_risk = _scene_risk_score(risk)

        controlled_scene = controlled_time.any(dim=(1, 2))
        support_ok = ~(controlled_time & ~baseline_support).flatten(1).any(dim=1)
        candidate_finite = (torch.isfinite(npc_future).all(dim=2) | ~valid_time).all(dim=(1, 2)) & torch.isfinite(ego_candidate).all(dim=(1, 2))
        baseline_finite = (torch.isfinite(npc_baseline).all(dim=2) | ~valid_time).all(dim=(1, 2)) & torch.isfinite(ego_baseline).all(dim=(1, 2))

        risk_scene = (controlled_time & npc_future_mask).any(dim=(1, 2))
        risk_valid = risk_scene & risk_inputs_finite & torch.isfinite(scene_risk)
        interaction_valid = controlled_scene & candidate_finite & baseline_finite & support_ok & response['has_valid'] & torch.isfinite(score)

        risk_objective = _ensure_connected(_fixed_denominator_mean(scene_risk, risk_valid), pred_npc_future)
        interaction_objective = (
            _ensure_connected(_fixed_denominator_mean(score, interaction_valid), pred_npc_future)
            if compute_interaction
            else _connected_zero(pred_npc_future)
        )

    return {
        'risk_objective': risk_objective,
        'interaction_objective': interaction_objective,
        'risk_mean': _masked_mean(scene_risk, risk_valid),
        'interaction_mean': _masked_mean(score, interaction_valid),
        'num_interaction_scenes': int(interaction_valid.sum()),
        'risk_coverage': float(risk_valid.to(score.dtype).mean()),
        'interaction_coverage': float(interaction_valid.to(score.dtype).mean()),
    }


class InteractionFinetuneDataset(ReactiveWorldModelDataset):

    def __init__(self, *, diffusion_trajectory_repr: str, diffusion_map_feature_dim: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.diffusion_trajectory_repr = diffusion_trajectory_repr
        diffusion_map_feature_dim = int(diffusion_map_feature_dim)
        if diffusion_map_feature_dim not in (2, 16):
            raise ValueError(f'diffusion_map_feature_dim must be 2 or 16, got {diffusion_map_feature_dim}')
        self.diffusion_map_feature_dim = diffusion_map_feature_dim

    def _diffusion_fields(self, arrays: dict) -> dict:
        ego_traj = arrays['ego_traj']
        agent_traj = arrays['agent_traj']
        agent_mask = arrays['agent_mask']
        map_features = arrays['map_features']
        t0 = self.past_steps
        future_slice = slice(t0 + 1, t0 + 1 + self.future_steps)
        (npc_traj, npc_mask, _) = select_npc_slots(
            agent_traj,
            agent_mask,
            past_steps=t0,
            future_steps=self.future_steps,
            npc_count=self.npc_count,
            min_future_valid_steps=self.min_future_valid_steps,
        )
        future_raw = npc_traj[:, future_slice, :]
        future_valid = npc_mask[:, future_slice].astype(bool, copy=False)
        diffusion_future = convert_representation(
            future_raw,
            source=REP_XY_HEADING_SPEED,
            target=self.diffusion_trajectory_repr,
            channel_dim=-1,
            current_state=npc_traj[:, t0, :],
        )
        diffusion_future = np.where(future_valid[:, :, None], diffusion_future, 0.0)
        ego_route = build_ego_route_from_trajectory(ego_traj, t0, self.future_steps)
        map_tensor = build_diffusion_map_tensor(
            map_features,
            arrays.get('map_mask'),
            feature_dim=self.diffusion_map_feature_dim,
            max_lanes=self.max_lanes,
            points_per_lane=self.points_per_lane,
        )
        return {
            'diffusion_agent_future': torch.from_numpy(np.ascontiguousarray(diffusion_future)).to(torch.float32).permute(0, 2, 1).contiguous(),
            'diffusion_ego_route': torch.from_numpy(np.ascontiguousarray(ego_route)).to(torch.float32).T.contiguous(),
            'map_tensor': torch.from_numpy(map_tensor).to(torch.float32),
        }

    def __getitem__(self, index: int) -> dict:
        arrays = dict(self._read_arrays(index))
        map_features = arrays.get('map_features')
        if map_features is not None:
            features = np.asarray(map_features)
            if features.ndim == 3 and features.shape[-1] >= 8:
                arrays['map_features'] = repair_legacy_boundary_offsets(features, arrays.get('map_mask'))
        sample = self._build_sample(arrays)
        sample.update(self._diffusion_fields(arrays))
        return sample
