from __future__ import annotations
from dataclasses import dataclass
import torch

INTERACTION_SCORE_NAME = 'counterfactual_ego_response_v1'


@dataclass(frozen=True)
class InteractionConfig:
    sigma_lon: float = 2.0
    sigma_lat: float = 0.5
    eps: float = 0.001
    conflict_d0: float = 2.5
    conflict_sigma: float = 4.0
    softmin_temp: float = 1.0
    approach_margin_steps: float = 10.0
    approach_sharpness_steps: float = 3.0
    softmax_beta: float = 5.0
    score_scale: float = 2.0


def constant_velocity_npc_baseline(npc_history: torch.Tensor, future_steps: int, dt: float = 0.1) -> torch.Tensor:
    if npc_history.dim() != 4:
        raise ValueError(f'npc_history must be [B, K, 4, T], got {tuple(npc_history.shape)}')
    last = npc_history[..., -1]
    x0 = last[..., 0]
    y0 = last[..., 1]
    heading = last[..., 2]
    speed = last[..., 3].clamp_min(0.0)
    time_index = torch.arange(1, int(future_steps) + 1, device=npc_history.device, dtype=npc_history.dtype).view(1, 1, -1) * float(dt)
    x = x0.unsqueeze(-1) + speed.unsqueeze(-1) * torch.cos(heading).unsqueeze(-1) * time_index
    y = y0.unsqueeze(-1) + speed.unsqueeze(-1) * torch.sin(heading).unsqueeze(-1) * time_index
    cos_heading = torch.cos(heading).unsqueeze(-1).expand_as(x)
    sin_heading = torch.sin(heading).unsqueeze(-1).expand_as(x)
    return torch.stack((x, y, cos_heading, sin_heading), dim=2)


def decompose_response(ego_cond: torch.Tensor, ego_base: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if ego_cond.dim() != 3 or ego_cond.shape[1] != 4:
        raise ValueError(f'ego_cond must be [B, 4, T], got {tuple(ego_cond.shape)}')
    if ego_base.shape != ego_cond.shape:
        raise ValueError(f'ego_cond/ego_base shape mismatch: {tuple(ego_cond.shape)} vs {tuple(ego_base.shape)}')
    cos_heading = ego_base[:, 2:3, :]
    sin_heading = ego_base[:, 3:4, :]
    delta_x = ego_cond[:, 0:1, :] - ego_base[:, 0:1, :]
    delta_y = ego_cond[:, 1:2, :] - ego_base[:, 1:2, :]
    lon = delta_x * cos_heading + delta_y * sin_heading
    lat = -delta_x * sin_heading + delta_y * cos_heading
    return (lon.squeeze(1), lat.squeeze(1))


def compute_interaction_score(
    ego_cond: torch.Tensor,
    ego_base: torch.Tensor,
    npc_future: torch.Tensor,
    npc_future_mask: torch.Tensor,
    config: InteractionConfig = InteractionConfig(),
    *,
    frozen_t_star: torch.Tensor | None = None,
) -> dict:
    """Counterfactual interaction intensity I (Eq. 5)."""
    base = ego_base.detach()
    valid = npc_future_mask.to(device=npc_future.device, dtype=torch.bool)
    (lon, lat) = decompose_response(ego_cond, base)
    rho = torch.sqrt((lon / config.sigma_lon).pow(2) + (lat / config.sigma_lat).pow(2) + config.eps * config.eps) - config.eps
    (B, T) = rho.shape
    dtype = rho.dtype
    device = rho.device
    npc_xy = npc_future[:, :, :2, :]
    base_xy = base[:, :2, :].unsqueeze(1)
    distances = torch.linalg.norm(npc_xy - base_xy, dim=2)
    agent_valid = valid.any(dim=-1)
    valid_time = valid & agent_valid.unsqueeze(-1)
    has_valid = valid_time.any(dim=(1, 2))
    large_distance = torch.full_like(distances, 10000.0)
    conflict_excess = torch.relu(distances - config.conflict_d0)
    conflict = torch.exp(-conflict_excess.pow(2) / (2.0 * config.conflict_sigma * config.conflict_sigma))
    conflict = torch.where(valid_time, conflict, torch.zeros_like(conflict))
    conflict_step = conflict.amax(dim=1)
    gate = torch.cummax(conflict_step, dim=-1).values
    masked_distance = torch.where(valid_time, distances, large_distance)
    softmin = -config.softmin_temp * torch.logsumexp(-masked_distance / config.softmin_temp, dim=1)
    step_index = torch.arange(T, device=device, dtype=dtype)
    approach_weights = torch.softmax(-softmin.detach() / max(config.softmin_temp, 1e-6), dim=-1)
    t_star = (approach_weights * step_index).sum(dim=-1).detach()
    if frozen_t_star is not None:
        t_star = frozen_t_star.detach().to(t_star)
    window = torch.sigmoid((t_star.unsqueeze(-1) + config.approach_margin_steps - step_index) / max(config.approach_sharpness_steps, 1e-6))
    weight = rho * gate * window
    logits = config.softmax_beta * weight
    scene_weights = torch.softmax(logits, dim=-1)
    raw_score = (scene_weights * weight).sum(dim=-1)
    score = torch.tanh(raw_score / max(config.score_scale, 1e-6))
    score = torch.where(has_valid, score, torch.zeros_like(score))
    return {
        'score': score,
        'raw_score': raw_score,
        'has_valid': has_valid,
        'rho': rho,
        'gate': gate,
        'window': window,
        't_star': t_star,
        'lon': lon,
        'lat': lat,
    }


def interaction_counterfactual(
    model,
    ctx: dict,
    ego_history: torch.Tensor,
    npc_history: torch.Tensor,
    npc_valid: torch.Tensor,
    npc_future: torch.Tensor,
    npc_future_mask: torch.Tensor,
    route_lanes: torch.Tensor,
    route_mask: torch.Tensor,
    config: InteractionConfig = InteractionConfig(),
    *,
    controlled_mask: torch.Tensor | None = None,
    dt: float | None = None,
) -> dict:
    npc_valid = npc_valid.to(device=npc_future.device, dtype=torch.bool)
    valid_time = npc_valid.unsqueeze(-1) & npc_future_mask.to(device=npc_future.device, dtype=torch.bool)
    controlled = npc_valid if controlled_mask is None else controlled_mask.bool() & npc_valid
    controlled_time = controlled.unsqueeze(-1) & valid_time
    with torch.no_grad():
        last = npc_history[..., -1:]
        cv = constant_velocity_npc_baseline(
            torch.where(torch.isfinite(last), last, 0.0),
            npc_future.shape[-1],
            dt=getattr(model, 'dt', 0.1) if dt is None else dt,
        ).to(npc_future.dtype)
        baseline = torch.where(controlled[:, :, None, None], cv, npc_future)
        baseline = torch.where(npc_valid[:, :, None, None], baseline, 0.0)
        support = npc_valid.unsqueeze(-1) & torch.isfinite(baseline).all(dim=2) & (~controlled.unsqueeze(-1) | torch.isfinite(last).all(dim=2))
        base_output = model.decode_ego(ctx, ego_history, npc_history, npc_valid, baseline, valid_time, route_lanes, route_mask)
        ego_base = base_output['traj'].detach()
    conditional_output = model.decode_ego(ctx, ego_history, npc_history, npc_valid, npc_future, valid_time, route_lanes, route_mask)
    ego_cond = conditional_output['traj']
    result = compute_interaction_score(ego_cond, ego_base, npc_future, controlled_time, config)
    supported = ~(controlled_time & ~support).any(dim=(1, 2))
    result['has_valid'] = result['has_valid'] & supported
    result['score'] = torch.where(result['has_valid'], result['score'], 0.0)
    result.update(ego_cond=ego_cond, ego_base=ego_base, npc_baseline=baseline, baseline_support=support)
    return result


def generated_interaction(model, ctx, batch, generated, config=InteractionConfig(), *, dt=None):
    valid = batch['npc_valid'].bool()
    controlled = batch.get('controlled_mask', valid).bool() & valid
    candidate = torch.where(controlled[:, :, None, None], generated, batch['npc_future'].detach().to(generated))
    mask = valid.unsqueeze(-1) & (controlled.unsqueeze(-1) | batch['npc_future_mask'].bool())
    result = interaction_counterfactual(
        model,
        ctx,
        batch['ego_history'],
        batch['npc_history'],
        valid,
        candidate,
        mask,
        batch['route_lanes'],
        batch['route_mask'],
        config,
        controlled_mask=controlled,
        dt=dt,
    )
    result.update(npc_candidate=candidate, npc_mask=mask)
    return result
