from __future__ import annotations
from typing import Optional, Tuple
import torch

def _large_negative_for(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).min if dtype.is_floating_point else -1000000000.0

def rollout_constant_velocity(history: torch.Tensor, future_steps: int, dt: float=0.1) -> torch.Tensor:
    if history.dim() != 3:
        raise ValueError(f'history must have shape [B, 4, T], got {tuple(history.shape)}')
    last_state = history[:, :, -1]
    x0 = last_state[:, 0:1]
    y0 = last_state[:, 1:2]
    heading = last_state[:, 2:3]
    speed = last_state[:, 3:4]
    time_index = torch.arange(1, future_steps + 1, device=history.device, dtype=history.dtype).view(1, -1) * dt
    dx = speed * torch.cos(heading) * time_index
    dy = speed * torch.sin(heading) * time_index
    x = x0 + dx
    y = y0 + dy
    h = heading.expand(-1, future_steps)
    v = speed.expand(-1, future_steps)
    return torch.stack([x, y, h, v], dim=1)

def _target_proximity_score(ego_future: torch.Tensor, npc_future: torch.Tensor, dt: float=0.1, distance_scale: float=6.0, current_distance_scale: float=10.0, collision_margin: float=3.5, closing_speed_scale: float=4.0, time_discount: float=16.0) -> torch.Tensor:
    ego_xy = ego_future[:, :2, :]
    npc_xy = npc_future[:, :2, :]
    rel_xy = ego_xy - npc_xy
    dist = torch.linalg.norm(rel_xy, dim=1).clamp_min(0.0001)
    proximity = torch.exp(-0.5 * (dist / distance_scale).pow(2))
    overlap = torch.sigmoid((collision_margin - dist) / max(distance_scale * 0.2, 0.001))
    ego_vel = torch.diff(ego_xy, dim=-1, prepend=ego_xy[:, :, :1]) / dt
    npc_vel = torch.diff(npc_xy, dim=-1, prepend=npc_xy[:, :, :1]) / dt
    rel_vel = ego_vel - npc_vel
    closing_speed = (-torch.sum(rel_vel * (rel_xy / dist.unsqueeze(1)), dim=1)).clamp_min(0.0)
    closing = torch.tanh(closing_speed / max(closing_speed_scale, 0.001))
    steps = torch.arange(ego_future.shape[-1], device=ego_future.device, dtype=ego_future.dtype)
    time_weight = torch.exp(-steps / max(time_discount, 0.001)).view(1, -1)
    current_dist = dist[:, :1]
    current_proximity = torch.exp(-0.5 * (current_dist / current_distance_scale).pow(2)).squeeze(-1)
    per_step_score = time_weight * (0.5 * proximity + 0.3 * proximity * closing + 0.2 * overlap)
    return per_step_score.max(dim=-1).values + 0.35 * per_step_score.mean(dim=-1) + 0.25 * current_proximity

def select_interaction_target_agent(ego_history: torch.Tensor, agent_history: torch.Tensor, agent_mask: torch.Tensor, agent_future: Optional[torch.Tensor]=None, dt: float=0.1, distance_scale: float=6.0, current_distance_scale: float=10.0, collision_margin: float=3.5, closing_speed_scale: float=4.0, time_discount: float=16.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if agent_history.dim() != 4:
        raise ValueError(f'agent_history must have shape [B, K, 4, T], got {tuple(agent_history.shape)}')
    (batch_size, num_agents) = agent_history.shape[:2]
    device = agent_history.device
    if num_agents == 0:
        empty_idx = torch.zeros(batch_size, device=device, dtype=torch.long)
        empty_valid = torch.zeros(batch_size, device=device, dtype=torch.bool)
        empty_scores = torch.zeros(batch_size, 0, device=device, dtype=agent_history.dtype)
        return (empty_idx, empty_valid, empty_scores)
    future_steps = agent_future.shape[-1] if agent_future is not None else 60
    ego_future_prior = rollout_constant_velocity(ego_history, future_steps=future_steps, dt=dt)
    if agent_future is None:
        flat_agent_history = agent_history.reshape(batch_size * num_agents, 4, agent_history.shape[-1])
        agent_future_prior = rollout_constant_velocity(flat_agent_history, future_steps=future_steps, dt=dt).reshape(batch_size, num_agents, 4, future_steps)
    else:
        agent_future_prior = agent_future
    ego_expand = ego_future_prior.unsqueeze(1).expand(-1, num_agents, -1, -1)
    scores = _target_proximity_score(ego_future=ego_expand.reshape(batch_size * num_agents, 4, future_steps), npc_future=agent_future_prior.reshape(batch_size * num_agents, 4, future_steps), dt=dt, distance_scale=distance_scale, current_distance_scale=current_distance_scale, collision_margin=collision_margin, closing_speed_scale=closing_speed_scale, time_discount=time_discount).reshape(batch_size, num_agents)
    masked_scores = scores.masked_fill(~agent_mask, _large_negative_for(scores.dtype))
    target_idx = masked_scores.argmax(dim=1)
    has_valid = agent_mask.any(dim=1)
    return (target_idx, has_valid, scores)
