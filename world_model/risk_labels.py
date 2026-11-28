from __future__ import annotations
from typing import Dict
import numpy as np

def compute_risk_labels(ego_future: np.ndarray, agent_future: np.ndarray, agent_mask_future: np.ndarray, dt: float=0.1, ttc_threshold: float=3.0, collision_distance: float=2.0, collision_distance_scale: float=2.0) -> Dict[str, float]:
    ego_xy = ego_future[:, :2]
    agent_xy = agent_future[:, :, :2]
    if agent_mask_future.any():
        ego_vel = np.diff(ego_xy, axis=0, prepend=ego_xy[:1]) / dt
        agent_vel = np.diff(agent_xy, axis=1, prepend=agent_xy[:, :1]) / dt
        rel_pos = agent_xy - ego_xy[None, :, :]
        rel_dist = np.linalg.norm(rel_pos, axis=-1)
        rel_dir = rel_pos / np.clip(rel_dist[..., None], 0.001, None)
        rel_vel = agent_vel - ego_vel[None, :, :]
        closing_speed = -np.sum(rel_vel * rel_dir, axis=-1)
        valid_closing = (closing_speed > 0.001) & agent_mask_future
        ttc = np.full_like(rel_dist, fill_value=np.inf, dtype=np.float32)
        ttc[valid_closing] = rel_dist[valid_closing] / np.clip(closing_speed[valid_closing], 0.001, None)
        if np.isfinite(ttc).any():
            min_ttc = float(np.min(ttc))
            ttc_risk = float(np.clip(1.0 - min_ttc / max(ttc_threshold, 0.001), 0.0, 1.0))
        else:
            ttc_risk = 0.0
        valid_dist = rel_dist[agent_mask_future]
        if valid_dist.size > 0:
            min_dist = float(np.min(valid_dist))
            dist_excess = max(min_dist - collision_distance, 0.0)
            proximity_risk = float(np.exp(-dist_excess / max(collision_distance_scale, 0.001)))
        else:
            proximity_risk = 0.0
        collision_risk = max(ttc_risk, proximity_risk)
    else:
        collision_risk = 0.0
    return {'collision_risk': collision_risk}
