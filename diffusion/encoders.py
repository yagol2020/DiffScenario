from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
from dataset_process.trajectory_representation import REP_XY_COS_SIN, REP_XY_HEADING_SPEED, convert_representation
from my_utils.shared_encoders import AgentTrajectoryUniEncoder, sinusoidal_position_embedding

def _large_negative_for(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).min if dtype.is_floating_point else -1000000000.0

class MapEncoder(nn.Module):
    _ON_ROUTE_CHANNEL = 14

    def __init__(self, points_per_lane: int, embed_dim: int=256, max_lanes: int=64, hidden_dim: int=64, point_attn_chunk_size: int=32768, map_feature_dim: int=2):
        super().__init__()
        map_feature_dim = int(map_feature_dim)
        if map_feature_dim not in (2, 16):
            raise ValueError(f'MapEncoder map_feature_dim must be 2 or 16, got {map_feature_dim}')
        self.points_per_lane = points_per_lane
        self.max_lanes = max_lanes
        self.embed_dim = embed_dim
        self.point_attn_chunk_size = point_attn_chunk_size
        self.map_feature_dim = map_feature_dim
        self.point_mlp = nn.Sequential(nn.Linear(map_feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embed_dim))
        self.register_buffer('point_pos_embed', sinusoidal_position_embedding(points_per_lane, embed_dim, torch.device('cpu')), persistent=False)
        point_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2, dropout=0.1, batch_first=True, activation='gelu')
        self.point_attn = nn.TransformerEncoder(point_layer, num_layers=1)
        self.pool_query = nn.Linear(embed_dim, 1)
        self.register_buffer('lane_pos_embed', sinusoidal_position_embedding(max_lanes, embed_dim, torch.device('cpu')), persistent=False)
        self.lane_self_attn = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 2, dropout=0.1, batch_first=True, activation='gelu')

    def _prepare_features(self, map_tensor: torch.Tensor) -> torch.Tensor:
        if map_tensor.dim() == 4:
            (B, lanes, points, feature_dim) = map_tensor.shape
        elif map_tensor.dim() == 3:
            (B, lanes, flat_dim) = map_tensor.shape
            feature_dim = self.map_feature_dim
            if flat_dim != self.points_per_lane * feature_dim:
                raise ValueError(f'flat map_tensor last dimension must equal points_per_lane * map_feature_dim={self.points_per_lane} * {feature_dim} = {self.points_per_lane * feature_dim}, got {flat_dim}')
            points = self.points_per_lane
            map_tensor = map_tensor.view(B, lanes, points, feature_dim)
        else:
            raise ValueError(f'map_tensor must be [B, L, P, F] or [B, L, P*F], got {tuple(map_tensor.shape)}')
        if (lanes, points) != (self.max_lanes, self.points_per_lane):
            raise ValueError(f'map_tensor lane/point axes do not match the encoder: got {(lanes, points)}, expected {(self.max_lanes, self.points_per_lane)}')
        if feature_dim != self.map_feature_dim:
            raise ValueError(f'map_tensor feature dim {feature_dim} does not match MapEncoder map_feature_dim={self.map_feature_dim}')
        return map_tensor

    def _normalize_features(self, points: torch.Tensor) -> torch.Tensor:
        if self.map_feature_dim == 2:
            return points / 50.0
        scale = points.new_ones(self.map_feature_dim)
        scale[0:2] = 50.0
        scale[2:4] = 10.0
        scale[4:8] = 5.0
        normalized = points / scale
        normalized[..., self._ON_ROUTE_CHANNEL] = 0.0
        return normalized

    def _geometry_valid_mask(self, points: torch.Tensor) -> torch.Tensor:
        geometry = points if self.map_feature_dim == 2 else points[..., :8]
        return geometry.abs().sum(dim=-1) > 1e-05

    def forward(self, map_tensor: torch.Tensor) -> torch.Tensor:
        points = self._prepare_features(map_tensor)
        B = points.shape[0]
        valid_points = self._geometry_valid_mask(points)
        x = self.point_mlp(self._normalize_features(points).masked_fill(~valid_points.unsqueeze(-1), 0.0))
        if self.points_per_lane <= self.point_pos_embed.shape[0]:
            point_pe = self.point_pos_embed[:self.points_per_lane]
        else:
            point_pe = sinusoidal_position_embedding(self.points_per_lane, self.embed_dim, x.device)
        x = x + point_pe.view(1, 1, self.points_per_lane, self.embed_dim)
        x = x.reshape(B * self.max_lanes, self.points_per_lane, self.embed_dim)
        point_padding_mask = ~valid_points.reshape(B * self.max_lanes, self.points_per_lane)
        all_masked = point_padding_mask.all(dim=-1)
        if all_masked.any():
            point_padding_mask = point_padding_mask.clone()
            point_padding_mask[all_masked] = False
        if x.shape[0] > self.point_attn_chunk_size:
            chunks = []
            for start in range(0, x.shape[0], self.point_attn_chunk_size):
                end = min(start + self.point_attn_chunk_size, x.shape[0])
                chunks.append(self.point_attn(x[start:end], src_key_padding_mask=point_padding_mask[start:end]))
            x = torch.cat(chunks, dim=0)
        else:
            x = self.point_attn(x, src_key_padding_mask=point_padding_mask)
        valid_flat = valid_points.reshape(B * self.max_lanes, self.points_per_lane)
        pool_logits = self.pool_query(x).squeeze(-1)
        pool_logits = pool_logits.masked_fill(~valid_flat, _large_negative_for(pool_logits.dtype))
        any_valid_point = valid_flat.any(dim=-1, keepdim=True)
        pool_logits = torch.where(any_valid_point, pool_logits, torch.zeros_like(pool_logits))
        pool_weights = torch.softmax(pool_logits, dim=-1)
        lane_tokens = (x * pool_weights.unsqueeze(-1)).sum(dim=1)
        lane_valid = valid_points.any(dim=-1)
        lane_tokens = lane_tokens.reshape(B, self.max_lanes, self.embed_dim)
        lane_tokens = lane_tokens.masked_fill(~lane_valid.unsqueeze(-1), 0.0)
        if self.max_lanes <= self.lane_pos_embed.shape[0]:
            lane_pe = self.lane_pos_embed[:self.max_lanes]
        else:
            lane_pe = sinusoidal_position_embedding(self.max_lanes, self.embed_dim, lane_tokens.device)
        lane_tokens = lane_tokens + lane_pe.unsqueeze(0)
        lane_padding_mask = ~lane_valid
        all_lane_masked = lane_padding_mask.all(dim=-1)
        if all_lane_masked.any():
            lane_padding_mask = lane_padding_mask.clone()
            lane_padding_mask[all_lane_masked] = False
        lane_tokens = self.lane_self_attn(lane_tokens, src_key_padding_mask=lane_padding_mask)
        lane_tokens = lane_tokens.masked_fill(~lane_valid.unsqueeze(-1), 0.0)
        return lane_tokens

class NPCPastTrajectoryEncoder(nn.Module):

    def __init__(self, feature_dim: int=4, hidden_dim: int=64, embed_dim: int=128, num_heads: int=4, num_layers: int=2, max_agents: int=10, max_history_len: int=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_agents = max_agents
        self.encoder = AgentTrajectoryUniEncoder(feature_dim=feature_dim, hidden_dim=hidden_dim, embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, max_len=max_history_len)

    def forward(self, agent_history: torch.Tensor, agent_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (B, N, _C, _T) = agent_history.shape
        device = agent_history.device
        agent_mask = agent_mask.to(device=device, dtype=torch.bool)
        if agent_mask.shape[1] != N:
            if agent_mask.shape[1] > N:
                agent_mask = agent_mask[:, :N]
            else:
                pad = torch.zeros(B, N - agent_mask.shape[1], dtype=torch.bool, device=device)
                agent_mask = torch.cat([agent_mask, pad], dim=1)
        (npc_tokens, npc_global) = self.encoder(agent_history, agent_mask)
        npc_tokens = npc_tokens.masked_fill(~agent_mask.unsqueeze(-1), 0.0)
        npc_padding_mask = ~agent_mask
        all_masked = npc_padding_mask.all(dim=-1)
        if all_masked.any():
            npc_padding_mask = npc_padding_mask.clone()
            npc_padding_mask[all_masked] = False
        return (npc_tokens, npc_global, npc_padding_mask)

def npc_history_xy_heading_speed_to_xy_cos_sin(agent_history: torch.Tensor) -> torch.Tensor:
    converted = convert_representation(agent_history, source=REP_XY_HEADING_SPEED, target=REP_XY_COS_SIN, channel_dim=2)
    valid_timestep = agent_history.abs().sum(dim=2, keepdim=True) > 1e-05
    return torch.where(valid_timestep, converted, torch.zeros_like(converted))

class EgoRouteEncoder(nn.Module):

    def __init__(self, route_dim: int=2, hidden_dim: int=64, embed_dim: int=128, num_heads: int=4, max_route_len: int=256):
        super().__init__()
        self.embed_dim = embed_dim
        self.route_point_encoder = nn.Sequential(nn.Linear(route_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embed_dim), nn.ReLU())
        self.register_buffer('route_pos_embed', sinusoidal_position_embedding(max_route_len, embed_dim, torch.device('cpu')), persistent=False)
        route_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2, dropout=0.1, batch_first=True, activation='gelu')
        self.route_attn = nn.TransformerEncoder(route_layer, num_layers=1)
        self.route_proj = nn.Linear(embed_dim, embed_dim)
        self.global_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, ego_route: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if ego_route is None:
            raise ValueError('ego_route 不能为空；采样阶段应先构造默认 ego route')
        if ego_route.dim() != 3:
            raise ValueError(f'ego_route 期望 [B, 2, R] 或 [B, R, 2], 实际 {tuple(ego_route.shape)}')
        if ego_route.shape[1] == 2:
            route_xy = ego_route.transpose(1, 2)
        else:
            route_xy = ego_route[..., :2]
        R = route_xy.shape[1]
        device = route_xy.device
        route_valid = route_xy.abs().sum(dim=-1) > 1e-05
        all_route_masked = ~route_valid.any(dim=-1)
        if all_route_masked.any():
            route_valid = route_valid.clone()
            route_valid[all_route_masked, 0] = True
        route_tokens = self.route_point_encoder(route_xy)
        if R <= self.route_pos_embed.shape[0]:
            route_pe = self.route_pos_embed[:R]
        else:
            route_pe = sinusoidal_position_embedding(R, self.embed_dim, device)
        route_tokens = route_tokens + route_pe.unsqueeze(0)
        route_padding_mask = ~route_valid
        route_tokens = self.route_attn(route_tokens, src_key_padding_mask=route_padding_mask)
        route_tokens = self.route_proj(route_tokens)
        route_tokens = route_tokens.masked_fill(route_padding_mask.unsqueeze(-1), 0.0)
        valid_context = (~route_padding_mask).float().unsqueeze(-1)
        route_global = (route_tokens * valid_context).sum(dim=1) / valid_context.sum(dim=1).clamp_min(1.0)
        route_global = self.global_proj(route_global)
        return (route_tokens, route_global, route_padding_mask)
