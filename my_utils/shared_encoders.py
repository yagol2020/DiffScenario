from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn

def large_negative_for_dtype(dtype: torch.dtype) -> float:
    return torch.finfo(dtype).min if dtype.is_floating_point else -1000000000.0

def sinusoidal_position_embedding(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pe = torch.zeros(length, dim, device=device)
    position = torch.arange(0, length, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

class SpatioTemporalBlock(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int=4, ff_mult: int=4, dropout: float=0.1):
        super().__init__()
        self.norm_t = nn.LayerNorm(embed_dim)
        self.time_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(embed_dim)
        self.agent_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_f = nn.LayerNorm(embed_dim)
        ff_dim = embed_dim * ff_mult
        self.ff = nn.Sequential(nn.Linear(embed_dim, ff_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff_dim, embed_dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, agent_key_padding_mask: Optional[torch.Tensor], time_key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        (B, K, T, D) = x.shape
        h = self.norm_t(x).reshape(B * K, T, D)
        if time_key_padding_mask is not None:
            time_kpm = time_key_padding_mask.reshape(B * K, T)
            all_time_masked = time_kpm.all(dim=-1)
            if all_time_masked.any():
                time_kpm = time_kpm.clone()
                time_kpm[all_time_masked] = False
        else:
            time_kpm = None
        (h, _) = self.time_attn(h, h, h, key_padding_mask=time_kpm, need_weights=False)
        x = x + h.reshape(B, K, T, D)
        h = self.norm_a(x).permute(0, 2, 1, 3).reshape(B * T, K, D)
        if agent_key_padding_mask is not None:
            kpm = agent_key_padding_mask.unsqueeze(1).expand(B, T, K).reshape(B * T, K)
            all_masked = kpm.all(dim=-1)
            if all_masked.any():
                kpm = kpm.clone()
                kpm[all_masked] = False
        else:
            kpm = None
        (h, _) = self.agent_attn(h, h, h, key_padding_mask=kpm, need_weights=False)
        x = x + h.reshape(B, T, K, D).permute(0, 2, 1, 3)
        x = x + self.ff(self.norm_f(x))
        return x

class AgentTrajectoryUniEncoder(nn.Module):

    def __init__(self, feature_dim: int=4, hidden_dim: int=64, embed_dim: int=128, num_heads: int=4, num_layers: int=2, dropout: float=0.1, max_len: int=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embed_dim))
        self.register_buffer('pos_embed', sinusoidal_position_embedding(max_len, embed_dim, torch.device('cpu')), persistent=False)
        self.blocks = nn.ModuleList([SpatioTemporalBlock(embed_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)])
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(self, traj: torch.Tensor, mask: torch.Tensor, time_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor]:
        (B, K, _C, T) = traj.shape
        D = self.embed_dim
        mask = mask.to(device=traj.device, dtype=torch.bool)
        if time_mask is None:
            time_mask = torch.ones(B, K, T, dtype=torch.bool, device=traj.device)
        else:
            time_mask = time_mask.to(device=traj.device, dtype=torch.bool)
            if time_mask.shape[-1] != T:
                if time_mask.shape[-1] > T:
                    time_mask = time_mask[..., :T]
                else:
                    pad = torch.zeros(*time_mask.shape[:-1], T - time_mask.shape[-1], dtype=torch.bool, device=traj.device)
                    time_mask = torch.cat([time_mask, pad], dim=-1)
        time_mask = time_mask & mask.unsqueeze(-1)
        valid_agent = mask & time_mask.any(dim=-1)
        x = self.mlp(traj.permute(0, 1, 3, 2))
        if T > self.pos_embed.shape[0]:
            pe = sinusoidal_position_embedding(T, D, x.device)
        else:
            pe = self.pos_embed[:T]
        x = x + pe.view(1, 1, T, D)
        key_padding_mask = ~valid_agent
        time_key_padding_mask = ~time_mask
        for block in self.blocks:
            x = block(x, key_padding_mask, time_key_padding_mask)
        x = self.norm_out(x)
        time_indices = torch.arange(T, device=traj.device).view(1, 1, T)
        last_valid_index = torch.where(time_mask, time_indices, torch.zeros_like(time_indices)).amax(dim=-1)
        gather_index = last_valid_index.view(B, K, 1, 1).expand(B, K, 1, D)
        per_agent = x.gather(dim=2, index=gather_index).squeeze(2)
        weights = valid_agent.float()
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_feat = (per_agent * weights.unsqueeze(-1)).sum(dim=1) / denom
        per_agent = per_agent.masked_fill(~valid_agent.unsqueeze(-1), 0.0)
        return (per_agent, global_feat)

class EgoHistoryEncoder(nn.Module):

    def __init__(self, feature_dim: int=4, embed_dim: int=128, num_heads: int=4, num_layers: int=2, dropout: float=0.1, max_len: int=128):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(nn.Linear(feature_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim))
        self.register_buffer('pos_embed', sinusoidal_position_embedding(max_len, embed_dim, torch.device('cpu')), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2, dropout=dropout, batch_first=True, activation='gelu')
        self.attn = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, ego_history: torch.Tensor) -> torch.Tensor:
        x = self.mlp(ego_history.transpose(1, 2))
        T = x.shape[1]
        if T <= self.pos_embed.shape[0]:
            pe = self.pos_embed[:T]
        else:
            pe = sinusoidal_position_embedding(T, self.embed_dim, x.device)
        x = x + pe.unsqueeze(0)
        x = self.attn(x)
        x = self.norm(x)
        return x[:, -1, :]

class PolylineEncoder(nn.Module):

    def __init__(self, embed_dim: int=256, points_per_lane: int=10, feature_dim: int=2, hidden_dim: int=64, num_heads: int=4, num_layers: int=1, dropout: float=0.1, coord_scale: float=50.0, point_attn_chunk_size: int=32768):
        super().__init__()
        self.embed_dim = embed_dim
        self.coord_scale = coord_scale
        self.feature_dim = feature_dim
        self.point_attn_chunk_size = point_attn_chunk_size
        self.point_mlp = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embed_dim))
        self.register_buffer('point_pos_embed', sinusoidal_position_embedding(points_per_lane, embed_dim, torch.device('cpu')), persistent=False)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 2, dropout=dropout, batch_first=True, activation='gelu')
        self.point_attn = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.pool_query = nn.Linear(embed_dim, 1)

    def forward(self, map_lanes: torch.Tensor, map_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        (B, L, P, _) = map_lanes.shape
        D = self.embed_dim
        if map_mask is None:
            map_mask = map_lanes[..., :2].abs().sum(dim=-1) > 1e-05
        x = map_lanes.clone()
        coord_dims = min(8, x.shape[-1])
        x[..., :coord_dims] = x[..., :coord_dims] / self.coord_scale
        if x.shape[-1] != self.feature_dim:
            if x.shape[-1] > self.feature_dim:
                x = x[..., :self.feature_dim]
            else:
                pad_shape = (*x.shape[:-1], self.feature_dim - x.shape[-1])
                x = torch.cat([x, torch.zeros(pad_shape, device=x.device, dtype=x.dtype)], dim=-1)
        x = self.point_mlp(x.reshape(B * L, P, self.feature_dim))
        if P <= self.point_pos_embed.shape[0]:
            pe = self.point_pos_embed[:P]
        else:
            pe = sinusoidal_position_embedding(P, D, x.device)
        x = x + pe.unsqueeze(0)
        point_padding_mask = ~map_mask.reshape(B * L, P)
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
        logits = self.pool_query(x).squeeze(-1)
        logits = logits.masked_fill(~map_mask.reshape(B * L, P), large_negative_for_dtype(logits.dtype))
        weights = torch.softmax(logits, dim=-1)
        lane_feat = (x * weights.unsqueeze(-1)).sum(dim=1)
        lane_valid = map_mask.any(dim=-1).reshape(B * L, 1)
        lane_feat = lane_feat.masked_fill(~lane_valid, 0.0)
        return lane_feat.reshape(B, L, D)
