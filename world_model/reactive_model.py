from __future__ import annotations
import contextlib
import json
from pathlib import Path
from typing import Iterator, Optional
import torch
import torch.nn as nn
from dataset_process.trajectory_representation import REP_XY_COS_SIN, REP_XY_HEADING_SPEED, convert_representation
from my_utils.shared_encoders import AgentTrajectoryUniEncoder, EgoHistoryEncoder, PolylineEncoder, sinusoidal_position_embedding
from world_model.model import EGO_FUTURE_OUTPUT_REPR, RiskHead, SceneFusionEncoder
from world_model.route_features import DEFAULT_MAX_ROUTE_LANES, ROUTE_FLAG_CHANNEL
REACTIVE_ARCHITECTURE_FILENAME = 'reactive_world_model_architecture.json'
REACTIVE_ARCHITECTURE_VERSION = 4
_SUPPORTED_VERSIONS = (3, REACTIVE_ARCHITECTURE_VERSION)
NPC_ROUTE_COORD_SCALE = 50.0
NPC_RELATIVE_SCALE = 20.0
NPC_EXTRAPOLATION_HORIZONS = (1.0, 2.0, 3.0)
NPC_STEP_FEATURE_DIM = 16
NPC_THREAT_FEATURE_DIM = 3
FRONT_GAP_MAX = 50.0
FRONT_GAP_LATERAL_TOLERANCE = 2.0

class ReactiveRolloutDecoder(nn.Module):

    def __init__(self, scene_dim: int, hidden_dim: int=256, num_heads: int=4, future_steps: int=80, past_steps: int=20, dt: float=0.1, decision_stride: int=5, reaction_lag_steps: int=3, architecture_version: int=REACTIVE_ARCHITECTURE_VERSION):
        super().__init__()
        if int(decision_stride) <= 0:
            raise ValueError('decision_stride must be positive')
        if int(future_steps) % int(decision_stride) != 0:
            raise ValueError(f'future_steps must be divisible by decision_stride, got {future_steps} / {decision_stride}')
        self.scene_dim = int(scene_dim)
        self.hidden_dim = int(hidden_dim)
        self.future_steps = int(future_steps)
        self.past_steps = int(past_steps)
        self.dt = float(dt)
        self.decision_stride = int(decision_stride)
        self.reaction_lag_steps = int(reaction_lag_steps)
        if architecture_version not in _SUPPORTED_VERSIONS:
            raise ValueError(f'unsupported decoder architecture version {architecture_version!r}')
        self.architecture_version = architecture_version
        self.num_decisions = self.future_steps // self.decision_stride
        self.npc_feature_mlp = nn.Sequential(nn.Linear(NPC_STEP_FEATURE_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.npc_query_norm = nn.LayerNorm(hidden_dim)
        self.npc_attn_norm = nn.LayerNorm(hidden_dim)
        self.npc_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
        self.route_point_mlp = nn.Sequential(nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.route_query_norm = nn.LayerNorm(hidden_dim)
        self.route_attn_norm = nn.LayerNorm(hidden_dim)
        self.route_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
        self.ego_feature_mlp = nn.Sequential(nn.Linear(5, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        if architecture_version == 3:
            self.threat_mlp = nn.Sequential(nn.Linear(NPC_THREAT_FEATURE_DIM, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
        self.init_hidden = nn.Linear(scene_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim * (4 if architecture_version == 3 else 3), hidden_dim)
        self.out = nn.Linear(hidden_dim, 2)
        nn.init.normal_(self.out.weight, std=0.001)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def _to_local(dx: torch.Tensor, dy: torch.Tensor, cos_h: torch.Tensor, sin_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (dx * cos_h + dy * sin_h, -dx * sin_h + dy * cos_h)

    def _npc_step_features(self, pos: torch.Tensor, heading_cos: torch.Tensor, heading_sin: torch.Tensor, velocity: torch.Tensor, valid: torch.Tensor, ego_xy: torch.Tensor, ego_cos: torch.Tensor, ego_sin: torch.Tensor, ego_velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (rel_x, rel_y) = self._to_local(pos[..., 0] - ego_xy[:, None, 0], pos[..., 1] - ego_xy[:, None, 1], ego_cos[:, None], ego_sin[:, None])
        rel_cos = heading_cos * ego_cos[:, None] + heading_sin * ego_sin[:, None]
        rel_sin = heading_sin * ego_cos[:, None] - heading_cos * ego_sin[:, None]
        (rel_vx, rel_vy) = self._to_local(velocity[..., 0] - ego_velocity[:, None, 0], velocity[..., 1] - ego_velocity[:, None, 1], ego_cos[:, None], ego_sin[:, None])
        distance = torch.sqrt(rel_x.pow(2) + rel_y.pow(2) + 1e-06)
        closing_speed = -(rel_x * rel_vx + rel_y * rel_vy) / distance
        inverse_ttc = (closing_speed / distance).clamp(0.0, 2.0)
        features = [rel_x / NPC_RELATIVE_SCALE, rel_y / NPC_RELATIVE_SCALE, rel_cos, rel_sin, rel_vx / NPC_RELATIVE_SCALE, rel_vy / NPC_RELATIVE_SCALE, distance / NPC_RELATIVE_SCALE, closing_speed / NPC_RELATIVE_SCALE, inverse_ttc, valid]
        for horizon in NPC_EXTRAPOLATION_HORIZONS:
            (future_x, future_y) = self._to_local(pos[..., 0] + velocity[..., 0] * horizon - (ego_xy[:, None, 0] + ego_velocity[:, None, 0] * horizon), pos[..., 1] + velocity[..., 1] * horizon - (ego_xy[:, None, 1] + ego_velocity[:, None, 1] * horizon), ego_cos[:, None], ego_sin[:, None])
            features.append(future_x / NPC_RELATIVE_SCALE)
            features.append(future_y / NPC_RELATIVE_SCALE)
        feature = torch.stack(features, dim=-1)
        return (feature * valid.unsqueeze(-1), rel_x, rel_y, distance, inverse_ttc)

    def _v3_threat_values(self, rel_x: torch.Tensor, rel_y: torch.Tensor, distance: torch.Tensor, inverse_ttc: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B = rel_x.shape[0]
        device = rel_x.device
        any_valid = valid.any(dim=1)
        large = torch.full_like(distance, 10000.0)
        min_distance = torch.where(valid, distance, large).amin(dim=1).clamp_max(FRONT_GAP_MAX)
        min_distance = torch.where(any_valid, min_distance, distance.new_full((B,), FRONT_GAP_MAX))
        max_inverse_ttc = torch.where(valid, inverse_ttc, torch.full_like(inverse_ttc, -1.0)).amax(dim=1).clamp_min(0.0)
        max_inverse_ttc = torch.where(any_valid, max_inverse_ttc, torch.zeros(B, dtype=rel_x.dtype, device=device))
        is_front = valid & (rel_y.abs() < FRONT_GAP_LATERAL_TOLERANCE) & (rel_x > 0.0)
        front_gap = torch.where(is_front, rel_x, large).amin(dim=1)
        front_gap = torch.where(is_front.any(dim=1), front_gap, torch.full_like(front_gap, FRONT_GAP_MAX))
        return torch.stack((min_distance / NPC_RELATIVE_SCALE, max_inverse_ttc, front_gap / NPC_RELATIVE_SCALE), dim=-1)

    def _npc_velocity(self, xy: torch.Tensor, mask: torch.Tensor, npc_history: torch.Tensor) -> torch.Tensor:
        (B, K, _, T) = xy.shape
        device = xy.device
        dtype = xy.dtype
        diff_velocity = (xy[..., 1:] - xy[..., :-1]) / self.dt
        diff_velocity = torch.cat((torch.zeros(B, K, 2, 1, device=device, dtype=dtype), diff_velocity), dim=-1)
        previous_mask = torch.zeros_like(mask)
        previous_mask[..., 1:] = mask[..., :-1]
        diff_valid = mask & previous_mask
        index = torch.arange(1, T + 1, device=device, dtype=torch.long).view(1, 1, T)
        last_valid = torch.cummax(index * diff_valid.long(), dim=-1).values - 1
        gather_index = last_valid.clamp_min(0).unsqueeze(2).expand(B, K, 2, T)
        filled = torch.gather(diff_velocity, dim=-1, index=gather_index)
        first_speed = npc_history[:, :, 3, 0].clamp_min(0.0)
        first_heading = npc_history[:, :, 2, 0]
        fallback = torch.stack((first_speed * torch.cos(first_heading), first_speed * torch.sin(first_heading)), dim=-1).unsqueeze(-1)
        fallback = fallback.expand(B, K, 2, T)
        return torch.where((last_valid >= 0).unsqueeze(2), filled, fallback)

    def _npc_context(self, features: torch.Tensor, valid: torch.Tensor, query_state: torch.Tensor) -> torch.Tensor:
        (B, K, _) = features.shape
        if K == 0:
            return features.new_zeros(B, self.hidden_dim)
        hidden = self.npc_feature_mlp(features)
        key_padding_mask = ~valid
        all_masked = key_padding_mask.all(dim=-1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked] = False
        keys = self.npc_attn_norm(hidden)
        query = self.npc_query_norm(query_state).unsqueeze(1)
        (attn_out, _) = self.npc_attn(query, keys, keys, key_padding_mask=key_padding_mask, need_weights=False)
        if all_masked.any():
            attn_out = attn_out.masked_fill(all_masked.view(B, 1, 1), 0.0)
        return attn_out.squeeze(1)

    def _route_context(self, route_lanes: torch.Tensor, route_mask: torch.Tensor, ego_xy: torch.Tensor, ego_cos: torch.Tensor, ego_sin: torch.Tensor, query_state: torch.Tensor) -> torch.Tensor:
        (B, R, P, _) = route_lanes.shape
        if R * P == 0:
            return route_lanes.new_zeros(B, self.hidden_dim)
        mask = route_mask.to(device=route_lanes.device, dtype=route_lanes.dtype)
        route_xy = route_lanes[..., :2] - ego_xy[:, None, None, :]
        (local_x, local_y) = self._to_local(route_xy[..., 0], route_xy[..., 1], ego_cos[:, None, None], ego_sin[:, None, None])
        (dir_x, dir_y) = self._to_local(route_lanes[..., 2], route_lanes[..., 3], ego_cos[:, None, None], ego_sin[:, None, None])
        points = torch.stack((local_x, local_y, dir_x, dir_y), dim=-1) / NPC_ROUTE_COORD_SCALE
        points = points.reshape(B, R * P, 4) * mask.reshape(B, R * P, 1)
        hidden = self.route_point_mlp(points)
        key_padding_mask = ~route_mask.reshape(B, R * P)
        all_masked = key_padding_mask.all(dim=-1)
        route_valid = ~all_masked
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked] = False
        keys = self.route_attn_norm(hidden)
        query = self.route_query_norm(query_state).unsqueeze(1)
        (attn_out, _) = self.route_attn(query, keys, keys, key_padding_mask=key_padding_mask, need_weights=False)
        return attn_out.squeeze(1) * route_valid.unsqueeze(-1).to(attn_out.dtype)

    def forward(self, scene_feat: torch.Tensor, ego_current: torch.Tensor, npc_history: torch.Tensor, npc_valid: torch.Tensor, npc_future: torch.Tensor, npc_future_mask: torch.Tensor, route_lanes: torch.Tensor, route_mask: torch.Tensor) -> dict:
        B = scene_feat.shape[0]
        device = scene_feat.device
        dtype = scene_feat.dtype
        npc_valid = npc_valid.to(device=device, dtype=torch.bool)
        npc_future_mask = npc_future_mask.to(device=device, dtype=torch.bool)
        history_xcs = convert_representation(npc_history, source=REP_XY_HEADING_SPEED, target=REP_XY_COS_SIN, channel_dim=2)
        npc_full = torch.cat((history_xcs, npc_future), dim=-1)
        xy = npc_full[:, :, :2, :]
        history_valid = npc_valid.unsqueeze(-1) & (history_xcs[:, :, :2, :].abs().sum(dim=2) > 1e-05)
        mask_full = torch.cat((history_valid, npc_future_mask & npc_valid.unsqueeze(-1)), dim=-1)
        velocity = self._npc_velocity(xy, mask_full, npc_history)
        x = ego_current[:, 0]
        y = ego_current[:, 1]
        heading = ego_current[:, 2]
        speed = ego_current[:, 3].clamp_min(0.0)
        hidden = torch.tanh(self.init_hidden(scene_feat))
        (pos_x, pos_y, cos_out, sin_out) = ([], [], [], [])
        (speed_out, accel_out, curvature_out) = ([], [], [])
        for decision in range(self.num_decisions):
            step = decision * self.decision_stride
            observation = max(0, self.past_steps + step - self.reaction_lag_steps)
            observation = min(observation, npc_full.shape[-1] - 1)
            ego_xy = torch.stack((x, y), dim=-1)
            ego_cos = torch.cos(heading)
            ego_sin = torch.sin(heading)
            ego_velocity = torch.stack((speed * ego_cos, speed * ego_sin), dim=-1)
            npc_pos = npc_full[:, :, :2, observation]
            npc_cos = npc_full[:, :, 2, observation]
            npc_sin = npc_full[:, :, 3, observation]
            npc_vel = velocity[:, :, :, observation]
            npc_obs_valid = mask_full[:, :, observation] & npc_valid
            (features, rel_x, rel_y, distance, inverse_ttc) = self._npc_step_features(npc_pos, npc_cos, npc_sin, npc_vel, npc_obs_valid.to(dtype=dtype), ego_xy, ego_cos, ego_sin, ego_velocity)
            npc_ctx = self._npc_context(features, npc_obs_valid, hidden)
            route_ctx = self._route_context(route_lanes, route_mask, ego_xy, ego_cos, ego_sin, hidden)
            ego_features = torch.stack((x / NPC_ROUTE_COORD_SCALE, y / NPC_ROUTE_COORD_SCALE, ego_cos, ego_sin, speed / NPC_RELATIVE_SCALE), dim=-1)
            contexts = [npc_ctx, route_ctx, self.ego_feature_mlp(ego_features)]
            if self.architecture_version == 3:
                threat = self._v3_threat_values(rel_x, rel_y, distance, inverse_ttc, npc_obs_valid)
                contexts.append(self.threat_mlp(threat))
            hidden = self.gru(torch.cat(contexts, dim=-1), hidden)
            (accel, curvature) = self.out(hidden).unbind(dim=-1)
            if self.architecture_version == 3:
                accel = torch.where(accel >= 0, 4.0 * accel.tanh(), 8.0 * accel.tanh())
                curvature = 0.3 * curvature.tanh()
            else:
                accel = torch.where(accel >= 0, 4.0 * torch.tanh(accel / 4.0), 8.0 * torch.tanh(accel / 8.0))
                curvature = 0.3 * torch.tanh(curvature / 0.3)
            for _ in range(self.decision_stride):
                speed = (speed + accel * self.dt).clamp_min(0.0)
                heading = heading + curvature * speed * self.dt
                x = x + speed * torch.cos(heading) * self.dt
                y = y + speed * torch.sin(heading) * self.dt
                pos_x.append(x)
                pos_y.append(y)
                cos_out.append(torch.cos(heading))
                sin_out.append(torch.sin(heading))
                speed_out.append(speed)
                accel_out.append(accel)
                curvature_out.append(curvature)
        traj = torch.stack((torch.stack(pos_x, dim=1), torch.stack(pos_y, dim=1), torch.stack(cos_out, dim=1), torch.stack(sin_out, dim=1)), dim=1)
        return {'traj': traj, 'speed': torch.stack(speed_out, dim=1), 'accel': torch.stack(accel_out, dim=1), 'curvature': torch.stack(curvature_out, dim=1)}
_REACTIVE_CONSTRUCTOR_KEYS = ('feature_dim', 'past_steps', 'future_steps', 'max_lanes', 'points_per_lane', 'map_feature_dim', 'ego_embed_dim', 'agent_embed_dim', 'map_embed_dim', 'npc_embed_dim', 'fusion_dim', 'num_risk_types', 'dt', 'num_npcs', 'decision_stride', 'reaction_lag_steps', 'max_route_lanes')

class ReactiveWorldModel(nn.Module):

    def __init__(self, feature_dim: int=4, past_steps: int=20, future_steps: int=80, max_lanes: int=128, points_per_lane: int=10, map_feature_dim: int=16, ego_embed_dim: int=128, agent_embed_dim: int=128, map_embed_dim: int=256, npc_embed_dim: int=128, fusion_dim: int=256, num_risk_types: int=1, dt: float=0.1, num_npcs: int=4, decision_stride: int=5, reaction_lag_steps: int=3, max_route_lanes: int=DEFAULT_MAX_ROUTE_LANES, architecture_version: int=REACTIVE_ARCHITECTURE_VERSION):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.past_steps = int(past_steps)
        self.future_steps = int(future_steps)
        self.max_lanes = int(max_lanes)
        self.points_per_lane = int(points_per_lane)
        self.map_feature_dim = int(map_feature_dim)
        self.ego_embed_dim = int(ego_embed_dim)
        self.agent_embed_dim = int(agent_embed_dim)
        self.map_embed_dim = int(map_embed_dim)
        self.npc_embed_dim = int(npc_embed_dim)
        self.fusion_dim = int(fusion_dim)
        self.num_risk_types = int(num_risk_types)
        self.dt = float(dt)
        self.num_npcs = int(num_npcs)
        self.decision_stride = int(decision_stride)
        self.reaction_lag_steps = int(reaction_lag_steps)
        self.max_route_lanes = int(max_route_lanes)
        self.ego_past_traj_encoder = EgoHistoryEncoder(feature_dim=self.feature_dim, embed_dim=self.ego_embed_dim, max_len=self.past_steps + 1)
        self.npcs_past_traj_encoder = AgentTrajectoryUniEncoder(feature_dim=self.feature_dim, hidden_dim=64, embed_dim=self.agent_embed_dim, max_len=self.past_steps + 1)
        self.npc_future_encoder = AgentTrajectoryUniEncoder(feature_dim=self.feature_dim, hidden_dim=64, embed_dim=self.npc_embed_dim, max_len=self.future_steps)
        self.lane_encoder = PolylineEncoder(embed_dim=self.map_embed_dim, points_per_lane=self.points_per_lane, feature_dim=self.map_feature_dim)
        self.register_buffer('lane_pos_embed', sinusoidal_position_embedding(self.max_lanes, self.map_embed_dim, torch.device('cpu')), persistent=False)
        self.lane_self_attn = nn.TransformerEncoderLayer(d_model=self.map_embed_dim, nhead=4, dim_feedforward=self.map_embed_dim * 2, dropout=0.1, batch_first=True, activation='gelu')
        self.scene_fusion = SceneFusionEncoder(ego_dim=self.ego_embed_dim, agent_dim=self.agent_embed_dim, map_dim=self.map_embed_dim, fusion_dim=self.fusion_dim)
        self.rollout_decoder = ReactiveRolloutDecoder(scene_dim=self.fusion_dim, hidden_dim=self.fusion_dim, future_steps=self.future_steps, past_steps=self.past_steps, dt=self.dt, decision_stride=self.decision_stride, reaction_lag_steps=self.reaction_lag_steps, architecture_version=architecture_version)
        self.risk_head = RiskHead(scene_dim=self.fusion_dim, npc_dim=self.npc_embed_dim, num_risk_types=self.num_risk_types)
        sample_count = len(range(0, self.future_steps, max(1, self.decision_stride)))
        response_dim = sample_count * 3
        self.ego_response_encoder = nn.Sequential(nn.LayerNorm(response_dim), nn.Linear(response_dim, self.fusion_dim), nn.GELU(), nn.Linear(self.fusion_dim, self.npc_embed_dim))
        self.ego_response_gate = nn.Parameter(torch.zeros(self.npc_embed_dim))

    def encode_map(self, map_lanes: torch.Tensor, map_mask: Optional[torch.Tensor]=None) -> tuple[torch.Tensor, torch.Tensor]:
        if map_mask is None:
            map_mask = map_lanes[..., :2].abs().sum(dim=-1) > 1e-05
        lane_token_mask = map_mask.any(dim=-1)
        map_lanes = map_lanes.clone()
        map_lanes[..., ROUTE_FLAG_CHANNEL] = 0.0
        lane_feats = self.lane_encoder(map_lanes, map_mask=map_mask)
        L = lane_feats.shape[1]
        if L <= self.lane_pos_embed.shape[0]:
            position_embed = self.lane_pos_embed[:L]
        else:
            position_embed = sinusoidal_position_embedding(L, lane_feats.shape[-1], lane_feats.device)
        lane_feats = lane_feats + position_embed.unsqueeze(0)
        lane_padding_mask = ~lane_token_mask
        all_masked = lane_padding_mask.all(dim=-1)
        if all_masked.any():
            lane_padding_mask = lane_padding_mask.clone()
            lane_padding_mask[all_masked] = False
        lane_feats = self.lane_self_attn(lane_feats, src_key_padding_mask=lane_padding_mask)
        lane_feats = lane_feats.masked_fill(~lane_token_mask.unsqueeze(-1), 0.0)
        return (lane_feats, lane_token_mask)

    def encode_context(self, ego_history: torch.Tensor, agent_history: torch.Tensor, agent_mask: torch.Tensor, map_lanes: torch.Tensor, map_mask: torch.Tensor) -> dict:
        ego_feat = self.ego_past_traj_encoder(ego_history)
        (agent_tokens, _) = self.npcs_past_traj_encoder(agent_history, agent_mask)
        (map_tokens, map_token_mask) = self.encode_map(map_lanes, map_mask)
        scene_feat = self.scene_fusion(ego_feat, agent_tokens, map_tokens, agent_mask=agent_mask, map_token_mask=map_token_mask)
        return {'scene_feat': scene_feat, 'ego_feat': ego_feat, 'agent_tokens': agent_tokens, 'map_tokens': map_tokens, 'map_token_mask': map_token_mask}

    def _encode_npc_future(self, npc_future: torch.Tensor, npc_future_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        npc_mask = npc_future_mask.to(device=npc_future.device, dtype=torch.bool).any(dim=-1)
        (npc_tokens, _) = self.npc_future_encoder(npc_future, npc_mask, time_mask=npc_future_mask)
        return (npc_tokens, npc_mask)

    def decode_ego(self, ctx: dict, ego_history: torch.Tensor, npc_history: torch.Tensor, npc_valid: torch.Tensor, npc_future: torch.Tensor, npc_future_mask: torch.Tensor, route_lanes: torch.Tensor, route_mask: torch.Tensor) -> dict:
        return self.rollout_decoder(ctx['scene_feat'], ego_history[:, :, -1], npc_history, npc_valid, npc_future, npc_future_mask, route_lanes, route_mask)

    def _ego_response_token(self, npc_future: torch.Tensor, ego_response: torch.Tensor, npc_mask: torch.Tensor, npc_future_mask: torch.Tensor) -> torch.Tensor:
        T = npc_future.shape[-1]
        indices = torch.arange(0, T, max(1, self.decision_stride), device=npc_future.device)
        npc_xy = npc_future[:, :, :2, :][..., indices]
        ego_xy = ego_response[:, None, :2, :][..., indices]
        time_valid = npc_future_mask.to(device=npc_future.device, dtype=torch.bool)[..., indices] & npc_mask.unsqueeze(-1)
        time_valid = time_valid.unsqueeze(2)
        relative = torch.where(time_valid, npc_xy - ego_xy, torch.zeros_like(npc_xy))
        distance = torch.linalg.norm(relative, dim=2) * time_valid.squeeze(2).to(relative.dtype)
        feature = torch.cat((relative.flatten(2), distance), dim=-1)
        token = self.ego_response_encoder(feature)
        gate = self.ego_response_gate
        return token * gate * npc_mask.unsqueeze(-1).to(token.dtype)

    def predict_risk_from(self, ctx: dict, npc_future: torch.Tensor, npc_future_mask: torch.Tensor, ego_response: Optional[torch.Tensor]=None, return_logits: bool=False) -> torch.Tensor:
        (npc_tokens, npc_mask) = self._encode_npc_future(npc_future, npc_future_mask)
        if ego_response is not None:
            npc_tokens = npc_tokens + self._ego_response_token(npc_future, ego_response, npc_mask, npc_future_mask)
        return self.risk_head(ctx['scene_feat'], npc_tokens, npc_mask, return_logits=return_logits)

    def predict_risk_with_response(self, ctx: dict, ego_history: torch.Tensor, npc_history: torch.Tensor, npc_valid: torch.Tensor, npc_future: torch.Tensor, npc_future_mask: torch.Tensor, route_lanes: torch.Tensor, route_mask: torch.Tensor, ego_response: Optional[torch.Tensor]=None, return_logits: bool=False) -> torch.Tensor:
        if ego_response is None:
            ego_output = self.decode_ego(ctx, ego_history, npc_history, npc_valid, npc_future, npc_future_mask, route_lanes, route_mask)
            ego_response = ego_output['traj']
        return self.predict_risk_from(ctx, npc_future, npc_future_mask, ego_response=ego_response, return_logits=return_logits)

    def forward(self, ego_history: torch.Tensor, agent_history: torch.Tensor, agent_mask: torch.Tensor, map_lanes: torch.Tensor, map_mask: torch.Tensor, route_lanes: torch.Tensor, route_mask: torch.Tensor, npc_history: torch.Tensor, npc_valid: torch.Tensor, npc_future: torch.Tensor, npc_future_mask: torch.Tensor, detach_ego_for_risk: bool=False) -> dict:
        ctx = self.encode_context(ego_history, agent_history, agent_mask, map_lanes, map_mask)
        ego_output = self.decode_ego(ctx, ego_history, npc_history, npc_valid, npc_future, npc_future_mask, route_lanes, route_mask)
        traj = ego_output['traj']
        ego_response = traj.detach() if detach_ego_for_risk else traj
        risk = self.predict_risk_from(ctx, npc_future, npc_future_mask, ego_response=ego_response)
        return {'ego_future': traj, 'risk': risk, 'speed': ego_output['speed'], 'accel': ego_output['accel'], 'curvature': ego_output['curvature']}

    def architecture_metadata(self) -> dict:
        metadata = {'architecture': 'ReactiveWorldModel', 'version': self.rollout_decoder.architecture_version, 'ego_future_output_repr': EGO_FUTURE_OUTPUT_REPR, 'ego_future_output_channels': ['x', 'y', 'cos_heading', 'sin_heading'], 'npc_future_input_repr': REP_XY_COS_SIN, 'npc_history_input_repr': REP_XY_HEADING_SPEED, 'npc_future_input_count': self.num_npcs, 'context_agent_count': None}
        for key in _REACTIVE_CONSTRUCTOR_KEYS:
            metadata[key] = getattr(self, key)
        return metadata

def save_reactive_architecture(model: ReactiveWorldModel, ckpt_dir: str | Path, extra: Optional[dict]=None) -> Path:
    ckpt_path = Path(ckpt_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    metadata = model.architecture_metadata()
    if extra:
        metadata.update(extra)
    target = ckpt_path / REACTIVE_ARCHITECTURE_FILENAME
    with open(target, 'w', encoding='utf-8') as file:
        json.dump(metadata, file, indent=2)
    return target

def load_reactive_architecture(ckpt_dir: str | Path) -> dict:
    path = Path(ckpt_dir) / REACTIVE_ARCHITECTURE_FILENAME
    if not path.exists():
        raise RuntimeError(f'reactive world model architecture metadata is missing: {path}')
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)

def build_reactive_world_model(metadata: dict) -> ReactiveWorldModel:
    version = metadata.get('version')
    if version not in _SUPPORTED_VERSIONS:
        raise RuntimeError(f'unsupported reactive world model version {version!r}; expected one of {_SUPPORTED_VERSIONS}')
    kwargs = {key: metadata[key] for key in _REACTIVE_CONSTRUCTOR_KEYS if key in metadata}
    return ReactiveWorldModel(architecture_version=version, **kwargs)

def validate_reactive_architecture(ckpt_dir: str | Path, *, expected_version: Optional[int]=None, expected_num_npcs: Optional[int]=None, expected_past_steps: Optional[int]=None, expected_future_steps: Optional[int]=None, expected_decision_stride: Optional[int]=None, expected_reaction_lag_steps: Optional[int]=None, expected_max_route_lanes: Optional[int]=None, expected_output_repr: Optional[str]=EGO_FUTURE_OUTPUT_REPR) -> None:
    metadata = load_reactive_architecture(ckpt_dir)
    if metadata.get('version') not in _SUPPORTED_VERSIONS:
        raise RuntimeError(f"unsupported reactive world model version {metadata.get('version')!r}")
    expected = {'version': expected_version, 'num_npcs': expected_num_npcs, 'past_steps': expected_past_steps, 'future_steps': expected_future_steps, 'decision_stride': expected_decision_stride, 'reaction_lag_steps': expected_reaction_lag_steps, 'max_route_lanes': expected_max_route_lanes, 'ego_future_output_repr': expected_output_repr}
    mismatched = {key: (metadata.get(key), value) for (key, value) in expected.items() if value is not None and metadata.get(key) != value}
    if mismatched:
        raise RuntimeError('reactive world model checkpoint metadata mismatch: ' + ', '.join((f'{key}: checkpoint={actual!r} expected={wanted!r}' for (key, (actual, wanted)) in mismatched.items())))

def prepare_reactive_world_model_for_backprop(model: nn.Module) -> None:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    for submodule in model.modules():
        if isinstance(submodule, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            submodule.eval()
        if isinstance(submodule, nn.MultiheadAttention):
            submodule.dropout = 0.0

def _model_has_cuda_rnn(model: nn.Module) -> bool:
    if not torch.backends.cudnn.enabled:
        return False
    rnn_types = (nn.GRU, nn.RNN, nn.LSTM)
    for module in model.modules():
        if not isinstance(module, rnn_types):
            continue
        parameters = list(module.parameters(recurse=False))
        if not parameters:
            parameters = list(module.parameters())
        if any((parameter.is_cuda for parameter in parameters)):
            return True
    return False

@contextlib.contextmanager
def reactive_backprop_forward_context(model: nn.Module) -> Iterator[None]:
    if _model_has_cuda_rnn(model):
        with torch.backends.cudnn.flags(enabled=False):
            yield
    else:
        yield
