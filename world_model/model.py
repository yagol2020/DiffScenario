from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn

EGO_FUTURE_OUTPUT_REPR = 'xy_cos_sin'
EGO_FUTURE_OUTPUT_CHANNELS = ('x', 'y', 'cos_heading', 'sin_heading')
EGO_FUTURE_OUTPUT_DIM = len(EGO_FUTURE_OUTPUT_CHANNELS)
WORLD_MODEL_HISTORY_STEPS = 20
EGO_FUTURE_OUTPUT_STEPS = 80
NPC_FUTURE_INPUT_REPR = EGO_FUTURE_OUTPUT_REPR
NPC_FUTURE_INPUT_CHANNELS = EGO_FUTURE_OUTPUT_CHANNELS
NPC_FUTURE_INPUT_DIM = len(NPC_FUTURE_INPUT_CHANNELS)


class SceneFusionEncoder(nn.Module):

    def __init__(self, ego_dim: int = 128, agent_dim: int = 128, map_dim: int = 256, fusion_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.ego_proj = nn.Linear(ego_dim, fusion_dim)
        self.agent_proj = nn.Linear(agent_dim, fusion_dim)
        self.map_proj = nn.Linear(map_dim, fusion_dim)
        self.agent_type_embed = nn.Parameter(torch.zeros(1, 1, fusion_dim))
        self.map_type_embed = nn.Parameter(torch.zeros(1, 1, fusion_dim))
        self.query_norm = nn.LayerNorm(fusion_dim)
        self.context_norm = nn.LayerNorm(fusion_dim)
        self.cross_attn = nn.MultiheadAttention(fusion_dim, num_heads, dropout=0.1, batch_first=True)
        self.ff_norm = nn.LayerNorm(fusion_dim)
        self.ff = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Dropout(0.1),
        )
        self.output_proj = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Linear(fusion_dim, fusion_dim),
        )

    def forward(
        self,
        ego_feat: torch.Tensor,
        agent_tokens: torch.Tensor,
        map_tokens: torch.Tensor,
        agent_mask: Optional[torch.Tensor] = None,
        map_token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = ego_feat.shape[0]
        query = self.ego_proj(ego_feat).unsqueeze(1)
        context_tokens = []
        context_invalid_masks = []
        agent_context = self.agent_proj(agent_tokens) + self.agent_type_embed
        context_tokens.append(agent_context)
        if agent_mask is None:
            agent_invalid = torch.zeros(B, agent_tokens.shape[1], dtype=torch.bool, device=agent_tokens.device)
        else:
            agent_invalid = ~agent_mask
        context_invalid_masks.append(agent_invalid)
        map_context = self.map_proj(map_tokens) + self.map_type_embed
        context_tokens.append(map_context)
        if map_token_mask is None:
            map_invalid = torch.zeros(B, map_tokens.shape[1], dtype=torch.bool, device=map_tokens.device)
        else:
            map_invalid = ~map_token_mask
        context_invalid_masks.append(map_invalid)
        context = torch.cat(context_tokens, dim=1)
        key_padding_mask = torch.cat(context_invalid_masks, dim=1)
        all_masked = key_padding_mask.all(dim=-1)
        if all_masked.any():
            key_padding_mask = key_padding_mask.clone()
            key_padding_mask[all_masked] = False
        context_norm = self.context_norm(context)
        (attn_out, _) = self.cross_attn(
            self.query_norm(query),
            context_norm,
            context_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        fused = query + attn_out
        fused = fused + self.ff(self.ff_norm(fused))
        scene_feat = self.output_proj(fused.squeeze(1))
        return scene_feat


class RiskHead(nn.Module):

    def __init__(self, scene_dim: int = 256, npc_dim: int = 128, num_risk_types: int = 1, hidden_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.npc_proj = nn.Linear(npc_dim, scene_dim)
        self.npc_type_embed = nn.Parameter(torch.zeros(1, 1, scene_dim))
        self.query_norm = nn.LayerNorm(scene_dim)
        self.context_norm = nn.LayerNorm(scene_dim)
        self.cross_attn = nn.MultiheadAttention(scene_dim, num_heads, dropout=0.1, batch_first=True)
        self.ff_norm = nn.LayerNorm(scene_dim)
        self.ff = nn.Sequential(
            nn.Linear(scene_dim, scene_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(scene_dim * 2, scene_dim),
            nn.Dropout(0.1),
        )
        self.mlp = nn.Sequential(
            nn.LayerNorm(scene_dim),
            nn.Linear(scene_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_risk_types),
        )

    def forward(
        self,
        scene_feat: torch.Tensor,
        npc_tokens: torch.Tensor,
        npc_mask: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> torch.Tensor:
        B = scene_feat.shape[0]
        query = scene_feat.unsqueeze(1)
        if npc_tokens.shape[1] == 0:
            fused = query
        else:
            context = self.npc_proj(npc_tokens) + self.npc_type_embed
            if npc_mask is None:
                key_padding_mask = torch.zeros(B, npc_tokens.shape[1], dtype=torch.bool, device=npc_tokens.device)
            else:
                key_padding_mask = ~npc_mask
            all_masked = key_padding_mask.all(dim=-1)
            if all_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked] = False
            context_norm = self.context_norm(context)
            (attn_out, _) = self.cross_attn(
                self.query_norm(query),
                context_norm,
                context_norm,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            if all_masked.any():
                attn_out = attn_out.masked_fill(all_masked.view(B, 1, 1), 0.0)
            fused = query + attn_out
        fused = fused + self.ff(self.ff_norm(fused))
        risk_context = fused.squeeze(1)
        logits = self.mlp(risk_context)
        if return_logits:
            return logits
        return torch.sigmoid(logits)
