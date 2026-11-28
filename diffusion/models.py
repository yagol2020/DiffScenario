from typing import Optional, Tuple
import math
import torch
import torch.nn as nn

class SinusoidalDiffusionStepEmbeddings(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        assert dim > 2 and dim % 2 == 0, 'Embedding dimension must be even and > 2'
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / max(half_dim - 1, 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Conv1dBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, cond_emb_dim: Optional[int]=None):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels))
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        num_groups = min(8, out_channels)
        while out_channels % num_groups != 0:
            num_groups -= 1
        self.norm1 = nn.GroupNorm(num_groups, out_channels)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.act = nn.SiLU()
        self.residual_conv: Optional[nn.Conv1d] = None
        if in_channels != out_channels:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.cond_proj: Optional[nn.Sequential] = None
        if cond_emb_dim is not None:
            self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_emb_dim, out_channels))

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond_emb: Optional[torch.Tensor]=None) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act(h)
        time_emb = self.mlp(t_emb).unsqueeze(-1)
        h = h + time_emb
        if cond_emb is not None and self.cond_proj is not None:
            cond_out = self.cond_proj(cond_emb).unsqueeze(-1)
            h = h + cond_out
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.act(h)
        if self.residual_conv is not None:
            x = self.residual_conv(x)
        return h + x

class CrossAttentionBlock(nn.Module):

    def __init__(self, embed_dim: int, context_dim: int, num_heads: int=4, dropout: float=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(context_dim)
        self.context_proj = nn.Linear(context_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor, context: torch.Tensor, context_key_padding_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        q = self.norm_q(x)
        kv = self.context_proj(self.norm_kv(context))
        if context_key_padding_mask is not None:
            context_key_padding_mask = context_key_padding_mask.to(device=context.device)
            all_masked = context_key_padding_mask.all(dim=-1)
            if all_masked.any():
                context_key_padding_mask = context_key_padding_mask.clone()
                context_key_padding_mask[all_masked] = False
        (attn_out, _) = self.attn(query=q, key=kv, value=kv, key_padding_mask=context_key_padding_mask)
        return x + attn_out

class TemporalUNet(nn.Module):

    def __init__(self, feature_dim: int=4, map_embed_dim: int=256, history_embed_dim: int=128, base_channels: int=64, cross_attn_heads: int=4, ordered_npc_count: Optional[int]=None):
        super().__init__()
        self.time_emb_dim = base_channels * 4
        self.cond_emb_dim = base_channels * 4
        bottleneck_dim = base_channels * 4
        self.time_mlp = nn.Sequential(SinusoidalDiffusionStepEmbeddings(base_channels), nn.Linear(base_channels, self.time_emb_dim), nn.SiLU(), nn.Linear(self.time_emb_dim, self.time_emb_dim))
        self.route_global_proj = nn.Linear(history_embed_dim, self.cond_emb_dim)
        self.npc_global_proj = nn.Linear(history_embed_dim, self.cond_emb_dim)
        self.npc_slot_proj = None
        if ordered_npc_count is not None:
            self.npc_slot_proj = nn.Linear(int(ordered_npc_count) * history_embed_dim, self.cond_emb_dim)
            nn.init.zeros_(self.npc_slot_proj.weight)
            nn.init.zeros_(self.npc_slot_proj.bias)
        self.init_conv = nn.Conv1d(feature_dim, base_channels, kernel_size=3, padding=1)
        self.down1 = Conv1dBlock(base_channels, base_channels * 2, self.time_emb_dim, self.cond_emb_dim)
        self.pool1 = nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.down2 = Conv1dBlock(base_channels * 2, base_channels * 4, self.time_emb_dim, self.cond_emb_dim)
        self.pool2 = nn.AvgPool1d(kernel_size=2)
        self.down3 = Conv1dBlock(base_channels * 4, base_channels * 4, self.time_emb_dim, self.cond_emb_dim)
        self.pool3 = nn.AvgPool1d(kernel_size=2)
        self.mid_block1 = Conv1dBlock(base_channels * 4, bottleneck_dim, self.time_emb_dim, self.cond_emb_dim)
        self.mid_block2 = Conv1dBlock(bottleneck_dim, bottleneck_dim, self.time_emb_dim, self.cond_emb_dim)
        self.up1 = nn.ConvTranspose1d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up_block1 = Conv1dBlock(base_channels * 6, base_channels * 2, self.time_emb_dim, self.cond_emb_dim)
        self.up1_map_cross_attn = CrossAttentionBlock(embed_dim=base_channels * 2, context_dim=map_embed_dim, num_heads=cross_attn_heads)
        self.up2 = nn.ConvTranspose1d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1)
        self.up_block2 = Conv1dBlock(base_channels + base_channels * 4, base_channels, self.time_emb_dim, self.cond_emb_dim)
        self.up2_route_cross_attn = CrossAttentionBlock(embed_dim=base_channels, context_dim=history_embed_dim, num_heads=cross_attn_heads)
        self.up3 = nn.ConvTranspose1d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up_block3 = Conv1dBlock(base_channels * 4, base_channels * 2, self.time_emb_dim, self.cond_emb_dim)
        self.up3_npc_cross_attn = CrossAttentionBlock(embed_dim=base_channels * 2, context_dim=history_embed_dim, num_heads=cross_attn_heads)
        self.final_conv = nn.Conv1d(base_channels * 2, feature_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, map_context: torch.Tensor, route_context: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], npc_context: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], map_context_mask: Optional[torch.Tensor]=None) -> torch.Tensor:
        t_emb = self.time_mlp(t)
        (route_seq, route_global, route_mask) = route_context
        (npc_seq, npc_global, npc_mask) = npc_context
        cond_emb = self.route_global_proj(route_global) + self.npc_global_proj(npc_global)
        if self.npc_slot_proj is not None:
            ordered_tokens = npc_seq.masked_fill(npc_mask.unsqueeze(-1), 0.0)
            cond_emb = cond_emb + self.npc_slot_proj(ordered_tokens.flatten(1))
        x0 = self.init_conv(x)
        d1 = self.down1(x0, t_emb, cond_emb)
        p1 = self.pool1(d1)
        d2 = self.down2(p1, t_emb, cond_emb)
        p2 = self.pool2(d2)
        d3 = self.down3(p2, t_emb, cond_emb)
        p3 = self.pool3(d3)
        m = self.mid_block1(p3, t_emb, cond_emb)
        m = self.mid_block2(m, t_emb, cond_emb)
        u1 = self.up1(m)
        u1 = torch.cat([u1, d3], dim=1)
        u1 = self.up_block1(u1, t_emb, cond_emb)
        u1_seq = u1.permute(0, 2, 1)
        u1_seq = self.up1_map_cross_attn(u1_seq, map_context, map_context_mask)
        u1 = u1_seq.permute(0, 2, 1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d2], dim=1)
        u2 = self.up_block2(u2, t_emb, cond_emb)
        u2_seq = u2.permute(0, 2, 1)
        u2_seq = self.up2_route_cross_attn(u2_seq, route_seq, route_mask)
        u2 = u2_seq.permute(0, 2, 1)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d1], dim=1)
        u3 = self.up_block3(u3, t_emb, cond_emb)
        u3_seq = u3.permute(0, 2, 1)
        u3_seq = self.up3_npc_cross_attn(u3_seq, npc_seq, npc_mask)
        u3 = u3_seq.permute(0, 2, 1)
        out = self.final_conv(u3)
        return out
