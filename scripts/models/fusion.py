from __future__ import annotations

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    def __init__(self, token_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(token_dim, 1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.float()
        scores = self.score(tokens).squeeze(-1).masked_fill(mask <= 0, -1e9)
        weights = torch.softmax(scores, dim=-1) * mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.sum(tokens * weights.unsqueeze(-1), dim=1)



class GroupTokenFusion(nn.Module):
    def __init__(self, token_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.pool = AttentionPool(token_dim)
        self.norm = nn.LayerNorm(token_dim)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.encoder(tokens, src_key_padding_mask=mask <= 0)
        pooled = self.pool(encoded, mask)
        return encoded, self.norm(pooled)



class CrossAttentionFusion(nn.Module):
    def __init__(self, token_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(token_dim)
        self.ctx_norm = nn.LayerNorm(token_dim)
        self.attn = nn.MultiheadAttention(token_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(token_dim)
        self.ffn = nn.Sequential(
            nn.Linear(token_dim, token_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim * 4, token_dim),
        )
        self.out_norm = nn.LayerNorm(token_dim)

    def forward(self, query: torch.Tensor, context_tokens: torch.Tensor, context_mask: torch.Tensor) -> torch.Tensor:
        if context_tokens.shape[1] == 0:
            return query
        safe_mask = context_mask.float().clone()
        no_context = safe_mask.sum(dim=1) <= 0
        if torch.any(no_context):
            safe_mask[no_context, 0] = 1.0
        attended, _ = self.attn(
            self.q_norm(query).unsqueeze(1),
            self.ctx_norm(context_tokens),
            self.ctx_norm(context_tokens),
            key_padding_mask=safe_mask <= 0,
        )
        fused = self.attn_norm(query + attended.squeeze(1))
        return self.out_norm(fused + self.ffn(fused))



class WeatherResidualModulation(nn.Module):
    def __init__(self, model_dim: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        self.delta = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, model_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, z_site: torch.Tensor, z_wx: torch.Tensor) -> torch.Tensor:
        gate = self.gate(torch.cat([z_site, z_wx], dim=-1))
        delta = self.delta(z_wx)
        return self.norm(z_site + gate * delta)


