from __future__ import annotations

import torch
import torch.nn as nn

from .fusion import AttentionPool


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)



class StationVariateEncoder(nn.Module):
    def __init__(
        self,
        awos_feature_dim: int,
        metar_feature_dim: int,
        type_vocab_size: int,
        source_vocab_size: int,
        model_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        use_awos: bool = True,
        use_metar: bool = True,
    ) -> None:
        super().__init__()
        self.awos_feature_dim = awos_feature_dim
        self.metar_feature_dim = metar_feature_dim
        self.total_feature_dim = awos_feature_dim + metar_feature_dim
        self.use_awos = use_awos
        self.use_metar = use_metar
        self.type_projections = nn.ModuleList([nn.Linear(4, model_dim) for _ in range(type_vocab_size)])
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.var_embedding = nn.Embedding(self.total_feature_dim, model_dim)
        self.type_embedding = nn.Embedding(type_vocab_size, model_dim)
        self.source_embedding = nn.Embedding(source_vocab_size, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=model_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.cross_variable_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = AttentionPool(model_dim)
        self.norm = nn.LayerNorm(model_dim)
        self.output_dim = model_dim

    def _encode_modality(
        self,
        values: torch.Tensor,
        missing_mask: torch.Tensor,
        observed_mask: torch.Tensor,
        time_deltas: torch.Tensor,
        type_ids: torch.Tensor,
        source_ids: torch.Tensor,
        var_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, history_length, feature_dim = values.shape
        device = values.device
        values_by_var = values.float().transpose(1, 2)
        missing_by_var = missing_mask.float().transpose(1, 2)
        observed_by_var = observed_mask.float().unsqueeze(1).expand(-1, feature_dim, -1)
        time_by_var = time_deltas.float().unsqueeze(1).expand(-1, feature_dim, -1)
        inputs = torch.stack([values_by_var, missing_by_var, observed_by_var, time_by_var], dim=-1)

        type_ids = type_ids.long()
        if type_ids.dim() == 2:
            type_ids_1d = type_ids[0]
        else:
            type_ids_1d = type_ids
            type_ids = type_ids.unsqueeze(0).expand(batch_size, -1)
        source_ids = source_ids.long()
        if source_ids.dim() == 1:
            source_ids = source_ids.unsqueeze(0).expand(batch_size, -1)

        hidden = torch.zeros(batch_size, feature_dim, history_length, self.output_dim, device=device)
        for type_index, projection in enumerate(self.type_projections):
            variable_mask = type_ids_1d == type_index
            if torch.any(variable_mask):
                hidden[:, variable_mask, :, :] = projection(inputs[:, variable_mask, :, :])
        hidden = torch.relu(hidden)
        conv_in = hidden.reshape(batch_size * feature_dim, history_length, self.output_dim).transpose(1, 2)
        conv_out = self.temporal_conv(conv_in).transpose(1, 2).reshape(
            batch_size, feature_dim, history_length, self.output_dim
        )

        weights = observed_by_var * (1.0 - missing_by_var)
        fallback = weights.sum(dim=-1, keepdim=True) <= 0
        if torch.any(fallback):
            weights = torch.where(fallback, observed_by_var, weights)
        fallback = weights.sum(dim=-1, keepdim=True) <= 0
        if torch.any(fallback):
            weights = torch.where(fallback, torch.ones_like(weights), weights)
        pooled = (conv_out * weights.unsqueeze(-1)).sum(dim=2) / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        var_ids = torch.arange(var_offset, var_offset + feature_dim, device=device).unsqueeze(0).expand(batch_size, -1)
        pooled = pooled + self.var_embedding(var_ids) + self.type_embedding(type_ids) + self.source_embedding(source_ids)
        token_mask = (observed_by_var.sum(dim=-1) > 0).float()
        return pooled, token_mask

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = []
        masks = []
        if self.use_awos:
            awos_tokens, awos_mask = self._encode_modality(
                batch["awos_values"],
                batch["awos_missing_mask"],
                batch["awos_observed_mask"],
                batch["awos_time_deltas_min"],
                batch["awos_type_ids"],
                batch["awos_source_ids"],
                var_offset=0,
            )
            tokens.append(awos_tokens)
            masks.append(awos_mask)
        if self.use_metar:
            metar_tokens, metar_mask = self._encode_modality(
                batch["metar_values"],
                batch["metar_missing_mask"],
                batch["metar_observed_mask"],
                batch["metar_time_deltas_min"],
                batch["metar_type_ids"],
                batch["metar_source_ids"],
                var_offset=self.awos_feature_dim,
            )
            tokens.append(metar_tokens)
            masks.append(metar_mask)
        if not tokens:
            raise ValueError("At least one of AWOS or METAR must be enabled for StationVariateEncoder.")
        station_tokens = torch.cat(tokens, dim=1)
        station_mask = torch.cat(masks, dim=1)
        safe_mask = station_mask.clone()
        no_tokens = safe_mask.sum(dim=1) <= 0
        if torch.any(no_tokens):
            safe_mask[no_tokens, 0] = 1.0
        encoded = self.cross_variable_encoder(station_tokens, src_key_padding_mask=safe_mask <= 0)
        pooled = self.pool(encoded, safe_mask)
        return encoded, self.norm(pooled)



class BackgroundGridEncoder(nn.Module):
    def __init__(
        self,
        grib_feature_dim: int,
        patch_size: int,
        model_dim: int = 96,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(grib_feature_dim * 3, model_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(model_dim, model_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, patch_size * patch_size, model_dim))
        self.query_proj = nn.Linear(model_dim, model_dim)
        self.attn = nn.MultiheadAttention(model_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(model_dim)
        self.output_dim = model_dim

    def forward(self, batch: dict[str, torch.Tensor], z_profile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        values = batch["grib_patch_values"].float()
        missing = batch["grib_patch_missing_mask"].float()
        valid = batch["grib_patch_valid_mask"].float()
        grid_input = torch.cat([values, missing, valid], dim=1)
        grid_hidden = self.grid_encoder(grid_input)
        tokens = grid_hidden.flatten(2).transpose(1, 2) + self.position_embedding[:, : grid_hidden.shape[2] * grid_hidden.shape[3], :]
        spatial_mask = (valid.sum(dim=1).flatten(1) > 0).float()
        no_valid = spatial_mask.sum(dim=1) <= 0
        if torch.any(no_valid):
            spatial_mask[no_valid, :] = 1.0
        query = self.query_proj(z_profile).unsqueeze(1)
        attended, _ = self.attn(query, tokens, tokens, key_padding_mask=spatial_mask <= 0)
        pooled = self.norm(z_profile + attended.squeeze(1))
        return tokens, pooled

