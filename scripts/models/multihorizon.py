from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .encoders import BackgroundGridEncoder, MLPEncoder, StationVariateEncoder
from .fusion import CrossAttentionFusion, GroupTokenFusion, WeatherResidualModulation

@dataclass
class MultiHorizonOutput:
    flight_logits: torch.Tensor
    precip_logits: torch.Tensor
    z_site: torch.Tensor
    z_bg: torch.Tensor
    z_site_conditioned: torch.Tensor



class StationGridMultiHorizonModel(nn.Module):
    """Station variate encoder + weather phenomenon modulation + GRIB patch encoder."""

    def __init__(
        self,
        awos_feature_dim: int,
        metar_feature_dim: int,
        grib_feature_dim: int,
        grib_patch_size: int,
        airport_static_dim: int,
        num_airports: int,
        horizons: list[int],
        type_vocab_size: int,
        source_vocab_size: int,
        awos_station_indices: list[int] | None = None,
        metar_station_indices: list[int] | None = None,
        awos_wx_indices: list[int] | None = None,
        metar_wx_indices: list[int] | None = None,
        hidden_dim: int = 96,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizons = [int(value) for value in horizons]
        self.hidden_dim = hidden_dim
        awos_station_indices = list(range(awos_feature_dim)) if awos_station_indices is None else list(awos_station_indices)
        metar_station_indices = list(range(metar_feature_dim)) if metar_station_indices is None else list(metar_station_indices)
        awos_wx_indices = [] if awos_wx_indices is None else list(awos_wx_indices)
        metar_wx_indices = [] if metar_wx_indices is None else list(metar_wx_indices)
        self.use_awos_station = len(awos_station_indices) > 0
        self.use_metar_station = len(metar_station_indices) > 0
        self.use_awos_wx = len(awos_wx_indices) > 0
        self.use_metar_wx = len(metar_wx_indices) > 0
        self.register_buffer("awos_station_indices", torch.as_tensor(awos_station_indices, dtype=torch.long), persistent=False)
        self.register_buffer("metar_station_indices", torch.as_tensor(metar_station_indices, dtype=torch.long), persistent=False)
        self.register_buffer("awos_wx_indices", torch.as_tensor(awos_wx_indices, dtype=torch.long), persistent=False)
        self.register_buffer("metar_wx_indices", torch.as_tensor(metar_wx_indices, dtype=torch.long), persistent=False)

        self.airport_embedding = nn.Embedding(num_airports, hidden_dim)
        self.airport_static_encoder = MLPEncoder(airport_static_dim, hidden_dim, dropout=dropout)
        self.airport_profile_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.station_encoder = StationVariateEncoder(
            awos_feature_dim=len(awos_station_indices),
            metar_feature_dim=len(metar_station_indices),
            type_vocab_size=type_vocab_size,
            source_vocab_size=source_vocab_size,
            model_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=max(1, num_layers),
            dropout=dropout,
            use_awos=self.use_awos_station,
            use_metar=self.use_metar_station,
        )
        if self.use_awos_wx or self.use_metar_wx:
            self.wx_encoder = StationVariateEncoder(
                awos_feature_dim=len(awos_wx_indices),
                metar_feature_dim=len(metar_wx_indices),
                type_vocab_size=type_vocab_size,
                source_vocab_size=source_vocab_size,
                model_dim=hidden_dim,
                num_heads=num_heads,
                num_layers=1,
                dropout=dropout,
                use_awos=self.use_awos_wx,
                use_metar=self.use_metar_wx,
            )
            self.wx_modulation = WeatherResidualModulation(hidden_dim, dropout=dropout)
        else:
            self.wx_encoder = None
            self.wx_modulation = None
        self.site_fusion = GroupTokenFusion(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.background_encoder = BackgroundGridEncoder(
            grib_feature_dim=grib_feature_dim,
            patch_size=grib_patch_size,
            model_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.cross_fusion = CrossAttentionFusion(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.horizon_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.prediction_trunk = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 3),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
        )
        self.flight_head = nn.Linear(hidden_dim, 4)
        self.precip_head = nn.Linear(hidden_dim, 3)
        self.flight_conditional_head = nn.Linear(hidden_dim, 2)
        self.precip_conditional_head = nn.Linear(hidden_dim, 2)
        self.station_time_calibration_trunk = nn.Sequential(
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )
        self.flight_station_time_bias_head = nn.Linear(hidden_dim, 4)
        self.precip_station_time_bias_head = nn.Linear(hidden_dim, 3)
        self.flight_conditional_station_time_bias_head = nn.Linear(hidden_dim, 2)
        self.precip_conditional_station_time_bias_head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.flight_station_time_bias_head.weight)
        nn.init.zeros_(self.flight_station_time_bias_head.bias)
        nn.init.zeros_(self.precip_station_time_bias_head.weight)
        nn.init.zeros_(self.precip_station_time_bias_head.bias)
        nn.init.zeros_(self.flight_conditional_station_time_bias_head.weight)
        nn.init.zeros_(self.flight_conditional_station_time_bias_head.bias)
        nn.init.zeros_(self.precip_conditional_station_time_bias_head.weight)
        nn.init.zeros_(self.precip_conditional_station_time_bias_head.bias)

    def _encode_airport_profile(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z_id = self.airport_embedding(batch["airport_id"].long())
        z_static = self.airport_static_encoder(batch["airport_static_features"].float())
        return self.airport_profile_fusion(torch.cat([z_id, z_static], dim=-1))

    @staticmethod
    def _select_ids(ids: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        if ids.dim() == 1:
            return ids.index_select(0, indices)
        return ids.index_select(1, indices)

    def _select_station_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        selected = dict(batch)
        if self.use_awos_station:
            selected["awos_values"] = batch["awos_values"].index_select(-1, self.awos_station_indices)
            selected["awos_missing_mask"] = batch["awos_missing_mask"].index_select(-1, self.awos_station_indices)
            selected["awos_type_ids"] = self._select_ids(batch["awos_type_ids"], self.awos_station_indices)
            selected["awos_source_ids"] = self._select_ids(batch["awos_source_ids"], self.awos_station_indices)
        if self.use_metar_station:
            selected["metar_values"] = batch["metar_values"].index_select(-1, self.metar_station_indices)
            selected["metar_missing_mask"] = batch["metar_missing_mask"].index_select(-1, self.metar_station_indices)
            selected["metar_type_ids"] = self._select_ids(batch["metar_type_ids"], self.metar_station_indices)
            selected["metar_source_ids"] = self._select_ids(batch["metar_source_ids"], self.metar_station_indices)
        return selected

    def _select_wx_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        selected = dict(batch)
        if self.use_awos_wx:
            selected["awos_values"] = batch["awos_values"].index_select(-1, self.awos_wx_indices)
            selected["awos_missing_mask"] = batch["awos_missing_mask"].index_select(-1, self.awos_wx_indices)
            selected["awos_type_ids"] = self._select_ids(batch["awos_type_ids"], self.awos_wx_indices)
            selected["awos_source_ids"] = self._select_ids(batch["awos_source_ids"], self.awos_wx_indices)
        if self.use_metar_wx:
            selected["metar_values"] = batch["metar_values"].index_select(-1, self.metar_wx_indices)
            selected["metar_missing_mask"] = batch["metar_missing_mask"].index_select(-1, self.metar_wx_indices)
            selected["metar_type_ids"] = self._select_ids(batch["metar_type_ids"], self.metar_wx_indices)
            selected["metar_source_ids"] = self._select_ids(batch["metar_source_ids"], self.metar_wx_indices)
        return selected

    def forward(self, batch: dict[str, torch.Tensor], return_representations: bool = False):
        z_profile = self._encode_airport_profile(batch)
        station_tokens, _ = self.station_encoder(self._select_station_batch(batch))
        site_tokens = torch.cat([station_tokens, z_profile.unsqueeze(1)], dim=1)
        site_mask = torch.ones(site_tokens.shape[:2], device=site_tokens.device)
        _, z_site = self.site_fusion(site_tokens, site_mask)
        if self.wx_encoder is not None and self.wx_modulation is not None:
            _, z_wx = self.wx_encoder(self._select_wx_batch(batch))
            z_site_wx = self.wx_modulation(z_site, z_wx)
        else:
            z_site_wx = z_site

        bg_tokens, z_bg = self.background_encoder(batch, z_site_wx)
        bg_mask = torch.ones(bg_tokens.shape[:2], device=bg_tokens.device)
        z_site_conditioned = self.cross_fusion(z_site_wx, bg_tokens, bg_mask)

        horizon_hours = batch["horizon_hours"].float()
        if horizon_hours.dim() == 1:
            horizon_hours = horizon_hours.unsqueeze(0).expand(z_site_wx.shape[0], -1)
        horizon_scaled = horizon_hours.unsqueeze(-1) / 24.0
        z_horizon = self.horizon_encoder(horizon_scaled)
        z_site_expanded = z_site_wx.unsqueeze(1).expand(-1, horizon_hours.shape[1], -1)
        z_bg_expanded = z_bg.unsqueeze(1).expand_as(z_site_expanded)
        z_cond_expanded = z_site_conditioned.unsqueeze(1).expand_as(z_site_expanded)
        pred_input = torch.cat([z_cond_expanded, z_site_expanded, z_bg_expanded, z_horizon], dim=-1)
        hidden = self.prediction_trunk(pred_input)
        valid_time_features = batch["valid_time_features"].float()
        if valid_time_features.dim() == 2:
            valid_time_features = valid_time_features.unsqueeze(0).expand(z_profile.shape[0], -1, -1)
        z_profile_expanded = z_profile.unsqueeze(1).expand(-1, horizon_hours.shape[1], -1)
        station_time_hidden = self.station_time_calibration_trunk(
            torch.cat([z_profile_expanded, valid_time_features], dim=-1)
        )

        flight_dynamic_logits = self.flight_head(hidden)
        precip_dynamic_logits = self.precip_head(hidden)
        flight_station_time_bias = self.flight_station_time_bias_head(station_time_hidden)
        precip_station_time_bias = self.precip_station_time_bias_head(station_time_hidden)
        flight_station_time_bias = flight_station_time_bias - flight_station_time_bias.mean(dim=-1, keepdim=True)
        precip_station_time_bias = precip_station_time_bias - precip_station_time_bias.mean(dim=-1, keepdim=True)
        flight_logits = flight_dynamic_logits + flight_station_time_bias
        precip_logits = precip_dynamic_logits + precip_station_time_bias

        flight_conditional_logits = self.flight_conditional_head(hidden)
        precip_conditional_logits = self.precip_conditional_head(hidden)
        flight_conditional_logits = (
            flight_conditional_logits
            + self.flight_conditional_station_time_bias_head(station_time_hidden)
        )
        precip_conditional_logits = (
            precip_conditional_logits
            + self.precip_conditional_station_time_bias_head(station_time_hidden)
        )
        output = {
            "flight_logits": flight_logits,
            "precip_logits": precip_logits,
            "flight_dynamic_logits": flight_dynamic_logits,
            "precip_dynamic_logits": precip_dynamic_logits,
            "flight_station_time_bias": flight_station_time_bias,
            "precip_station_time_bias": precip_station_time_bias,
            "flight_conditional_logits": flight_conditional_logits,
            "precip_conditional_logits": precip_conditional_logits,
            "context_hidden": hidden,
        }
        if not return_representations:
            return output
        return MultiHorizonOutput(
            flight_logits=flight_logits,
            precip_logits=precip_logits,
            z_site=z_site_wx,
            z_bg=z_bg,
            z_site_conditioned=z_site_conditioned,
        )
