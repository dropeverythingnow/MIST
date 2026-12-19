"""Attention-free local forecast with a gated regional logit correction."""

import torch
from torch import nn
from torch.nn import functional as F


class LocalHistory(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.input = nn.Conv1d(2 * channels + 1, width, 1)
        self.temporal = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in (1, 4))
        self.recent = nn.Linear(2 * channels, width)

    def forward(self, values, missing, observed, age):
        observed = observed.bool().reshape(values.shape[:2])
        mask = observed.unsqueeze(-1) & (missing <= 0) & torch.isfinite(values)
        values = torch.where(mask, values, 0.0)
        age = torch.where(observed & torch.isfinite(age), age, 0.0)
        x = self.input(torch.cat((values, mask.to(values.dtype), age.unsqueeze(-1)), -1).transpose(1, 2))
        for dilation, conv in zip((1, 4), self.temporal):
            x = x + F.gelu(conv(F.pad(x, (2 * dilation, 0))))
        history = (x * observed.unsqueeze(1)).sum(-1) / observed.sum(-1, keepdim=True).clamp_min(1)
        index = torch.arange(mask.size(1), device=mask.device).view(1, -1, 1)
        last = torch.where(mask, index, -1).amax(dim=1, keepdim=True)
        recent = values.gather(1, last.clamp_min(0)).squeeze(1)
        has_recent = last.squeeze(1) >= 0
        recent = torch.where(has_recent, recent, 0.0)
        return history + self.recent(torch.cat((recent, has_recent.to(values.dtype)), -1))


class RegionalTiles(nn.Module):
    def __init__(self, channels, width, size):
        super().__init__()
        if size % 3:
            raise ValueError('RegionalTiles needs a grid divisible into three equal regions per axis')
        self.side = size // 3
        self.tile = nn.Sequential(nn.Linear(4 * channels, width), nn.GELU())
        self.merge = nn.Linear(9 * width, width)

    def forward(self, values, missing, valid):
        b, c, _, _ = values.shape
        tiles = (b, c, 3, self.side, 3, self.side)
        mask = (valid > 0) & (missing <= 0) & torch.isfinite(values)
        ok = mask.reshape(tiles).permute(0, 2, 4, 1, 3, 5).flatten(4)
        v = values.reshape(tiles).permute(0, 2, 4, 1, 3, 5).flatten(4)
        count = ok.sum(-1)
        mean = torch.where(ok, v, 0.0).sum(-1) / count.clamp_min(1)
        lower = torch.where(count > 0, v.masked_fill(~ok, torch.inf).amin(-1), 0.0)
        upper = torch.where(count > 0, v.masked_fill(~ok, -torch.inf).amax(-1), 0.0)
        feature = torch.cat((mean, lower, upper, count / (self.side ** 2)), dim=-1)
        return self.merge(self.tile(feature).flatten(1)), mask.float().mean((1, 2, 3))


class AeroGate(nn.Module):
    def __init__(self, *, awos_feature_dim, metar_feature_dim, grib_feature_dim,
                 grib_patch_size, airport_static_dim, num_airports, hidden_dim, dropout,
                 dynamic_gate, **_):
        super().__init__()
        self.dynamic_gate = dynamic_gate
        self.awos = LocalHistory(awos_feature_dim, hidden_dim)
        self.metar = LocalHistory(metar_feature_dim, hidden_dim)
        self.airport = nn.Embedding(num_airports, hidden_dim)
        self.regional = RegionalTiles(grib_feature_dim, hidden_dim, grib_patch_size)
        self.site = nn.Sequential(nn.Linear(3 * hidden_dim + airport_static_dim, hidden_dim), nn.GELU())
        self.local = nn.Sequential(nn.Linear(hidden_dim + 5, hidden_dim), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(hidden_dim, 11))
        self.correction = nn.Sequential(nn.Linear(hidden_dim + 5, hidden_dim), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, 11))
        self.gate = nn.Linear(hidden_dim + 6, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, batch):
        awos = self.awos(*(batch[f'awos_{name}'] for name in
                           ('values', 'missing_mask', 'observed_mask', 'time_deltas_min')))
        metar = self.metar(*(batch[f'metar_{name}'] for name in
                             ('values', 'missing_mask', 'observed_mask', 'time_deltas_min')))
        site = self.site(torch.cat((awos, metar, self.airport(batch['airport_id'].long()),
                                    batch['airport_static_features']), dim=-1))
        region, coverage = self.regional(*(batch[f'grib_patch_{name}'] for name in
                                           ('values', 'missing_mask', 'valid_mask')))
        time = torch.cat((batch['horizon_hours'].unsqueeze(-1) / 24, batch['valid_time_features']), -1)
        site_time = torch.cat((site.unsqueeze(1).expand(-1, time.shape[1], -1), time), -1)
        region_time = torch.cat((region.unsqueeze(1).expand(-1, time.shape[1], -1), time), -1)
        coverage = coverage.reshape(-1, 1, 1).expand(-1, time.shape[1], -1)
        gate_input = torch.cat((site_time, coverage), -1)
        if not self.dynamic_gate:
            gate_input = torch.full_like(gate_input, gate_input.shape[-1] ** -0.5)
        gate = self.gate(gate_input).sigmoid() * (coverage > 0)
        predictions = self.local(site_time) + gate * self.correction(region_time)
        return dict(zip(('flight_logits', 'precip_logits', 'flight_conditional_logits',
                         'precip_conditional_logits'), predictions.split((4, 3, 2, 2), -1)))


class MaskedAeroGate(AeroGate):
    def __init__(self, *, modalities, **kwargs):
        super().__init__(**kwargs)
        if modalities not in ('local', 'regional'):
            raise ValueError(f'Unsupported modality ablation: {modalities}')
        self.modalities = modalities

    def forward(self, batch):
        # Preserve the Full graph, parameter initialization, anchors and labels.
        # Disabled sources have no observed entries, including missingness or age.
        inputs = dict(batch)
        if self.modalities == 'local':
            inputs['grib_patch_valid_mask'] = torch.zeros_like(batch['grib_patch_valid_mask'])
        else:
            for source in ('awos', 'metar'):
                key = f'{source}_observed_mask'
                inputs[key] = torch.zeros_like(batch[key])
        return super().forward(inputs)
