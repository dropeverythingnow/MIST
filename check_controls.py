"""Verify that predictions are invariant to the deliberately removed sources."""

import torch

from scripts.models import AeroGate, MaskedAeroGate


def main():
    torch.manual_seed(43)
    config = dict(awos_feature_dim=35, metar_feature_dim=19, grib_feature_dim=12,
                  grib_patch_size=15, airport_static_dim=4, num_airports=37,
                  hidden_dim=48, dropout=.1, dynamic_gate=True)
    base = AeroGate(**config).eval()
    assert sum(p.numel() for p in base.parameters()) == 76877
    batch = {
        'airport_id': torch.tensor([0, 1]),
        'airport_static_features': torch.randn(2, 4),
        'horizon_hours': torch.tensor([[6, 12, 24], [6, 12, 24]]),
        'valid_time_features': torch.randn(2, 3, 4),
        'grib_patch_values': torch.randn(2, 12, 15, 15),
        'grib_patch_missing_mask': torch.zeros(2, 12, 15, 15),
        'grib_patch_valid_mask': torch.ones(2, 12, 15, 15),
    }
    for source, length, channels in (('awos', 24, 35), ('metar', 9, 19)):
        batch[f'{source}_values'] = torch.randn(2, length, channels)
        batch[f'{source}_missing_mask'] = torch.zeros(2, length, channels)
        batch[f'{source}_observed_mask'] = torch.ones(2, length)
        batch[f'{source}_time_deltas_min'] = torch.randn(2, length)

    with torch.inference_mode():
        for modality, disabled, enabled in (
            ('local', ('grib_patch_',), 'awos_'),
            ('regional', ('awos_', 'metar_'), 'grib_patch_'),
        ):
            model = MaskedAeroGate(modalities=modality, **config).eval()
            model.load_state_dict(base.state_dict(), strict=True)
            original = model(batch)
            perturbed = dict(batch)
            for key, value in batch.items():
                if key.startswith(disabled):
                    perturbed[key] = torch.randn_like(value) * 100
            changed = model(perturbed)
            for name in original:
                torch.testing.assert_close(original[name], changed[name], atol=0, rtol=0)
            retained = dict(batch)
            field = enabled + 'values'
            retained[field] = batch[field] * 10
            retained_changed = model(retained)
            if all(torch.equal(original[name], retained_changed[name]) for name in original):
                raise AssertionError(f'{modality} ignores retained source too')
            print(f'PASS {modality}: removed inputs have zero influence; retained inputs influence forecasts')


if __name__ == '__main__':
    main()
