# AeroSite Toy Dataset

This package contains a compact executable example of the preprocessed
AeroSite data contract. It is intended for code verification, API inspection,
and short training runs; it is not intended to reproduce the paper's reported
scores.

## Contents

- Airports: ZSHC (Hangzhou), ZSNJ (Nanjing), and ZSOF (Hefei).
- Forecast horizons: 6, 12, and 24 hours.
- Input history: 12 hours.
- Splits: 192 train, 72 validation, and 72 test anchors.
- Modalities: real AWOS sequences, real METAR reports, static airport metadata,
  and real GRIB fields.
- Tasks: Flight condition (VFR/MVFR/IFR/LIFR) and Precip state
  (no precipitation/rain/thunder).

The anchors are stratified using the strongest Flight and Precip state over the
three horizons. This deliberately increases rare-state coverage in the toy
sample. Consequently, the toy class distribution does not estimate the class
prevalence of the complete dataset.

GRIB values are copied from the matched source records, spatially cropped around
the three airports, and assigned new contiguous record IDs. AWOS and METAR files
contain only rows needed by the selected 12-hour histories. No values are
synthetically generated or imputed.

Exact counts, file sizes, and SHA-256 checksums are recorded in
`data/toy/manifest.json`.
