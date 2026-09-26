# MIST Minimal Submission Package

## Layout

```text
MIST_submission/
  configs/
    flight.json
    precip.json
  data/toy/
    metadata/
    samples/
    Airportmist/awos/
    Airportmist/metar/
    Airportmist/grib/
    manifest.json
  scripts/
    data/torch_dataset.py
    features/
    models/
    training/train.py
    metrics.py
  tools/
    build_toy_dataset.py
    validate_release.py
  run_toy.sh
  requirements.txt
```

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Validate the package

```bash
python tools/validate_release.py
```

The validator loads all three splits and executes one complete MIST
forward pass. Expected logit shapes are `[2, 3, 4]` for Flight and `[2, 3, 3]`
for Precip.

## Toy training

From this directory:

```bash
bash run_toy.sh precip
bash run_toy.sh flight
```

The default toy run uses three epochs. Override runtime settings with environment
variables:

```bash
EPOCHS=1 BATCH_SIZE=8 NUM_WORKERS=0 bash run_toy.sh precip
```

Outputs are written to `outputs/`. Toy results are functional checks and should
not be compared with the paper tables.

## Full-data training

Point `--root` to a complete preprocessed MIST dataset with the same storage
contract:

```bash
python scripts/training/train.py \
  --root /path/to/MIST \
  --task precip \
  --epochs 50 \
  --batch-size 32 \
  --num-workers 8 \
  --prefetch-factor 2 \
  --normalization-output outputs/precip_normalization.json \
  --checkpoint-output outputs/precip.pt \
  --output outputs/precip.json
```

Use `--task flight` for the Flight configuration. Task-specific frozen
hyperparameters are encoded in `scripts/training/train.py` and documented in
`configs/flight.json` and `configs/precip.json`.

## Rebuilding the toy data

When the full MIST dataset is available in the parent research repository:

```bash
python tools/build_toy_dataset.py \
  --source-root /path/to/full/MIST \
  --output-root data/toy
```

The builder reads but never modifies the full dataset.

## Create the submission archive

```bash
python tools/package_release.py
```

This creates `../MIST_submission.zip` together with
`release_manifest.json`. Runtime outputs, Python caches, and compiled bytecode
are excluded automatically.
