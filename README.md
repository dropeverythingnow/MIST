# AeroGate for AirportMIST

Code for *AirportMIST: Benchmarking Rare Airport Weather from Local Observations and Regional Forecasts*.

AeroGate forecasts flight conditions and precipitation at 6, 12 and 24 hours. Separate causal encoders combine station history with the latest valid measurement of each variable. The regional encoder pools nine ordered tiles of the WAFS field. A scalar gate scales the regional logit correction at each lead. Flight and precipitation models are trained separately.

## Quick check on CPU

Use Python 3.10 or later. From a terminal with Git, clone the **aerogate** branch explicitly.

```bash
git clone --depth 1 --branch aerogate https://github.com/dropeverythingnow/MIST.git AeroGate
cd AeroGate
python -m pip install -r requirements.txt
python tools/validate_release.py
python check_controls.py
```

The first check verifies 18 existing toy files, loads the three splits and tests both tasks and their scoring code. Expected shapes are [2, 3, 4] for Flight and [2, 3, 3] for precipitation. The second check verifies 76,877 parameters for 37 airports and checks that masked sources cannot affect outputs. Neither check fits a model.

## Code map

- [AeroGate and input masks](scripts/models/aerogate.py)
- [Training, checkpoint selection and evaluation](scripts/training/train.py)
- [Dataset](scripts/data/torch_dataset.py) and [toy data description](DATA_CARD.md)
- Frozen settings for [Flight](configs/flight.json) and [precipitation](configs/precip.json)

## Example training

```bash
python scripts/training/train.py --root data/toy --task flight --variant full --epochs 1 --batch-size 8 --device cpu --output outputs/flight_demo.json
```

The included three-airport example has 192 training, 72 validation and 72 test anchors. It is only for checking the data interface and execution. Its scores do not reproduce the paper.

## Full experiment protocol

Use a licensed, aligned 37-airport AirportMIST root with the same layout and training-only normalization statistics. Set DATA to this directory. The full input data and trained weights are not bundled. The public trainer adapts the existing benchmark release to AeroGate. The original research runs used the project training environment.

```bash
mkdir -p outputs
for task in flight precip; do
  for variant in full local regional constant; do
    for seed in 42 43 44; do
      name="${task}_${variant}_${seed}"
      python scripts/training/train.py --root "$DATA" --task "$task" \
        --normalization "$DATA/normalization_tokenfusion.json" \
        --variant "$variant" --seed "$seed" --epochs 50 --batch-size 32 \
        --num-workers 8 --device cuda --early-stopping-patience 10 \
        --checkpoint-output "outputs/$name.pt" --output "outputs/$name.json"
    done
  done
done
```

Full uses both weather sources. Local masks WAFS. Regional masks both AWOS and METAR. Constant keeps all inputs but supplies a fixed vector to the learned gate. All retain time and airport metadata. The full chronological split contains 135,776 training, 35,059 validation and 34,661 test anchors before lead-specific masking.

Select by validation mean Macro-F1. The test metrics use zero-based lead indices h0, h1 and h2 for 6, 12 and 24 hours. Event AP uses the summed IFR and LIFR probabilities or the Thunder probability. CSI uses the multiclass argmax. Average over leads within each seed, then report the mean and sample standard deviation over seeds.

## Research scope

The existing AirportMIST project supplied the benchmark, baseline results, data interface and training recipe. The ARIS-assisted study developed AeroGate and evaluated 24 task, variant and seed combinations. The manuscript reports the formal test scores and inference profile. This branch contains the model and a runnable adaptation of the benchmark code for review.
