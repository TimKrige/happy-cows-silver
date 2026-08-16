# Happy Cows: silver-medal pasture biomass prediction

Code-only release of a silver-medal solution to the CSIRO pasture-biomass
prediction competition. The system combines a pretrained visual transformer,
auxiliary agronomic targets, bottom-up tile aggregation, and losses aligned to
the physical structure of the prediction problem.

No competition images, labels, model weights, credentials, or generated
submissions are included. Obtain the data through the competition host and
accept its rules before running the pipeline.

## Approach

The solution is trained in three stages:

1. **Auxiliary representation learning.** A DINOv2 backbone predicts canopy
   height and NDVI. The backbone is mostly frozen while its final encoder
   layers and task head adapt to pasture imagery.
2. **Out-of-fold feature generation.** Fold-specific auxiliary models generate
   leakage-controlled height and NDVI estimates for each training image.
3. **Bottom-up biomass modelling.** Each image is divided into tiles. A shared
   DINOv2 encoder predicts green, dead, and clover biomass per tile; image-level
   predictions are the sum of the tiles.

An optional crop-aware entry point adds crop type to the auxiliary feature
vector. ConvNeXt V2 can be selected as an ablation, but DINOv2 is the primary
backbone represented by this release.

## Loss design

The central `IntegralLoss` encodes two useful constraints:

- **Image-total supervision:** tile predictions are grouped by image and summed
  before comparison with the measured biomass totals. This leaves the model
  free to distribute biomass spatially while conserving the observed total.
- **Log-space regression:** `log1p` MSE reduces the leverage of heavy-tailed
  biomass measurements and better reflects proportional error.

An auxiliary binary-cross-entropy term predicts whether dead biomass is
present. Stage-one continuous targets use Smooth L1 (Huber) loss for robustness
to outliers. Predictions pass through ReLU so emitted biomass cannot be
negative.

## What this release does not claim

This code implements auxiliary-task transfer and fold-wise adaptation. It is
not a Model-Agnostic Meta-Learning (MAML) implementation: there is no
support/query inner loop or meta-gradient update in the recovered silver
solution. That distinction is explicit to keep the public technical record
accurate.

## Layout

```text
happy_cows/
  config.py       Model, data, and training configuration
  datasets.py     Full-image and tile datasets
  losses.py       Integral/log-space and auxiliary loss
  models.py       DINOv2/ConvNeXt auxiliary and tile models
  training.py     Fold construction, staged training, and inference
  utils.py        Reproducibility helpers
train.py          Height/NDVI pipeline
train_crop.py     Crop-aware variant
tests/            Data-free loss tests
```

## Installation

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# .venv\Scripts\Activate.ps1   # Windows PowerShell
python -m pip install -r requirements.txt
```

## Data

Place the competition files outside the repository and update
`CFG.BASE_PATH` in `happy_cows/config.py`. The pipeline expects the competition
training CSV, test CSV, and corresponding image directories. Generated folds,
features, weights, and submissions are intentionally ignored by Git.

## Training

```bash
python train.py --model-family dino --model-size small
```

Crop-aware variant:

```bash
python train_crop.py --model-family dino --model-size small
```

Use `--help` on either entry point for the available controls. Training requires
the competition data and downloads the selected pretrained backbone unless it
is already cached.

## Tests

The data-free tests validate the load-bearing aggregation behavior, zero-target
stability, and gradient flow:

```bash
python -m pytest -q
```

## Provenance

This is a curated release of the canonical competition working repository. Its
history intentionally starts fresh because the original archive contained
redistributed competition images, checkpoints, scratch notebooks, and generated
artefacts that do not belong in a public source repository.

Original code is MIT licensed. DINOv2, pretrained weights, competition data,
and other third-party materials retain their respective upstream licenses and
terms.
