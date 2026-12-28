# VascuImmune-BioNet

A Python implementation of the territory-resolved visual-omics readout described in *Retinal Post-Capillary Venules as a Non-Invasive Living Optical Biosensor of Systemic Monocyte Aging*. The code pairs a vascular-graph encoder and a fundus texture encoder through a morphology gate, aligns the combined embedding to a five-module monocyte aging program, and reports territory-resolved attribution, ablation and calibration analyses across four leave-one-centre-out evaluation settings.

## Overview

The package turns a colour fundus photograph into four disjoint territories - venular segments, the fixed-width perivenular annulus, arteriolar segments and the remaining non-vascular retina - and pools a segment-typed vascular graph with deep texture tokens over those territories. Training proceeds in two main stages: continued fundus-domain self-supervision and reliability-weighted contrastive alignment to a residualized program vector with an age-orthogonality penalty. Evaluation code covers participant bootstrap intervals, paired DeLong comparisons, permutation inference, Holm adjustment, threshold sensitivity, per-centre tables and integrated-gradients and occlusion attribution.

## Layout

- `code/src/vascuimmune_bionet/` - model, data, loss, evaluation and command-line modules.
- `code/configs/` - model, data, training and experiment configurations.
- `code/scripts/` - training, evaluation and data-preparation helpers.
- `code/tests/` - unit and numerical verification tests.

## Installation

```bash
cd code
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

A container definition is provided in `code/Dockerfile`, and conda and pip dependency manifests are included under `code/`.

## Data setup

Place the resource manifests under a directory named by `VIB_DATA_ROOT`, then create the inventory:

```bash
cd code
VIB_DATA_ROOT=/path/to/data bash scripts/prepare_data.sh
```

The manifests follow the access procedures of the originating repositories and use the filenames listed by `scripts/prepare_data.sh`. Each prepared sample can be loaded from a `.pt` file together with its program vector and reliability weight as described in `data/cohort.py`.

## Training and evaluation

```bash
cd code
python -m vascuimmune_bionet.cli.stage1_self_supervision --experiment main --seed 7 --fold 0
python -m vascuimmune_bionet.cli.stage2_alignment --experiment main --seed 7 --fold 0
python -m vascuimmune_bionet.cli.evaluate --experiment main --seed 7 --fold 0
python -m vascuimmune_bionet.cli.ablate --experiment ablation_component_necessity --fold 0
```

Run directories are selected with `VIB_OUTPUT_ROOT` or `--output-root`. Stage 1 writes a backbone checkpoint, Stage 2 writes a fold checkpoint and manifest, and evaluation writes a manifest with the held-out metric and claim checks. Available experiment configurations include `main`, `ablation_component_necessity`, `ablation_capacity_and_architecture`, `supplementary_cross_platform`, `supplementary_threshold_sensitivity`, `supplementary_attribution` and `supplementary_compute_light`.

To run the arithmetic verification of the printed tables:

```bash
python -m vascuimmune_bionet.cli.verify --experiment main
```

## Tests and quality checks

```bash
cd code
python -m pytest -q
ruff check .
mypy --strict src/vascuimmune_bionet
```

## License

Attribution and license notices for third-party components and resources are collected in `LICENSE`.
