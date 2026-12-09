# Pitfalls of Uncertainty Quantification and Disentanglement under Realistic Medical Imaging Shifts

This repository contains the code for the uncertainty quantification benchmark experiments presented in the paper _A Realistic Medical Imaging Benchmark for Uncertainty Quantification_ ***INSERT LINK*** by ***INSERT AUTHORS***

## Repository Structure

```
uncertainty-benchmark/
├── config/                   # Hydra configuration (structured with config groups)
│   ├── config.yaml           # Root config — composes dataset, experiment, model, method
│   ├── dataset/             # One yaml per dataset (chexpert, isic, mnist, nih, vin)
│   ├── experiment/          # One yaml per experiment (e.g. isic_drop, chexpert_gender)
│   ├── method/              # One yaml per UQ method (e.g. entropy, mc_dropout)
│   ├── model/               # One yaml per model backbone (e.g. DenseNet, mlp)
│   └── optimizer/           # Optimizer configs
├── src/
│   ├── datasets/            # Dataset loaders and torch Dataset classes
│   ├── experiments/
│   │   ├── run_experiment.py # Main Hydra entry point
│   │   ├── tasks.py          # OOD subgroup evaluation task
│   │   └── datasets/        # Per-dataset adapters (isic_adapter, chest_adapter, …)
│   ├── methods/             # UQ method implementations + MethodFactory
│   ├── models/              # Model definitions
│   ├── metrics/             # Evaluation metrics (AUROC, F1, …)
│   ├── utils/visuals.py     # Loading saved results and plotting them
│   └── notebook_results.ipynb # Walkthrough of the result plots
├── generate_plots.py         # Generates all result figures
├── generate_correlation_table.py # Correlation table between uncertainty types, performance and representation
├── count_train_per_level.py  # Train/val/test images per OOD level (input for the correlation table)
├── data/                    # Raw and processed datasets
├── Makefile                  # Convenience targets for running experiments and plots
└── requirements.txt
```

Models, results, plots and Hydra logs are written under `output.root`, set in `config/config.yaml`.
Change it to a directory of your own before running.

Configuration is managed with [Hydra](https://hydra.cc). The root `config/config.yaml` composes
one config group entry from each of `dataset/`, `experiment/`, `method/`, `model/`, and `optimizer/`.

## Experiment Types

Each experiment config sets `distortion_pattern`, which controls what evaluation is run:

| Pattern type | Example values | What runs |
|---|---|---|
| **Severity distortion** | `blur`, `fracture`, `thinning` | Uncertainty measured per severity level → mean per level in `uncertainties_summary.json` (raw scores in `ood_uncertainty_<level>.pkl`) |
| **Subgroup shift** | `by_age`, `by_gender`, `by_disease_count`, `age`, `drop`, `hair`, `ink`, `skin_tone`, `resolution` | OOD detection between demographic/attribute subgroups → OOD-detection AUROC, mean ± sd uncertainty per subgroup and misclassification AUROC, saved to `ood_subgroup_performance.json` |
| **Ambiguity** | `amb` | Uncertainty compared between clearly-labelled and ambiguously-labelled samples |

## Environment Setup

Python 3.10 or newer is required. The environment can be set up using pip or conda.

### Option A — pip + venv

```bash
python -m venv uq
source uq/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B — conda

```bash
conda create -n uq python=3.10 -y
conda activate uq

# Install PyTorch first (adjust cuda version as needed, e.g. cu118, cu121, or cpu)
conda install pytorch==2.10.0 torchvision==0.25.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y

# Install remaining dependencies
pip install -r requirements.txt
```

> **Note:** `laplace-torch` is a pip-only package and will always be installed via pip regardless of which option you choose.

After installing the main dependencies, install the two bundled local packages in editable mode:

```bash
pip install -e Morpho-MNIST/
pip install -e swa_gaussian/
```

## How to run benchmark

### Check out available methods

List all registered UQ methods:

```bash
make list-methods
```


The available methods are:

| Method | Config key |
|---|---|
| Baseline entropy | `entropy` |
| MC Dropout | `mc_dropout` |
| Test-Time Augmentation | `tta` |
| Deep Deterministic Uncertainty | `ddu` |
| Deep Ensemble | `ensemble` |
| Heteroscedastic XL | `het_xl` |
| Laplace Approximation | `laplace_approximation` |
| SWAG | `swag` |

Pass `method=all_methods` to run all of the above sequentially in a single invocation.

### Check out available dataset-specific experiments

List all available experiments:

```bash
make list-experiments
```

Experiments are organised by dataset:

| Dataset | Experiment key | Description |
|---|---|---|
| ISIC | `isic_hair` | Hair artefact |
| ISIC | `isic_age` | Patient age shift |
| ISIC | `isic_skin_tone` | Skin tone shift |
| ISIC | `isic_resolution` | Lower effective resolution (downsample ×2–×16, upsample back to 224px); trains its own models on mixed-resolution images, saved under `models/isic/resolution/` |
| MNIST | `mnist_blur` | Gaussian blur |
| MNIST | `mnist_fracture` | Morphological fracture |
| CheXpert | `chexpert_age` | Age subgroup shift |
| CheXpert | `chexpert_disease` | Disease label count shift |
| CheXpert | `chexpert_amb` | Ambiguous label detection |
| CheXpert | `chexpert_plain` | No distortion (baseline) |
| NIH | `nih_age` | Age subgroup shift |
| NIH | `nih_disease` | Disease label count shift |
| VinDr | `vin_amb` | Ambiguous label detection |
| VinDr | `vin_disease` | Disease label count shift |

### Running experiments

**Generic entry point** — works for any dataset/experiment combination:

```bash
make run-experiment DATASET=isic EXPERIMENT=isic_drop METHOD=mc_dropout 
make run-experiment DATASET=isic EXPERIMENT=isic_drop METHOD=all_methods  # run all methods
```

**Dataset shortcuts** — use pre-set defaults for each dataset family:

```bash
# ISIC examples (full dataset)     
make run-isic  EXPERIMENT=isic_ink             MODEL=EfficientNet       METHOD=all_methods
make run-isic  EXPERIMENT=isic_hair            MODEL=EfficientNet       METHOD=all_methods
make run-isic  EXPERIMENT=isic_age             MODEL=EfficientNet       METHOD=all_methods  TRAIN_SUBSET=50 TEST_SUBSET=10
make run-isic  EXPERIMENT=isic_skin_tone       MODEL=EfficientNet       METHOD=all_methods
make run-isic  EXPERIMENT=isic_resolution      MODEL=EfficientNet       METHOD=all_methods

# MNIST examples (full dataset)
make run-mnist EXPERIMENT=mnist_blur     MODEL=mlp METHOD='laplace_approximation'       OPTIMIZER=sgd TRAIN_SUBSET=50 TEST_SUBSET=10
make run-mnist EXPERIMENT=mnist_fracture MODEL=mlp METHOD='swag'       OPTIMIZER=sgd 
make run-mnist EXPERIMENT=mnist_thinning MODEL=mlp METHOD=all_methods       OPTIMIZER=sgd 

# CheXpert / NIH / VinDr examples (full dataset)
make run-chexpert   EXPERIMENT=chexpert_age       MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-chexpert   EXPERIMENT=chexpert_disease   MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam
make run-chexpert   EXPERIMENT=chexpert_amb       MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-chexpert   EXPERIMENT=chexpert_plain     MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam

make run-nih      EXPERIMENT=nih_age              MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-nih      EXPERIMENT=nih_disease          MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-nih      EXPERIMENT=nih_plain            MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 

make run-vin      EXPERIMENT=vin_amb              MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-vin      EXPERIMENT=vin_disease          MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 
make run-vin      EXPERIMENT=vin_plain            MODEL=DenseNet      METHOD=all_methods   OPTIMIZER=adam 


# Run on a subset for quick iteration
make run-chexpert EXPERIMENT=chexpert_gender MODEL=DenseNet METHOD=ddu  OPTIMIZER=adam TRAIN_SUBSET=50 TEST_SUBSET=10
```

**Key overridable parameters:**

| Parameter | Makefile variable | Typical value for chest |
|---|---|---|
| Number of training samples | `TRAIN_SUBSET` | `null` (all data) |
| Number of test samples | `TEST_SUBSET` | `null` (all data) |
| Model backbone | `MODEL` | `DenseNet` |
| UQ method | `METHOD` | `all_methods` |

Any Hydra config key can also be overridden directly via `ARGS`:

```bash
make run-chexpert EXPERIMENT=chexpert_gender ARGS="experiment.lr=1e-4"
```

## Visualise results

All figures are made from saved results, without rerunning any experiment. First set the results date
folder of each experiment in `EXPERIMENTS` at the top of `generate_plots.py`, then run:

```bash
make plots               # all figures → plots_updated/{1_window,2_window,performance,dominant_rank}/
make correlation-table   # correlation table → plots_updated/tables/
```

The correlation table uses `level_counts.json` in each results directory for the number of training images
per level. Create it on the machine that holds the data with `count_train_per_level.py`. Without it, the
test-set size is used instead.

The notebook `src/notebook_results.ipynb` walks through the same plots one at a time, using the functions in
`src/utils/visuals.py`.


## Citation 

## Licence

## Contact
