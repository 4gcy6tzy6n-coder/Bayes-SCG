# SCG: Sample Conflict Governance for Robust Low-Data Deep Learning

SCG is a minimal experimental framework for low-data image classification under clean and noisy supervision. The current main method is Bayes-SCG: Bayesian Sample Conflict Governance for Robust Low-Data Deep Learning. The framework supports CIFAR-10/CIFAR-100 few-shot splits, ResNet18 training, symmetric label noise, kNN conflict scoring, SCG soft weighting, and Bayes-SCG posterior-weighted governance.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## MVP Experiments

Run a CIFAR-10 10-shot CE baseline:

```bash
bash scripts/run_baseline.sh
```

Run CIFAR-10 10-shot with 20% symmetric label noise and SCG weighting:

```bash
bash scripts/run_scg.sh
```

Run the frozen Bayes-SCG main version:

```bash
bash scripts/run_bayes_scg_main.sh
```

Bayes-SCG main is fixed as:

```text
method = bayes
bayes_version = main
bayes_mode = posterior_weight
conflict_prior_alpha = 1.0
rare_boost_beta = 1.0
quarantine_threshold = 0.85
bayes_boundary_weight = 0.6
```

Run the minimal 5/10/20-shot, clean/20%-noise, 3-seed matrix:

```bash
bash scripts/run_ablation.sh
```

Run the main CE / SCG / Bayes-SCG matrix:

```bash
bash scripts/run_main_matrix.sh
```

By default this runs CIFAR-10 over 5/10/20-shot, clean/20% noise, seeds 42/43/44. CIFAR-100 can be enabled with:

```bash
DATASETS="cifar10 cifar100" bash scripts/run_main_matrix.sh
```

## Outputs

Summary metrics are appended to:

```text
results/tables/metrics.csv
```

Per-sample governance records are saved as:

```text
results/tables/samples_<dataset>_<shot>shot_noise<ratio>_seed<seed>_<method>.csv
```

Each row contains:

```text
sample_id,true_label,noisy_label,conflict_score,weight,is_noisy
```

## Core Flow

1. Build and save a fixed few-shot split under `data/splits/`.
2. Optionally inject symmetric label noise into the few-shot training labels.
3. Extract ImageNet-pretrained ResNet18 embeddings for the training samples.
4. Compute cosine kNN conflict scores.
5. Convert conflict scores to sample weights.
6. Train a classifier with CE or weighted CE.
7. Save accuracy, macro-F1, noise detection metrics, runtime, and per-sample scores.

## Conflict Score

For sample `i`, SCG computes:

```text
C_i = sum_j 1[y_i != y_j] * sim(i,j) / (sum_j sim(i,j) + eps)
```

where `j` ranges over the k nearest neighbors in embedding space.

## Governance Modes

`soft`:

```text
w_i = max(w_min, 1 - lambda * C_i)
```

`three_zone`:

```text
C < 0.3        -> 1.0
0.3 <= C < 0.7 -> 0.5
C >= 0.7       -> w_min
```

`hard_filter` is included for ablation, but it is not recommended as the main method.

## Bayes-SCG Main Version

Bayes-SCG separates training optimization from governance interpretation. Posterior probabilities over `clean / boundary / noisy / rare` states are used to construct continuous training weights:

```text
w_i = sum_z P(z | E_i) * w_base(z)
```

Discrete actions are used for human-readable governance analysis:

```text
clean -> normal
boundary -> downweight
noisy -> quarantine
rare -> protect
```

The main version uses a conservative quarantine threshold of `P(noisy | E) >= 0.85`. Changing this threshold affects action distribution and governance interpretation, but in `posterior_weight` mode it does not change the training objective.
