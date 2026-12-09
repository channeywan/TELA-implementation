# ODA / SCDA / TELA / TIDAL

The canonical TIDAL architecture, decisions, invariants, and current benchmark
status are documented in [`../../docs/TIDAL_DESIGN.md`](../../docs/TIDAL_DESIGN.md).

ODA, SCDA, and TELA retain the placement flow and core configuration from
`../tidal/src/algorithms`.  TIDAL implements the new trace-cluster design used
by tidal2.  All four algorithms share the same runnable entry point.

## Commands

```bash
# ODA has no training phase.
python main.py placement --algorithm oda

# Train reusable SCDA artifacts or TELA classification/clustering artifacts.
python main.py train --algorithm scda
python main.py train --algorithm tela
python main.py train --algorithm tidal

# Dataset 1: 9,923 random training disks and 23,156 placement disks.
python main.py placement --algorithm scda --dataset-mode random_30_70
python main.py placement --algorithm tela --dataset-mode random_30_70

# Dataset 2: the flat 22,023-disk placement set and 9,923 randomly selected
# training disks from its complement.
python main.py placement --algorithm scda --dataset-mode flat_22023
python main.py placement --algorithm tela --dataset-mode flat_22023

# Run both TIDAL scheduling objectives from independent empty states.
python main.py placement --algorithm tidal

# Or run one objective only.
python main.py placement --algorithm tidal \
  --scheduling-method min_peak_utilization
python main.py placement --algorithm tidal \
  --scheduling-method min_delta_utilization_variance

# Retrain reusable artifacts before placement.
python main.py placement --algorithm tela --retrain
python main.py placement --algorithm tidal --retrain

# Small end-to-end smoke run; model training still uses the full training set.
python main.py placement --algorithm tela --disk-limit 20
```

Outputs are written below
`output/placement/<algorithm>/<experiment-id>/`; TIDAL places its two policy
outputs in separate subdirectories. Trained artifacts are written below
`models/<algorithm>/<experiment-id>/`, so models from different data
partitions or estimator seeds cannot be mixed accidentally. Reproducible split
manifests are written below `output/datasets/<dataset-id>/`.

Reusable pickle files are loaded when present and retrained when missing,
explicitly requested with `--retrain`, or unreadable. Individual pickle files
are replaced atomically. TIDAL additionally validates that its saved labeled
entity identities and embedding model match the current run.

TELA uses `/data/tidal_info/py-earth` and keeps the original
`Earth(max_degree=1)` model.  That repository currently contains Python 3.10
native extensions, while the tidal2 environment uses Python 3.11.  On first
use the compatible native extensions are therefore built into
`cluster_info/.pyearth_build/`, which is ignored by this repository.  Later
runs reuse that cache.

Earth estimators are intentionally not persisted. Every TELA placement run
uses the current training items and traces to repeat the ODA burst-disk
simulation, regenerate warehouse load snapshots, and fit both Earth models.

The placement metrics also report constraint-fallback counts.  This makes the
original policy of force-placing a disk when no warehouse satisfies all masks
visible without changing that policy.  TELA reports how many negative Earth
peak predictions were clipped to zero.

## Algorithm flow

- **ODA** places each disk on the eligible warehouse with the lowest allocated
  capacity utilization.
- **SCDA** clusters `(average bandwidth, peak bandwidth)`, learns the cluster
  from disk configuration, uses the predicted average-bandwidth center, and
  minimizes the capacity/bandwidth Manhattan imbalance after placement.
- **TELA** first predicts stable versus burst, separately clusters stable disks
  by average bandwidth and burst disks by peak bandwidth, and learns both
  cluster assignments from disk configuration. Stable disks use the SCDA
  rule. Burst disks update per-warehouse category counts and use the degree-one
  Earth model to choose the warehouse with the smallest protected predicted
  peak utilization. Earth outputs are checked for shape and finite values;
  physically impossible negative peak predictions are clipped to zero before
  applying the protection mask and ranking warehouses.
- **TIDAL** folds each labeled disk's aligned week into an average day,
  resamples it to eight three-hour means, and clusters z-scored shapes into
  eight spherical-K-Means prototypes.  Out-of-fold semantic neighbors and disk
  configuration train a hard prototype classifier; two regressors predict the
  disk's mean and coefficient of variation.  The reconstructed non-negative
  trace is mean-corrected before placement.  Both online policies enforce
  provisioned-capacity feasibility and maintain the sum of predicted traces in
  every warehouse.  `min_peak_utilization` minimizes the post-placement peak;
  `min_delta_utilization_variance` minimizes the increase in temporal
  utilization variance.  If no warehouse has enough capacity, the disk is
  rejected rather than force-placed.
