# TIDAL verification experiments

These scripts implement `verification_experiments.md` against the existing
TIDAL models, data splits, trace cache and frozen multilingual-e5-small
embeddings. Existing algorithms, model artifacts and placement outputs are
read-only. Only dataset manifests may be refreshed by the inherited constructor.
No encoder is trained or downloaded; no Git commit or push is performed.

Run from the project root using the `tidal2` environment:

```bash
conda run --no-capture-output -n tidal2 python src/experiments/run_verification.py
```

Individual stages:

```bash
conda run --no-capture-output -n tidal2 python src/experiments/common.py
conda run --no-capture-output -n tidal2 python src/experiments/exp2_text_ceiling.py --dataset-mode all
conda run --no-capture-output -n tidal2 python src/experiments/exp3_tenant.py --dataset-mode all
conda run --no-capture-output -n tidal2 python src/experiments/exp1_oracle_ladder.py --dataset-mode all
conda run --no-capture-output -n tidal2 python src/experiments/test_verification.py
# Rebuild the report/summary figure from completed outputs, without rerunning models.
conda run --no-capture-output -n tidal2 python src/experiments/report.py
```

`--dataset-mode` accepts `random_30_70`, `flat_22023`, or `all`. Tenant part 2
uses the full deduplicated dataset and is run once, independent of that choice.
Use `--part 1` / `--part 2` on the tenant script to select just one part.
Use `--baseline-only` on the ladder to validate historical V2 reproduction.
The full ladder schedules 88 runs, including placement-order controls.

Results, logs and resumable intermediate arrays are confined to
`output/experiments/`. The main deliverables are `RESULTS.md`, `audit.json`,
`exp1_summary.csv`, `exp2_<mode>.csv`, `exp3_part1_<mode>.csv`, and
`exp3_part2.csv`. Metrics CSVs use method/scope/metric/value long format.
Missing metrics are represented as NaN/null, never fabricated as zeros.

Existing TIDAL prediction snapshots and filtered ANN neighbors are shared
between experiments. This controls ANN nondeterminism and ensures P3 and R4
use exactly the same neighbors. The restricted same/different-tenant searches
use blocked exact cosine products for efficiency. Character Ridge probes use
the sparse `lsqr` solver. Prediction and fold checkpoints validate their input
identities before reuse.

Embedding metadata mismatch stops before any cache rebuilding. Invalid/missing
bundles never trigger automatic retraining. V2 must match all specified
historical placement metrics exactly; a failed check is written to
`baseline_validation.json` and stops the remaining oracle ladder. The report
then identifies the incomplete matrix and the actual reason.
