from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import (
    SCHEDULING_METHODS, TRACE_SLOTS_PER_DAY, fold_and_resample_traces,
    reconstruct_trace_vectors, trace_statistics,
)
from config.settings import DataConfig, DirConfig
from data.dataset_split import DEFAULT_FLAT_SELECTION_PATH
from experiments.common import (
    OUTPUT_ROOT, SEED, Context, ReadOnlyTIDAL, add_deviation, audit_context,
    configure_logging, load_context, parser_for, selected_modes, write_json,
)

LOGGER = logging.getLogger(__name__)
VARIANTS = (
    "V0_flat_predmean", "V1_flat_truemean", "V2_predcluster_predamp",
    "V3_truecluster_predamp", "V4_trueshape_predamp", "V5_predcluster_trueamp",
    "V6_truecluster_trueamp", "V7_trueshape_trueamp", "V8_full_trace", "V9_whale_oracle",
)
ORDER_VARIANTS = (VARIANTS[2], VARIANTS[4], VARIANTS[7], VARIANTS[8])


class OracleLadderTIDAL(ReadOnlyTIDAL):
    def __init__(self, *, variant: str, output_root: Path, context: Context,
                 resource_cache: dict, order_seed: int | None = None, **kwargs):
        self.variant = variant
        self.order_seed = order_seed
        self._resource_cache = resource_cache
        super().__init__(**kwargs)
        tag = variant if order_seed is None else f"{variant}__order{order_seed}"
        self.output_dir = output_root / self.experiment_id / tag / self.scheduling_method
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._runtime_bundle = context.bundle
        self._prepared_items = context.tidal_pred
        self._prediction_diagnostic = context.prediction_diagnostic

    def _sample_items(self, items):
        if self.order_seed is None:
            return super()._sample_items(items)
        count = min(self.placement_item_count, len(items))
        return items.sample(n=count, replace=False, random_state=self.order_seed).reset_index(drop=True)

    def reset_state(self):
        super().reset_state()
        if self.variant == "V8_full_trace":
            self.predicted_warehouse_trace = np.zeros((self.warehouse_number, DataConfig.EVALUATE_TIME_NUMBER), dtype=np.float64)

    def _disk_circular_resource_trace(self, item, trace_len):
        # Memoize the EXACT inherited simulator result; never substitute the
        # aligned packed week for its circular padding/evaluation-time phase.
        key = (int(item["cluster_index"]), str(item["disk_ID"]), trace_len)
        if key not in self._resource_cache:
            self._resource_cache[key] = super()._disk_circular_resource_trace(item, trace_len)
        return self._resource_cache[key]

    def load_and_preprocess_items(self):
        base = super().load_and_preprocess_items().copy()
        if self.variant in ("V2_predcluster_predamp", "V8_full_trace"):
            return base
        bundle = self._runtime_bundle
        resampled = fold_and_resample_traces(self._cached_traces_for_items(base))
        true_mean, true_cv, true_shape = trace_statistics(resampled)
        centers = bundle["prototype_centers"]
        true_cluster = bundle["clusterer"].predict(true_shape)
        pred_cluster = base.predicted_cluster.to_numpy(int)
        pred_mean = base.predicted_mean.to_numpy()
        pred_cv = base.predicted_cv.to_numpy()
        flat = np.zeros((len(base), TRACE_SLOTS_PER_DAY), np.float32)
        zeros = np.zeros(len(base))
        table = {
            "V0_flat_predmean": (flat, pred_mean, zeros),
            "V1_flat_truemean": (flat, true_mean, zeros),
            "V3_truecluster_predamp": (centers[true_cluster], pred_mean, pred_cv),
            "V4_trueshape_predamp": (true_shape, pred_mean, pred_cv),
            "V5_predcluster_trueamp": (centers[pred_cluster], true_mean, true_cv),
            "V6_truecluster_trueamp": (centers[true_cluster], true_mean, true_cv),
            "V7_trueshape_trueamp": (true_shape, true_mean, true_cv),
        }
        reconstructed = reconstruct_trace_vectors(true_shape, np.arange(len(base)), true_mean, true_cv)
        if not np.allclose(reconstructed, resampled, rtol=1e-4, atol=1e-3 * resampled.mean()):
            raise AssertionError("V7 reconstruction is not identical to the resampled truth")
        if self.variant == "V9_whale_oracle":
            vectors = np.stack(base.pre_trace_vector.to_numpy()).copy()
            whale = true_mean >= np.quantile(true_mean, 0.95)
            vectors[whale] = resampled[whale]
        else:
            shapes, means, cvs = table[self.variant]
            vectors = reconstruct_trace_vectors(shapes, np.arange(len(base)), means, cvs)
        base["pre_trace_vector"] = list(vectors)
        # Record the vectors actually used by this variant, keeping the source
        # predicted scalar columns explicitly as original TIDAL predictions.
        for slot in range(TRACE_SLOTS_PER_DAY):
            base[f"predicted_trace_slot_{slot}"] = vectors[:, slot]
        self._write_prediction_outputs(base, self._prediction_diagnostic or {})
        return base

    def _evaluation_window_trace(self, item):
        full = self._disk_circular_resource_trace(item, len(self.warehouses_trace))
        start = self.placement_item_count
        return np.asarray(full[start:start + DataConfig.EVALUATE_TIME_NUMBER, 1], dtype=np.float64)

    def select_warehouse(self, item):
        if self.variant != "V8_full_trace":
            return super().select_warehouse(item)
        # Same capacity mask, primary scores, rounding and lexsort keys as
        # TIDAL.select_warehouse; only the oracle vector's length changes.
        disk_capacity = float(item["disk_capacity"])
        capacity_after = self.warehouses_resource_allocated[:, 0] + disk_capacity
        capacity_mask = capacity_after <= self.warehouses_max[:, 0]
        eligible = np.flatnonzero(capacity_mask)
        if not len(eligible):
            self.rejected_by_capacity += 1
            return -1
        disk_trace = self._evaluation_window_trace(item)
        self._last_trace = disk_trace
        if not np.isfinite(disk_trace).all() or np.any(disk_trace < 0):
            raise ValueError("Oracle trace must be finite and non-negative")
        before = self.predicted_warehouse_trace[eligible]
        after = before + disk_trace[np.newaxis, :]
        bandwidth_limits = self.warehouses_max[eligible, 1, np.newaxis]
        before_utilization = before / bandwidth_limits
        after_utilization = after / bandwidth_limits
        if self.scheduling_method == "min_peak_utilization":
            primary_score = after_utilization.max(axis=1)
        else:
            primary_score = after_utilization.var(axis=1) - before_utilization.var(axis=1)
        mean_utilization = after_utilization.mean(axis=1)
        capacity_utilization = capacity_after[eligible] / self.warehouses_max[eligible, 0]
        order = np.lexsort((eligible, capacity_utilization, mean_utilization, np.round(primary_score, decimals=12)))
        return int(eligible[order[0]])

    def additional_state_update(self, selected_warehouse, item):
        if self.variant != "V8_full_trace":
            return super().additional_state_update(selected_warehouse, item)
        self.predicted_warehouse_trace[selected_warehouse] += self._last_trace


def fluid_reference(algorithm: OracleLadderTIDAL) -> dict[str, float | int]:
    start = algorithm.placement_item_count
    total = algorithm.warehouses_trace[start:start + DataConfig.EVALUATE_TIME_NUMBER, :, 1].sum(axis=1)
    limits = algorithm.warehouses_max[:, 1]
    np.testing.assert_array_equal(limits, np.full_like(limits, limits[0]))
    utilization = total / algorithm.warehouse_number / limits[0]
    return {
        "fluid_par": float(total.max() / total.mean()),
        "fluid_violation_count": int((utilization >= 1).sum()),
        "fluid_peak_utilization": float(utilization.max()),
    }


def validate_baseline(algorithm, metrics):
    path = Path(DirConfig.TIDAL_DIR) / algorithm.experiment_id / algorithm.scheduling_method / "TIDAL_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"Required historical V2 baseline missing: {path}")
    baseline = json.loads(path.read_text())
    keys = ("average_violation_count", "average_peak_to_average_ratio", "violation_count_by_warehouse")
    differences = {key: {"existing": baseline[key], "new": metrics[key]} for key in keys if metrics[key] != baseline[key]}
    check = {"baseline": str(path), "exact_match": not differences, "differences": differences}
    write_json(algorithm.output_dir / "baseline_validation.json", check)
    if differences:
        add_deviation(f"V2 reproduction FAILED for {algorithm.experiment_id}/{algorithm.scheduling_method}: {differences}. Remaining oracle runs stopped as required.")
        raise AssertionError("V2 does not exactly reproduce existing metrics; inspect baseline_validation.json")


def summarize() -> pd.DataFrame:
    rows = []
    for path in sorted((OUTPUT_ROOT / "exp1").glob("*/*/*/TIDAL_metrics.json")):
        metrics = json.loads(path.read_text())
        if "variant" not in metrics:
            continue
        rows.append({
            "dataset_mode": metrics["dataset"]["mode"], "experiment_id": path.parents[2].name,
            "variant": metrics["variant"], "order_seed": metrics["order_seed"],
            "policy": metrics["scheduling_method"],
            **{key: metrics[key] for key in ("average_violation_count", "average_max_violation_duration", "average_peak_to_average_ratio", "rejected_by_capacity", "fluid_par", "fluid_violation_count", "fluid_peak_utilization")},
            "mean_cv_5min": metrics["imbalance_by_window"]["5min"]["mean_cv"],
            "bandwidth_load_imbalance": metrics["load_imbalance"][1],
            "metrics_path": str(path.relative_to(OUTPUT_ROOT)),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_ROOT / "exp1_summary.csv", index=False)
    return frame


def run_experiment(ctx: Context, *, baseline_only: bool = False, include_order_runs: bool = True) -> None:
    trace_db = None
    resource_cache: dict = {}
    first_loader = ctx.algorithm.loader
    baseline_runs = [(VARIANTS[2], policy, None) for policy in SCHEDULING_METHODS]
    runs = list(baseline_runs)
    if not baseline_only:
        priority = [VARIANTS[i] for i in (4, 5, 7, 8, 0, 1, 3, 6, 9)]
        runs += [(variant, policy, None) for variant in priority for policy in SCHEDULING_METHODS]
        if include_order_runs:
            runs += [(variant, policy, seed) for variant in ORDER_VARIANTS for seed in (1, 2, 3) for policy in SCHEDULING_METHODS]
    for iteration, (variant, policy, seed) in enumerate(runs, 1):
        LOGGER.info("Experiment 1 %s run %d/%d: %s %s order=%s", ctx.mode, iteration, len(runs), variant, policy, seed)
        algorithm = OracleLadderTIDAL(
            variant=variant, output_root=OUTPUT_ROOT / "exp1", order_seed=seed,
            context=ctx, resource_cache=resource_cache, scheduling_method=policy,
            disk_limit=None, random_state=SEED, dataset_mode=ctx.mode,
            flat_selection_path=DEFAULT_FLAT_SELECTION_PATH, disks_trace=trace_db, loader=first_loader,
        )
        metrics_path = algorithm.output_dir / "TIDAL_metrics.json"
        if metrics_path.exists() and "fluid_par" in json.loads(metrics_path.read_text()):
            metrics = json.loads(metrics_path.read_text())
            LOGGER.info("Reusing completed experiment output: %s", metrics_path)
        else:
            metrics = algorithm.run()
            metrics.update(fluid_reference(algorithm))
            metrics.update(variant=variant, order_seed=seed)
            write_json(metrics_path, metrics)
            trace_db = algorithm.disks_trace
        summarize()
        if variant == VARIANTS[2] and seed is None:
            validate_baseline(algorithm, metrics)
    summary = summarize()
    mode_rows = summary[summary.dataset_mode == ctx.mode]
    if mode_rows.rejected_by_capacity.max() - mode_rows.rejected_by_capacity.min() > 0:
        add_deviation(f"{ctx.mode}: rejected-by-capacity varies between {mode_rows.rejected_by_capacity.min()} and {mode_rows.rejected_by_capacity.max()}; compare accepted sets before interpreting metrics")


def main() -> None:
    parser = parser_for("Oracle replacement ladder with the unmodified TIDAL simulator")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--no-order-runs", action="store_true")
    args = parser.parse_args()
    configure_logging()
    try:
        with threadpool_limits(limits=args.threads):
            modes = selected_modes(args.dataset_mode)
            for mode in sorted(modes, key=lambda value: value != "flat_22023"):
                ctx = load_context(mode)
                audit_context(ctx)
                run_experiment(ctx, baseline_only=args.baseline_only, include_order_runs=not args.no_order_runs)
    finally:
        from experiments.report import build_report
        build_report()


if __name__ == "__main__":
    main()
