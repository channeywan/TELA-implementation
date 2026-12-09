from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig, DirConfig


LOGGER = logging.getLogger(__name__)

RAW_INTERVAL_MINUTES = 5
DEFAULT_CACHE_PATH = (
    Path(DirConfig.CLUSTER_INFO_ROOT)
    / "disk_items_and_aligned_bandwidth_traces.joblib"
)
DEFAULT_OUTPUT_DIR = Path(DirConfig.MOTIVATION_DIR) / "flat_bandwidth_subset"
EPSILON = 1e-12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Select a fixed-size subset of disk requests whose summed bandwidth "
            "trace is as temporally flat as possible."
        )
    )
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--subset-size",
        type=int,
        default=DataConfig.DEFAULT_FLAT_SUBSET_SIZE,
        help=(
            "Number of disk requests to select "
            "(default: DataConfig.DEFAULT_FLAT_SUBSET_SIZE)."
        ),
    )
    parser.add_argument(
        "--optimization-window-minutes",
        type=int,
        default=RAW_INTERVAL_MINUTES,
        help=(
            "Mean-resampling window used only by the optimizer. The final raw "
            "5-minute aggregate is always reported."
        ),
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=4096,
        help=(
            "Random available candidates examined per greedy round; 0 examines "
            "all remaining candidates."
        ),
    )
    parser.add_argument(
        "--greedy-batch-size",
        type=int,
        default=64,
        help=(
            "Selections per candidate-pool scan. Use 1 with candidate-pool-size=0 "
            "for exact one-step greedy search."
        ),
    )
    parser.add_argument(
        "--shortlist-multiplier",
        type=int,
        default=2,
        help=(
            "The sequential greedy shortlist contains batch_size times this value."
        ),
    )
    parser.add_argument(
        "--refinement-steps",
        type=int,
        default=200,
        help="Number of random remove-and-replace refinement attempts; 0 disables it.",
    )
    parser.add_argument(
        "--refinement-pool-size",
        type=int,
        default=2048,
        help=(
            "Unselected replacement candidates examined per refinement attempt; "
            "0 examines all unselected candidates."
        ),
    )
    parser.add_argument(
        "--random-baselines",
        type=int,
        default=20,
        help="Number of equally sized random subsets used for comparison.",
    )
    parser.add_argument(
        "--cv-group-count",
        type=int,
        default=5,
        help=(
            "Split all valid disks into this many equal-count groups ordered by "
            "individual trace CV, then track every group's percentage in the "
            "selected prefix (default: 5)."
        ),
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--statistics-chunk-size",
        type=int,
        default=4096,
        help="Rows converted to float64 at once while computing trace statistics.",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=256,
        help="Log greedy progress after this many additional selections.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive_arguments = {
        "subset_size": args.subset_size,
        "optimization_window_minutes": args.optimization_window_minutes,
        "greedy_batch_size": args.greedy_batch_size,
        "shortlist_multiplier": args.shortlist_multiplier,
        "statistics_chunk_size": args.statistics_chunk_size,
        "log_every": args.log_every,
        "cv_group_count": args.cv_group_count,
    }
    for name, value in positive_arguments.items():
        if value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    nonnegative_arguments = {
        "candidate_pool_size": args.candidate_pool_size,
        "refinement_steps": args.refinement_steps,
        "refinement_pool_size": args.refinement_pool_size,
        "random_baselines": args.random_baselines,
    }
    for name, value in nonnegative_arguments.items():
        if value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative")
    if args.optimization_window_minutes % RAW_INTERVAL_MINUTES:
        raise ValueError(
            "--optimization-window-minutes must be a multiple of the raw 5-minute interval"
        )


def mean_resample_traces(
    raw_traces: np.ndarray,
    window_minutes: int,
) -> np.ndarray:
    factor = window_minutes // RAW_INTERVAL_MINUTES
    if factor == 1:
        return raw_traces
    if raw_traces.shape[1] % factor:
        raise ValueError(
            f"trace length {raw_traces.shape[1]} is not divisible by the "
            f"{window_minutes}-minute window ({factor} raw samples)"
        )
    LOGGER.info(
        "mean-resampling traces from %d to %d time points (%d-minute windows)",
        raw_traces.shape[1],
        raw_traces.shape[1] // factor,
        window_minutes,
    )
    return np.asarray(raw_traces, dtype=np.float32).reshape(
        raw_traces.shape[0], -1, factor
    ).mean(axis=2, dtype=np.float32)


def compute_trace_statistics(
    traces: np.ndarray,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-trace mean, centered squared norm, and a valid-row mask."""
    row_count, trace_length = traces.shape
    means = np.empty(row_count, dtype=np.float64)
    centered_norms = np.empty(row_count, dtype=np.float64)
    LOGGER.info(
        "computing sufficient statistics for %d traces of length %d",
        row_count,
        trace_length,
    )
    for start in range(0, row_count, chunk_size):
        end = min(start + chunk_size, row_count)
        block = np.asarray(traces[start:end], dtype=np.float64)
        block_means = block.mean(axis=1)
        squared_norms = np.einsum("ij,ij->i", block, block, optimize=True)
        means[start:end] = block_means
        centered_norms[start:end] = np.maximum(
            squared_norms - trace_length * np.square(block_means),
            0.0,
        )
    valid_mask = (
        np.isfinite(means)
        & (means > EPSILON)
        & np.isfinite(centered_norms)
    )
    LOGGER.info(
        "trace statistics ready: valid=%d invalid=%d",
        int(valid_mask.sum()),
        int((~valid_mask).sum()),
    )
    return means, centered_norms, valid_mask


def cv_squared(
    centered_squared_norm: np.ndarray | float,
    aggregate_mean: np.ndarray | float,
    trace_length: int,
) -> np.ndarray | float:
    return np.maximum(centered_squared_norm, 0.0) / (
        trace_length * np.maximum(np.square(aggregate_mean), EPSILON)
    )


def assign_individual_cv_groups(
    means: np.ndarray,
    centered_norms: np.ndarray,
    valid_mask: np.ndarray,
    trace_length: int,
    group_count: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Assign valid disks to equal-count groups ordered by individual CV."""
    individual_cvs = np.sqrt(
        cv_squared(centered_norms, means, trace_length)
    ).astype(np.float64)
    valid_indices = np.flatnonzero(valid_mask)
    if group_count > len(valid_indices):
        raise ValueError(
            f"CV group count {group_count} exceeds valid disk count "
            f"{len(valid_indices)}"
        )

    ordered_indices = valid_indices[
        np.argsort(individual_cvs[valid_indices], kind="stable")
    ]
    group_labels = np.full(len(means), -1, dtype=np.int64)
    summary_rows: list[dict[str, Any]] = []
    for group_id, member_indices in enumerate(
        np.array_split(ordered_indices, group_count)
    ):
        group_labels[member_indices] = group_id
        values = individual_cvs[member_indices]
        summary_rows.append(
            {
                "cv_group": group_id + 1,
                "description": (
                    "lowest individual CV"
                    if group_id == 0
                    else "highest individual CV"
                    if group_id == group_count - 1
                    else f"individual CV quantile {group_id + 1}/{group_count}"
                ),
                "disk_count": len(member_indices),
                "all_disk_percentage": 100.0 * len(member_indices) / len(valid_indices),
                "individual_cv_min": float(values.min()),
                "individual_cv_median": float(np.median(values)),
                "individual_cv_max": float(values.max()),
            }
        )
    return group_labels, individual_cvs, pd.DataFrame(summary_rows)


def sample_pool(
    available_indices: np.ndarray,
    pool_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if pool_size == 0 or len(available_indices) <= pool_size:
        return available_indices
    return rng.choice(available_indices, size=pool_size, replace=False)


def select_flat_subset(
    traces: np.ndarray,
    means: np.ndarray,
    centered_norms: np.ndarray,
    valid_mask: np.ndarray,
    subset_size: int,
    candidate_pool_size: int,
    batch_size: int,
    shortlist_multiplier: int,
    refinement_steps: int,
    refinement_pool_size: int,
    random_state: int,
    log_every: int,
    cv_group_labels: np.ndarray,
    cv_group_count: int,
) -> tuple[list[int], pd.DataFrame]:
    """Stochastic batched greedy selection followed by one-for-one swaps.

    For aggregate trace S and candidate x, the exact squared-CV score is

        ||center(S) + center(x)||^2 / (T * (mean(S) + mean(x))^2).

    Per-trace means and centered norms are precomputed. Candidate scoring then
    needs only one matrix-vector product per pool scan.
    """
    valid_count = int(valid_mask.sum())
    if subset_size > valid_count:
        raise ValueError(
            f"subset size {subset_size} exceeds the {valid_count} valid traces"
        )

    rng = np.random.default_rng(random_state)
    row_count, trace_length = traces.shape
    selected_mask = np.zeros(row_count, dtype=bool)
    selected_indices: list[int] = []
    aggregate_centered = np.zeros(trace_length, dtype=np.float64)
    aggregate_mean = 0.0
    aggregate_centered_norm = 0.0
    progress_rows: list[dict[str, Any]] = []
    selected_cv_group_counts = np.zeros(cv_group_count, dtype=np.int64)
    next_log_count = min(log_every, subset_size)

    def cv_group_percentages(selected_count: int) -> dict[str, float]:
        return {
            f"cv_group_{group_id + 1}_percentage": (
                100.0 * selected_cv_group_counts[group_id] / selected_count
            )
            for group_id in range(cv_group_count)
        }

    LOGGER.info(
        "starting greedy selection: target=%d candidate_pool=%s batch=%d shortlist=%dx",
        subset_size,
        "all" if candidate_pool_size == 0 else candidate_pool_size,
        batch_size,
        shortlist_multiplier,
    )
    while len(selected_indices) < subset_size:
        available = np.flatnonzero(valid_mask & ~selected_mask)
        pool_indices = sample_pool(available, candidate_pool_size, rng)
        pool_traces = np.asarray(traces[pool_indices], dtype=np.float64)

        pool_dots = pool_traces @ aggregate_centered
        pool_new_norms = np.maximum(
            aggregate_centered_norm
            + 2.0 * pool_dots
            + centered_norms[pool_indices],
            0.0,
        )
        pool_scores = cv_squared(
            pool_new_norms,
            aggregate_mean + means[pool_indices],
            trace_length,
        )

        remaining = subset_size - len(selected_indices)
        current_batch_size = min(batch_size, remaining, len(pool_indices))
        shortlist_size = min(
            len(pool_indices),
            max(current_batch_size, current_batch_size * shortlist_multiplier),
        )
        if shortlist_size == len(pool_indices):
            shortlist_positions = np.arange(len(pool_indices))
        else:
            shortlist_positions = np.argpartition(
                pool_scores, shortlist_size - 1
            )[:shortlist_size]

        shortlist_indices = pool_indices[shortlist_positions]
        shortlist_traces = pool_traces[shortlist_positions]
        shortlist_means = means[shortlist_indices]
        shortlist_centered_norms = centered_norms[shortlist_indices]
        shortlist_dots = shortlist_traces @ aggregate_centered
        shortlist_available = np.ones(shortlist_size, dtype=bool)

        # Select sequentially inside the shortlist. Updating all shortlist dots
        # accounts for correlations between candidates in the same batch and
        # avoids choosing a batch of nearly identical traces.
        for _ in range(current_batch_size):
            new_norms = np.maximum(
                aggregate_centered_norm
                + 2.0 * shortlist_dots
                + shortlist_centered_norms,
                0.0,
            )
            scores = np.asarray(
                cv_squared(
                    new_norms,
                    aggregate_mean + shortlist_means,
                    trace_length,
                )
            )
            scores[~shortlist_available] = np.inf
            shortlist_position = int(np.argmin(scores))
            source_index = int(shortlist_indices[shortlist_position])

            candidate_centered = (
                shortlist_traces[shortlist_position]
                - shortlist_means[shortlist_position]
            )
            aggregate_centered += candidate_centered
            aggregate_mean += float(shortlist_means[shortlist_position])
            aggregate_centered_norm = float(
                np.dot(aggregate_centered, aggregate_centered)
            )
            shortlist_dots += shortlist_traces @ candidate_centered

            shortlist_available[shortlist_position] = False
            selected_mask[source_index] = True
            selected_indices.append(source_index)
            cv_group = int(cv_group_labels[source_index])
            if not 0 <= cv_group < cv_group_count:
                raise RuntimeError(
                    f"selected disk {source_index} has invalid CV group {cv_group}"
                )
            selected_cv_group_counts[cv_group] += 1
            current_cv = float(
                np.sqrt(
                    cv_squared(
                        aggregate_centered_norm,
                        aggregate_mean,
                        trace_length,
                    )
                )
            )
            progress_row = {
                "phase": "greedy",
                "iteration": len(selected_indices),
                "selected_count": len(selected_indices),
                "accepted": True,
                "cv": current_cv,
            }
            progress_row.update(cv_group_percentages(len(selected_indices)))
            progress_rows.append(progress_row)

        if len(selected_indices) >= next_log_count or len(selected_indices) == subset_size:
            LOGGER.info(
                "greedy progress: %d/%d selected, optimization CV=%.6f",
                len(selected_indices),
                subset_size,
                current_cv,
            )
            next_log_count = min(next_log_count + log_every, subset_size)

    accepted_swaps = 0
    if refinement_steps:
        LOGGER.info(
            "starting swap refinement: attempts=%d replacement_pool=%s",
            refinement_steps,
            "all" if refinement_pool_size == 0 else refinement_pool_size,
        )
    effective_refinement_steps = refinement_steps
    if subset_size == valid_count and refinement_steps:
        LOGGER.warning(
            "swap refinement is disabled because the selected subset already "
            "contains every valid disk"
        )
        effective_refinement_steps = 0
    for refinement_iteration in range(1, effective_refinement_steps + 1):
        selected_position = int(rng.integers(len(selected_indices)))
        removed_index = selected_indices[selected_position]
        removed_trace = np.asarray(traces[removed_index], dtype=np.float64)
        removed_centered = removed_trace - means[removed_index]
        base_centered = aggregate_centered - removed_centered
        base_mean = aggregate_mean - float(means[removed_index])
        base_norm = float(np.dot(base_centered, base_centered))

        available = np.flatnonzero(valid_mask & ~selected_mask)
        pool_indices = sample_pool(available, refinement_pool_size, rng)
        pool_traces = np.asarray(traces[pool_indices], dtype=np.float64)
        pool_dots = pool_traces @ base_centered
        replacement_norms = np.maximum(
            base_norm + 2.0 * pool_dots + centered_norms[pool_indices],
            0.0,
        )
        replacement_scores = np.asarray(
            cv_squared(
                replacement_norms,
                base_mean + means[pool_indices],
                trace_length,
            )
        )
        best_position = int(np.argmin(replacement_scores))
        replacement_index = int(pool_indices[best_position])
        current_score = float(
            cv_squared(
                aggregate_centered_norm,
                aggregate_mean,
                trace_length,
            )
        )
        accepted = bool(replacement_scores[best_position] < current_score)

        if accepted:
            replacement_centered = (
                pool_traces[best_position] - means[replacement_index]
            )
            aggregate_centered = base_centered + replacement_centered
            aggregate_mean = base_mean + float(means[replacement_index])
            aggregate_centered_norm = float(
                np.dot(aggregate_centered, aggregate_centered)
            )
            selected_mask[removed_index] = False
            selected_mask[replacement_index] = True
            selected_indices[selected_position] = replacement_index
            selected_cv_group_counts[int(cv_group_labels[removed_index])] -= 1
            selected_cv_group_counts[int(cv_group_labels[replacement_index])] += 1
            accepted_swaps += 1

        progress_row = {
            "phase": "refinement",
            "iteration": refinement_iteration,
            "selected_count": subset_size,
            "accepted": accepted,
            "cv": float(
                np.sqrt(
                    cv_squared(
                        aggregate_centered_norm,
                        aggregate_mean,
                        trace_length,
                    )
                )
            ),
        }
        progress_row.update(cv_group_percentages(subset_size))
        progress_rows.append(progress_row)
        if refinement_iteration % max(1, min(50, effective_refinement_steps)) == 0:
            LOGGER.info(
                "refinement progress: %d/%d attempts, accepted=%d, CV=%.6f",
                refinement_iteration,
                refinement_steps,
                accepted_swaps,
                progress_rows[-1]["cv"],
            )

    LOGGER.info(
        "selection completed: selected=%d accepted_swaps=%d optimization_CV=%.6f",
        len(selected_indices),
        accepted_swaps,
        progress_rows[-1]["cv"],
    )
    return selected_indices, pd.DataFrame(progress_rows)


def sum_selected_traces(
    traces: np.ndarray,
    indices: np.ndarray | list[int],
    chunk_size: int = 512,
) -> np.ndarray:
    indices_array = np.asarray(indices, dtype=np.int64)
    aggregate = np.zeros(traces.shape[1], dtype=np.float64)
    for start in range(0, len(indices_array), chunk_size):
        chunk_indices = indices_array[start : start + chunk_size]
        aggregate += np.asarray(traces[chunk_indices], dtype=np.float64).sum(axis=0)
    return aggregate


def trace_metrics(trace: np.ndarray) -> dict[str, float]:
    mean = float(np.mean(trace))
    std = float(np.std(trace))
    minimum = float(np.min(trace))
    maximum = float(np.max(trace))
    return {
        "mean": mean,
        "std": std,
        "cv": std / max(abs(mean), EPSILON),
        "min": minimum,
        "max": maximum,
        "peak_to_average": maximum / max(abs(mean), EPSILON),
        "range_to_average": (maximum - minimum) / max(abs(mean), EPSILON),
    }


def evaluate_random_baselines(
    raw_traces: np.ndarray,
    valid_indices: np.ndarray,
    subset_size: int,
    baseline_count: int,
    random_state: int,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    if baseline_count == 0:
        return pd.DataFrame(), None
    LOGGER.info("evaluating %d equally sized random subsets", baseline_count)
    rng = np.random.default_rng(random_state + 1)
    rows: list[dict[str, float | int]] = []
    first_aggregate: np.ndarray | None = None
    for baseline_index in range(baseline_count):
        indices = rng.choice(valid_indices, size=subset_size, replace=False)
        aggregate = sum_selected_traces(raw_traces, indices)
        if first_aggregate is None:
            first_aggregate = aggregate
        rows.append({"baseline": baseline_index, **trace_metrics(aggregate)})
    return pd.DataFrame(rows), first_aggregate


def make_aggregate_table(
    selected_aggregate: np.ndarray,
    random_aggregate: np.ndarray | None,
) -> pd.DataFrame:
    slots_per_day = 24 * 60 // RAW_INTERVAL_MINUTES
    slots = np.arange(len(selected_aggregate))
    table = pd.DataFrame(
        {
            "time_slot": slots,
            "elapsed_minutes": slots * RAW_INTERVAL_MINUTES,
            "day_index": slots // slots_per_day,
            "minute_in_day": (slots % slots_per_day) * RAW_INTERVAL_MINUTES,
            "selected_bandwidth": selected_aggregate,
            "selected_bandwidth_over_mean": selected_aggregate
            / max(float(selected_aggregate.mean()), EPSILON),
        }
    )
    if random_aggregate is not None:
        table["random_baseline_bandwidth"] = random_aggregate
        table["random_baseline_bandwidth_over_mean"] = random_aggregate / max(
            float(random_aggregate.mean()), EPSILON
        )
    return table


def plot_results(
    aggregate_table: pd.DataFrame,
    progress: pd.DataFrame,
    selected_metrics: dict[str, float],
    random_metrics: pd.DataFrame,
    subset_size: int,
    optimization_window_minutes: int,
    cv_group_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    elapsed_days = aggregate_table["elapsed_minutes"].to_numpy() / (24 * 60)
    figure, axes = plt.subplots(3, 1, figsize=(15, 12), constrained_layout=True)

    axes[0].plot(
        elapsed_days,
        aggregate_table["selected_bandwidth"],
        color="tab:blue",
        linewidth=1.0,
    )
    axes[0].set_ylabel("Summed bandwidth")
    axes[0].set_title("Selected subset: raw 5-minute aggregate")
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        elapsed_days,
        aggregate_table["selected_bandwidth_over_mean"],
        label=f"selected (CV={selected_metrics['cv']:.4f})",
        color="tab:blue",
        linewidth=1.2,
    )
    if "random_baseline_bandwidth_over_mean" in aggregate_table:
        random_median_cv = float(random_metrics["cv"].median())
        axes[1].plot(
            elapsed_days,
            aggregate_table["random_baseline_bandwidth_over_mean"],
            label=f"one random subset (random median CV={random_median_cv:.4f})",
            color="tab:orange",
            linewidth=0.9,
            alpha=0.8,
        )
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Bandwidth / weekly mean")
    axes[1].set_title("Normalized aggregate comparison")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    greedy_progress = progress[progress["phase"] == "greedy"]
    axes[2].plot(
        greedy_progress["selected_count"],
        greedy_progress["cv"],
        color="tab:green",
        linewidth=1.2,
        label="greedy CV",
    )
    refinement_progress = progress[progress["phase"] == "refinement"]
    if not refinement_progress.empty:
        final_cv = float(progress.iloc[-1]["cv"])
        axes[2].scatter(
            [subset_size],
            [final_cv],
            color="tab:red",
            marker="*",
            s=90,
            label="after swap refinement",
            zorder=3,
        )
    axes[2].set_xlabel("Selected disk count")
    axes[2].set_ylabel("Optimization CV")
    axes[2].set_title("Selection objective history and individual-CV composition")
    axes[2].grid(alpha=0.25)

    composition_axis = axes[2].twinx()
    colors = plt.cm.viridis(
        np.linspace(0.05, 0.95, len(cv_group_summary))
    )
    for row, color in zip(cv_group_summary.itertuples(index=False), colors):
        group_id = int(row.cv_group)
        composition_axis.plot(
            greedy_progress["selected_count"],
            greedy_progress[f"cv_group_{group_id}_percentage"],
            color=color,
            linewidth=1.0,
            alpha=0.85,
            label=(
                f"CV group {group_id} "
                f"[{row.individual_cv_min:.3f}, {row.individual_cv_max:.3f}]"
            ),
        )
    expected_percentage = 100.0 / len(cv_group_summary)
    composition_axis.axhline(
        expected_percentage,
        color="gray",
        linestyle=":",
        linewidth=0.9,
        label=f"unbiased share ({expected_percentage:.1f}%)",
    )
    composition_axis.set_ylabel("Share of selected disks (%)")
    composition_axis.set_ylim(0, 100)
    cv_handles, cv_labels = axes[2].get_legend_handles_labels()
    group_handles, group_labels = composition_axis.get_legend_handles_labels()
    axes[2].legend(
        cv_handles + group_handles,
        cv_labels + group_labels,
        loc="upper left",
        fontsize=8,
        ncol=2,
    )

    total_days = len(aggregate_table) * RAW_INTERVAL_MINUTES / (24 * 60)
    # A seven-day trace has samples in [0, 7), so label the seven actual days
    # rather than displaying a misleading "Day 8" at the right boundary.
    day_ticks = np.arange(0, int(np.ceil(total_days)))
    for axis in axes[:2]:
        axis.set_xlim(0, total_days)
        axis.set_xticks(day_ticks)
        axis.set_xticklabels([f"Day {day + 1}" for day in day_ticks])
        axis.set_xlabel("Day of aligned week")

    figure.suptitle(
        "Flat bandwidth subset selection | "
        f"n={subset_size}, optimization window={optimization_window_minutes} min",
        fontsize=14,
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def run(args: argparse.Namespace) -> dict[str, Any]:
    validate_args(args)
    started_at = time.perf_counter()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("loading items and bandwidth traces from %s", args.cache_path)
    items, raw_traces = joblib.load(args.cache_path, mmap_mode="r")
    items = items.reset_index(drop=True)
    if len(items) != raw_traces.shape[0]:
        raise ValueError(
            f"cache alignment error: {len(items)} items but {raw_traces.shape[0]} traces"
        )
    if raw_traces.ndim != 2:
        raise ValueError(f"expected a 2-D trace matrix, got shape {raw_traces.shape}")
    LOGGER.info(
        "cache loaded: items=%d raw_trace_shape=%s dtype=%s",
        len(items),
        raw_traces.shape,
        raw_traces.dtype,
    )

    optimization_traces = mean_resample_traces(
        raw_traces,
        args.optimization_window_minutes,
    )
    means, centered_norms, valid_mask = compute_trace_statistics(
        optimization_traces,
        args.statistics_chunk_size,
    )
    cv_group_labels, individual_cvs, cv_group_summary = (
        assign_individual_cv_groups(
            means,
            centered_norms,
            valid_mask,
            optimization_traces.shape[1],
            args.cv_group_count,
        )
    )
    LOGGER.info(
        "split %d valid disks into %d equal-count individual-CV groups",
        int(valid_mask.sum()),
        args.cv_group_count,
    )

    selected_indices, progress = select_flat_subset(
        traces=optimization_traces,
        means=means,
        centered_norms=centered_norms,
        valid_mask=valid_mask,
        subset_size=args.subset_size,
        candidate_pool_size=args.candidate_pool_size,
        batch_size=args.greedy_batch_size,
        shortlist_multiplier=args.shortlist_multiplier,
        refinement_steps=args.refinement_steps,
        refinement_pool_size=args.refinement_pool_size,
        random_state=args.random_state,
        log_every=args.log_every,
        cv_group_labels=cv_group_labels,
        cv_group_count=args.cv_group_count,
    )

    LOGGER.info("computing final raw and optimization-window aggregate traces")
    selected_raw_aggregate = sum_selected_traces(raw_traces, selected_indices)
    selected_optimization_aggregate = sum_selected_traces(
        optimization_traces, selected_indices
    )
    raw_metrics = trace_metrics(selected_raw_aggregate)
    optimization_metrics = trace_metrics(selected_optimization_aggregate)

    valid_indices = np.flatnonzero(valid_mask)
    random_metrics, random_raw_aggregate = evaluate_random_baselines(
        raw_traces=raw_traces,
        valid_indices=valid_indices,
        subset_size=args.subset_size,
        baseline_count=args.random_baselines,
        random_state=args.random_state,
    )

    selected_items = items.iloc[selected_indices].copy()
    selected_items.insert(0, "selected_rank", np.arange(1, len(selected_items) + 1))
    selected_items.insert(1, "source_row_index", selected_indices)
    selected_items.insert(2, "individual_trace_cv", individual_cvs[selected_indices])
    selected_items.insert(3, "cv_group", cv_group_labels[selected_indices] + 1)
    selected_items.to_csv(args.output_dir / "selected_items.csv", index=False)
    progress.to_csv(args.output_dir / "selection_progress.csv", index=False)
    random_metrics.to_csv(args.output_dir / "random_baseline_metrics.csv", index=False)
    final_group_counts = np.bincount(
        cv_group_labels[selected_indices], minlength=args.cv_group_count
    )
    cv_group_summary["selected_disk_count"] = final_group_counts
    cv_group_summary["selected_disk_percentage"] = (
        100.0 * final_group_counts / len(selected_indices)
    )
    cv_group_summary.to_csv(
        args.output_dir / "individual_cv_group_summary.csv", index=False
    )

    aggregate_table = make_aggregate_table(
        selected_raw_aggregate,
        random_raw_aggregate,
    )
    aggregate_table.to_csv(args.output_dir / "aggregate_bandwidth.csv", index=False)
    plot_results(
        aggregate_table=aggregate_table,
        progress=progress,
        selected_metrics=raw_metrics,
        random_metrics=random_metrics,
        subset_size=args.subset_size,
        optimization_window_minutes=args.optimization_window_minutes,
        cv_group_summary=cv_group_summary,
        output_path=args.output_dir / "flat_bandwidth_subset.png",
    )

    random_summary: dict[str, Any] = {}
    if not random_metrics.empty:
        random_cv = random_metrics["cv"]
        random_summary = {
            "count": len(random_metrics),
            "cv_mean": float(random_cv.mean()),
            "cv_std": float(random_cv.std(ddof=0)),
            "cv_min": float(random_cv.min()),
            "cv_median": float(random_cv.median()),
            "cv_max": float(random_cv.max()),
            "selected_cv_improvement_vs_random_median": float(
                (random_cv.median() - raw_metrics["cv"])
                / max(random_cv.median(), EPSILON)
            ),
        }

    result = {
        "config": {
            "cache_path": args.cache_path,
            "output_dir": args.output_dir,
            "subset_size": args.subset_size,
            "optimization_window_minutes": args.optimization_window_minutes,
            "candidate_pool_size": args.candidate_pool_size,
            "greedy_batch_size": args.greedy_batch_size,
            "shortlist_multiplier": args.shortlist_multiplier,
            "refinement_steps": args.refinement_steps,
            "refinement_pool_size": args.refinement_pool_size,
            "random_baselines": args.random_baselines,
            "cv_group_count": args.cv_group_count,
            "random_state": args.random_state,
        },
        "data": {
            "item_count": len(items),
            "valid_item_count": int(valid_mask.sum()),
            "raw_trace_length": int(raw_traces.shape[1]),
            "optimization_trace_length": int(optimization_traces.shape[1]),
        },
        "selected_raw_5min_metrics": raw_metrics,
        "selected_optimization_window_metrics": optimization_metrics,
        "individual_cv_group_summary": cv_group_summary.to_dict("records"),
        "random_baseline_summary": random_summary,
        "runtime_seconds": time.perf_counter() - started_at,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(json_ready(result), file, ensure_ascii=False, indent=2)

    LOGGER.info(
        "all outputs written to %s | raw CV=%.6f peak/average=%.6f runtime=%.1fs",
        args.output_dir,
        raw_metrics["cv"],
        raw_metrics["peak_to_average"],
        result["runtime_seconds"],
    )
    return result


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()
