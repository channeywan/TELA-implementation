from __future__ import annotations

import argparse
import logging
import multiprocessing
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig, DirConfig
from data.loader import DiskDataLoader
from data.text_embadding import build_hnsw_index, embed_texts, query_embedding_neighbors


LOGGER = logging.getLogger(__name__)
TRACE_CHANNELS = ("bandwidth", "IOPS")
SAMPLE_INTERVAL_MINUTES = 5
SEMANTIC_RANDOM_MEAN = 0.8758
SEMANTIC_RANDOM_STD = 0.0245
DEFAULT_OUTPUT_DIR = Path(DirConfig.MOTIVATION_DIR) / "shift_resample_trace_similarity"

WORKER_ITEMS: pd.DataFrame | None = None
WORKER_TRACES: np.ndarray | None = None
WORKER_NEAREST_RIGHT: np.ndarray | None = None
WORKER_NEAREST_SEMANTIC: np.ndarray | None = None
WORKER_RANDOM_RIGHT: np.ndarray | None = None
WORKER_RANDOM_SEMANTIC: np.ndarray | None = None
WORKER_CHANNEL_INDICES: list[int] | None = None
WORKER_CHANNEL_NAMES: list[str] | None = None
WORKER_OUTPUT_DIR: Path | None = None
WORKER_SAVE_PAIR_CSV = False


def comma_separated_ints(raw: str) -> list[int]:
    return [int(value.strip()) for value in raw.split(",") if value.strip()]


def comma_separated_strings(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep trace shifts, resampling windows, and aggregation functions; "
            "compare semantic similarity with resampled-trace cosine similarity."
        )
    )
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--shift-minutes",
        type=comma_separated_ints,
        default=comma_separated_ints("-60,-30,-10,-5,0,5,10,30,60"),
        help="Comma-separated circular shifts. Positive moves traces later.",
    )
    parser.add_argument(
        "--window-minutes",
        type=comma_separated_ints,
        default=comma_separated_ints("10,15,20,30,60,120,180,240,360"),
    )
    parser.add_argument(
        "--aggregations",
        type=comma_separated_strings,
        default=comma_separated_strings("mean,median"),
    )
    parser.add_argument(
        "--trace-channels",
        type=comma_separated_strings,
        default=comma_separated_strings("bandwidth"),
        help="Channels whose cosine similarities are averaged.",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(4, multiprocessing.cpu_count())),
        help=(
            "Configuration worker processes. Defaults to min(4, CPU cores) "
            "to limit memory used by concurrent resampling."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--save-pair-csv",
        action="store_true",
        help="Save the 2N pair rows for every configuration (can use substantial disk space).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.shift_minutes or not args.window_minutes or not args.aggregations:
        raise ValueError("shift, window, and aggregation lists must not be empty")
    for value in [*args.shift_minutes, *args.window_minutes]:
        if value % SAMPLE_INTERVAL_MINUTES != 0:
            raise ValueError(f"{value} minutes is not divisible by {SAMPLE_INTERVAL_MINUTES}")
    invalid_aggregations = set(args.aggregations) - {"mean", "median"}
    if invalid_aggregations:
        raise ValueError(f"unsupported aggregations: {sorted(invalid_aggregations)}")
    invalid_channels = set(args.trace_channels) - set(TRACE_CHANNELS)
    if invalid_channels or not args.trace_channels:
        raise ValueError(f"invalid trace channels: {sorted(invalid_channels)}")


def load_valid_items_and_traces() -> tuple[pd.DataFrame, np.ndarray]:
    items, trace_db = DiskDataLoader().load_items_and_aligned_trace(
        DataConfig.CLUSTER_DIR_LIST
    )
    rows: list[pd.Series] = []
    traces: list[np.ndarray] = []
    missing = invalid = 0
    for _, row in items.iterrows():
        trace_df = trace_db.get(int(row["cluster_index"]), {}).get(row["disk_ID"])
        if trace_df is None:
            missing += 1
            continue
        try:
            trace = (
                trace_df.loc[:, TRACE_CHANNELS]
                .iloc[: DataConfig.TRACE_LEN]
                .to_numpy(dtype=np.float32)
            )
            if len(trace) != DataConfig.TRACE_LEN or not np.isfinite(trace).all():
                raise ValueError("invalid aligned trace")
        except (KeyError, TypeError, ValueError):
            invalid += 1
            continue
        rows.append(row)
        traces.append(trace)
    valid_items = pd.DataFrame(rows).reset_index(drop=True)
    if len(valid_items) < 2:
        raise RuntimeError("at least two valid aligned traces are required")
    LOGGER.info(
        "loaded %d valid disks; skipped %d missing and %d invalid traces",
        len(valid_items),
        missing,
        invalid,
    )
    return valid_items, np.stack(traces)


def build_pairs(
    embeddings: np.ndarray,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    count = len(embeddings)
    index = build_hnsw_index(
        embeddings,
        space="cosine",
        ef_search=max(50, min(count, 200)),
    )
    labels, distances = query_embedding_neighbors(index, embeddings, top_k=2)
    nearest_right = np.empty(count, dtype=np.int64)
    nearest_semantic = np.empty(count, dtype=np.float32)
    for left, (label_row, distance_row) in enumerate(zip(labels, distances)):
        candidates = [
            (int(label), float(distance))
            for label, distance in zip(label_row, distance_row)
            if int(label) != left
        ]
        if not candidates:
            raise RuntimeError(f"HNSW found no non-self neighbor for row {left}")
        nearest_right[left], distance = candidates[0]
        nearest_semantic[left] = 1.0 - distance

    rng = random.Random(random_seed)
    random_right = np.empty(count, dtype=np.int64)
    for left in range(count):
        right = rng.randrange(count - 1)
        random_right[left] = right + (right >= left)
    random_semantic = np.einsum(
        "ij,ij->i", embeddings, embeddings[random_right], optimize=True
    ).astype(np.float32)
    return nearest_right, nearest_semantic, random_right, random_semantic


def shift_and_resample(
    traces: np.ndarray,
    shift_minutes: int,
    window_minutes: int,
    aggregation: str,
    channel_indices: list[int],
) -> np.ndarray:
    shift_steps = shift_minutes // SAMPLE_INTERVAL_MINUTES
    window_steps = window_minutes // SAMPLE_INTERVAL_MINUTES
    usable_steps = (traces.shape[1] // window_steps) * window_steps
    resampled_channels = []
    # Process channels separately to avoid making multiple full-size 3-D copies.
    for channel_index in channel_indices:
        shifted = np.roll(traces[:, :, channel_index], shift_steps, axis=1)
        windows = shifted[:, :usable_steps].reshape(
            len(shifted), usable_steps // window_steps, window_steps
        )
        if aggregation == "mean":
            values = windows.mean(axis=2, dtype=np.float32)
        elif aggregation == "median":
            values = np.median(windows, axis=2).astype(np.float32)
        else:
            raise ValueError(f"unsupported aggregation: {aggregation}")
        resampled_channels.append(values)
    return np.stack(resampled_channels, axis=2)


def paired_channel_cosine(
    vectors: np.ndarray,
    right_indices: np.ndarray,
    eps: float = 1e-12,
) -> np.ndarray:
    """Calculate centered cosine (Pearson correlation) per channel and pair."""
    # Centering removes the large positive workload baseline. Dividing each
    # centered vector by its standard deviation is unnecessary: cosine is
    # invariant to positive scalar multiplication, so this is mathematically
    # equivalent to cosine similarity after per-vector z-score normalization.
    centered = vectors - vectors.mean(axis=1, keepdims=True)
    left = centered
    right = centered[right_indices]
    dots = np.einsum("ntc,ntc->nc", left, right, optimize=True)
    left_norms = np.sqrt(np.einsum("ntc,ntc->nc", left, left, optimize=True))
    right_norms = np.sqrt(np.einsum("ntc,ntc->nc", right, right, optimize=True))
    denominators = left_norms * right_norms
    cosine = np.divide(
        dots,
        denominators,
        out=np.full_like(dots, np.nan, dtype=np.float32),
        where=denominators > eps,
    )
    # A constant/all-zero vector has no defined direction after centering.
    # Average only valid channels; a pair with no valid channel remains NaN.
    valid = np.isfinite(cosine)
    valid_counts = valid.sum(axis=1)
    pair_similarity = np.divide(
        np.nansum(cosine, axis=1),
        valid_counts,
        out=np.full(len(cosine), np.nan, dtype=np.float32),
        where=valid_counts > 0,
    )
    return np.clip(pair_similarity, -1.0, 1.0)


def calibrated_semantic_similarity(values: np.ndarray) -> np.ndarray:
    return (values - SEMANTIC_RANDOM_MEAN) / SEMANTIC_RANDOM_STD


def finite_pair_values(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(left) & np.isfinite(right)
    return left[valid], right[valid]


def spearman_correlation(semantic: np.ndarray, trace: np.ndarray) -> float:
    semantic, trace = finite_pair_values(semantic, trace)
    if len(semantic) < 2 or np.all(semantic == semantic[0]) or np.all(trace == trace[0]):
        return float("nan")
    return float(spearmanr(semantic, trace).statistic)


def trace_comparison_metrics(
    nearest_semantic: np.ndarray,
    nearest_trace: np.ndarray,
    random_semantic: np.ndarray,
    random_trace: np.ndarray,
) -> dict[str, float | int]:
    nearest_valid = nearest_trace[np.isfinite(nearest_trace)]
    random_valid = random_trace[np.isfinite(random_trace)]
    nearest_mean = float(np.mean(nearest_valid)) if len(nearest_valid) else float("nan")
    random_mean = float(np.mean(random_valid)) if len(random_valid) else float("nan")
    nearest_median = float(np.median(nearest_valid)) if len(nearest_valid) else float("nan")
    random_median = float(np.median(random_valid)) if len(random_valid) else float("nan")
    pooled_variance = (
        (float(np.var(nearest_valid, ddof=1)) + float(np.var(random_valid, ddof=1))) / 2
        if len(nearest_valid) > 1 and len(random_valid) > 1
        else float("nan")
    )
    cohens_d = (
        (nearest_mean - random_mean) / np.sqrt(pooled_variance)
        if np.isfinite(pooled_variance) and pooled_variance > 0
        else float("nan")
    )
    paired_valid = np.isfinite(nearest_trace) & np.isfinite(random_trace)
    probability_nearest_greater = (
        float(np.mean(nearest_trace[paired_valid] > random_trace[paired_valid]))
        if paired_valid.any()
        else float("nan")
    )
    all_semantic = np.concatenate([nearest_semantic, random_semantic])
    all_trace = np.concatenate([nearest_trace, random_trace])
    return {
        "nearest_valid_pairs": int(len(nearest_valid)),
        "nearest_invalid_pairs": int(np.isnan(nearest_trace).sum()),
        "random_valid_pairs": int(len(random_valid)),
        "random_invalid_pairs": int(np.isnan(random_trace).sum()),
        "nearest_trace_similarity_mean": nearest_mean,
        "nearest_trace_similarity_median": nearest_median,
        "random_trace_similarity_mean": random_mean,
        "random_trace_similarity_median": random_median,
        "nearest_random_mean_difference": nearest_mean - random_mean,
        "nearest_random_median_difference": nearest_median - random_median,
        "cohens_d": float(cohens_d),
        "probability_nearest_greater_than_random": probability_nearest_greater,
        "spearman_nearest": spearman_correlation(nearest_semantic, nearest_trace),
        "spearman_random": spearman_correlation(random_semantic, random_trace),
        "spearman_all_pairs": spearman_correlation(all_semantic, all_trace),
    }


def plot_scatter(
    nearest_semantic: np.ndarray,
    nearest_trace: np.ndarray,
    random_semantic: np.ndarray,
    random_trace: np.ndarray,
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    random_valid = np.isfinite(random_semantic) & np.isfinite(random_trace)
    nearest_valid = np.isfinite(nearest_semantic) & np.isfinite(nearest_trace)
    ax.scatter(
        calibrated_semantic_similarity(random_semantic[random_valid]),
        random_trace[random_valid],
        s=9,
        alpha=0.35,
        color="#E45756",
        edgecolors="none",
        label=f"Random pairs (valid n={int(random_valid.sum())})",
    )
    ax.scatter(
        calibrated_semantic_similarity(nearest_semantic[nearest_valid]),
        nearest_trace[nearest_valid],
        s=9,
        alpha=0.45,
        color="#4C78A8",
        edgecolors="none",
        label=f"HNSW nearest pairs (valid n={int(nearest_valid.sum())})",
    )
    ax.set_xlabel("Calibrated semantic similarity (z-score)")
    ax.set_ylabel("Resampled trace cosine similarity")
    ax.set_title(title)
    ax.set_ylim(-0.05, 1.05)
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def configuration_name(shift: int, window: int, aggregation: str) -> str:
    shift_label = f"plus{shift}" if shift > 0 else f"minus{abs(shift)}" if shift < 0 else "zero"
    return f"shift_{shift_label}min-window_{window}min-{aggregation}"


def init_configuration_worker(
    items: pd.DataFrame,
    traces: np.ndarray,
    nearest_right: np.ndarray,
    nearest_semantic: np.ndarray,
    random_right: np.ndarray,
    random_semantic: np.ndarray,
    channel_indices: list[int],
    channel_names: list[str],
    output_dir: Path,
    save_pair_csv: bool,
) -> None:
    global WORKER_ITEMS, WORKER_TRACES
    global WORKER_NEAREST_RIGHT, WORKER_NEAREST_SEMANTIC
    global WORKER_RANDOM_RIGHT, WORKER_RANDOM_SEMANTIC
    global WORKER_CHANNEL_INDICES, WORKER_CHANNEL_NAMES
    global WORKER_OUTPUT_DIR, WORKER_SAVE_PAIR_CSV
    WORKER_ITEMS = items
    WORKER_TRACES = traces
    WORKER_NEAREST_RIGHT = nearest_right
    WORKER_NEAREST_SEMANTIC = nearest_semantic
    WORKER_RANDOM_RIGHT = random_right
    WORKER_RANDOM_SEMANTIC = random_semantic
    WORKER_CHANNEL_INDICES = channel_indices
    WORKER_CHANNEL_NAMES = channel_names
    WORKER_OUTPUT_DIR = output_dir
    WORKER_SAVE_PAIR_CSV = save_pair_csv


def evaluate_configuration(config: tuple[int, int, str]) -> dict[str, object]:
    if any(
        value is None
        for value in (
            WORKER_ITEMS,
            WORKER_TRACES,
            WORKER_NEAREST_RIGHT,
            WORKER_NEAREST_SEMANTIC,
            WORKER_RANDOM_RIGHT,
            WORKER_RANDOM_SEMANTIC,
            WORKER_CHANNEL_INDICES,
            WORKER_CHANNEL_NAMES,
            WORKER_OUTPUT_DIR,
        )
    ):
        raise RuntimeError("configuration worker has not been initialized")

    shift, window, aggregation = config
    name = configuration_name(shift, window, aggregation)
    LOGGER.info(
        "worker %d starting %s: shift=%+d min, window=%d min, aggregation=%s",
        multiprocessing.current_process().pid,
        name,
        shift,
        window,
        aggregation,
    )
    vectors = shift_and_resample(
        WORKER_TRACES,
        shift,
        window,
        aggregation,
        WORKER_CHANNEL_INDICES,
    )
    nearest_trace = paired_channel_cosine(vectors, WORKER_NEAREST_RIGHT)
    random_trace = paired_channel_cosine(vectors, WORKER_RANDOM_RIGHT)
    plot_scatter(
        WORKER_NEAREST_SEMANTIC,
        nearest_trace,
        WORKER_RANDOM_SEMANTIC,
        random_trace,
        title=(
            f"shift={shift:+d} min, window={window} min, "
            f"aggregation={aggregation}, channels={'+'.join(WORKER_CHANNEL_NAMES)}"
        ),
        output_path=WORKER_OUTPUT_DIR / f"{name}.png",
    )
    if WORKER_SAVE_PAIR_CSV:
        pair_csv_dir = WORKER_OUTPUT_DIR / "pair_csv"
        pair_csv_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "pair_type": np.repeat(["nearest", "random"], len(WORKER_ITEMS)),
                "left_disk_ID": np.tile(WORKER_ITEMS["disk_ID"].to_numpy(), 2),
                "right_disk_ID": np.concatenate(
                    [
                        WORKER_ITEMS.iloc[WORKER_NEAREST_RIGHT]["disk_ID"],
                        WORKER_ITEMS.iloc[WORKER_RANDOM_RIGHT]["disk_ID"],
                    ]
                ),
                "semantic_similarity": np.concatenate(
                    [WORKER_NEAREST_SEMANTIC, WORKER_RANDOM_SEMANTIC]
                ),
                "calibrated_semantic_similarity": np.concatenate(
                    [
                        calibrated_semantic_similarity(WORKER_NEAREST_SEMANTIC),
                        calibrated_semantic_similarity(WORKER_RANDOM_SEMANTIC),
                    ]
                ),
                "trace_similarity": np.concatenate([nearest_trace, random_trace]),
            }
        ).to_csv(pair_csv_dir / f"{name}.csv", index=False)
    LOGGER.info("worker %d completed %s", multiprocessing.current_process().pid, name)
    result = {
        "configuration": name,
        "shift_minutes": shift,
        "window_minutes": window,
        "aggregation": aggregation,
        "channels": "+".join(WORKER_CHANNEL_NAMES),
        "resampled_vector_length": vectors.shape[1],
    }
    result.update(
        trace_comparison_metrics(
            WORKER_NEAREST_SEMANTIC,
            nearest_trace,
            WORKER_RANDOM_SEMANTIC,
            random_trace,
        )
    )
    return result


def plot_window_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    """Plot nearest/random levels and discrimination metrics across windows."""
    shifts = sorted(summary["shift_minutes"].unique())
    aggregations = sorted(summary["aggregation"].unique())
    colors = plt.cm.coolwarm(np.linspace(0.05, 0.95, max(1, len(shifts))))
    color_by_shift = dict(zip(shifts, colors))
    marker_by_aggregation = {"mean": "o", "median": "s"}
    linestyle_by_aggregation = {"mean": "-", "median": "--"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    for ax, statistic in zip(axes, ("mean", "median")):
        for aggregation in aggregations:
            for shift in shifts:
                values = summary[
                    (summary["aggregation"] == aggregation)
                    & (summary["shift_minutes"] == shift)
                ].sort_values("window_minutes")
                style = {
                    "color": color_by_shift[shift],
                    "marker": marker_by_aggregation.get(aggregation, "o"),
                    "linewidth": 1.3,
                    "markersize": 4,
                }
                ax.plot(
                    values["window_minutes"],
                    values[f"nearest_trace_similarity_{statistic}"],
                    linestyle="-",
                    label=f"nearest | {aggregation} | shift {shift:+d}",
                    **style,
                )
                ax.plot(
                    values["window_minutes"],
                    values[f"random_trace_similarity_{statistic}"],
                    linestyle=":",
                    alpha=0.75,
                    label=f"random | {aggregation} | shift {shift:+d}",
                    **style,
                )
        ax.set_title(f"Trace similarity {statistic}")
        ax.set_xlabel("Resampling window (minutes)")
        ax.grid(linestyle="--", alpha=0.25)
    axes[0].set_ylabel("Centered cosine similarity")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    fig.savefig(output_dir / "trace_similarity_by_window.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    metric_specs = (
        ("nearest_random_mean_difference", "Nearest - random mean"),
        ("cohens_d", "Cohen's d"),
        ("probability_nearest_greater_than_random", "P(nearest > random)"),
        ("spearman_all_pairs", "Spearman: semantic vs trace"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    for ax, (column, title) in zip(axes.flat, metric_specs):
        for aggregation in aggregations:
            for shift in shifts:
                values = summary[
                    (summary["aggregation"] == aggregation)
                    & (summary["shift_minutes"] == shift)
                ].sort_values("window_minutes")
                ax.plot(
                    values["window_minutes"],
                    values[column],
                    color=color_by_shift[shift],
                    marker=marker_by_aggregation.get(aggregation, "o"),
                    linestyle=linestyle_by_aggregation.get(aggregation, "-"),
                    linewidth=1.4,
                    markersize=4,
                    label=f"{aggregation} | shift {shift:+d}",
                )
        if column == "probability_nearest_greater_than_random":
            ax.axhline(0.5, color="black", linewidth=0.9, alpha=0.5)
        elif column in {"nearest_random_mean_difference", "cohens_d", "spearman_all_pairs"}:
            ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.5)
        ax.set_title(title)
        ax.set_xlabel("Resampling window (minutes)")
        ax.grid(linestyle="--", alpha=0.25)
    handles, labels = axes.flat[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    fig.savefig(output_dir / "discrimination_metrics_by_window.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("stage 1/4: loading all aligned traces")
    items, traces = load_valid_items_and_traces()
    LOGGER.info("stage 2/4: embedding %d descriptions", len(items))
    embeddings, _ = embed_texts(
        items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )
    LOGGER.info("stage 3/4: building HNSW nearest pairs and random baseline pairs")
    nearest_right, nearest_semantic, random_right, random_semantic = build_pairs(
        embeddings, args.random_seed
    )

    configs = [
        (shift, window, aggregation)
        for shift in args.shift_minutes
        for window in args.window_minutes
        for aggregation in args.aggregations
    ]
    channel_indices = [TRACE_CHANNELS.index(channel) for channel in args.trace_channels]
    workers = max(1, min(args.workers, len(configs)))
    LOGGER.info(
        "stage 4/4: evaluating %d trace configurations on %d worker processes",
        len(configs),
        workers,
    )
    worker_args = (
        items,
        traces,
        nearest_right,
        nearest_semantic,
        random_right,
        random_semantic,
        channel_indices,
        args.trace_channels,
        args.output_dir,
        args.save_pair_csv,
    )
    if workers == 1:
        init_configuration_worker(*worker_args)
        summary_rows = [
            evaluate_configuration(config)
            for config in tqdm(configs, desc="Configurations", unit="config")
        ]
    else:
        # fork shares the large input arrays copy-on-write; each worker only
        # allocates the shifted/resampled data for its current configuration.
        context = multiprocessing.get_context("fork")
        with context.Pool(
            processes=workers,
            initializer=init_configuration_worker,
            initargs=worker_args,
        ) as pool:
            summary_rows = list(
                tqdm(
                    pool.imap_unordered(evaluate_configuration, configs, chunksize=1),
                    total=len(configs),
                    desc="Configurations completed",
                    unit="config",
                    mininterval=1.0,
                )
            )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["shift_minutes", "window_minutes", "aggregation"]
    )
    summary.to_csv(args.output_dir / "configuration_summary.csv", index=False)
    LOGGER.info("writing cross-window comparison plots")
    plot_window_summary(summary, args.output_dir)
    LOGGER.info("completed all configurations; results written to %s", args.output_dir)


if __name__ == "__main__":
    main()
