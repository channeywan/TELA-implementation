from __future__ import annotations

import argparse
import concurrent.futures
import logging
import multiprocessing
import random
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig
from data.loader import DiskDataLoader
from data.text_embadding import build_hnsw_index,  embed_texts, query_embedding_neighbors
from data.waveform_similarity import (
    calc_constrained_dtw_distance,
    calc_constrained_dtw_matrix,
    matrix_upper_values,
    normalize_traces,
)


LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "motivation" / "description_trace_cluster"
TRACE_LEN = 288 * 7
TRACE_CHANNELS = ("bandwidth", "IOPS")
SLOTS_PER_DAY = 288
DAY_LABELS = ("Tue.", "Wed.", "Thu.", "Fri.", "Sat.", "Sun.", "Mon.")
METRIC_COLUMNS = ["peak_bandwidth", "peak_IOPS", "avg_bandwidth", "avg_IOPS"]
PAIR_SCALAR_METRICS = (
    ("avg_IOPS_similarity", "avg_IOPS", "Average IOPS similarity"),
    ("avg_bandwidth_similarity", "avg_bandwidth", "Average bandwidth similarity"),
    ("peak_bandwidth_similarity", "peak_bandwidth", "Peak bandwidth similarity"),
    ("peak_IOPS_similarity", "peak_IOPS", "Peak IOPS similarity"),
)
PAIR_TRACE_METRICS = (
    ("dtw_IOPS_distance", "IOPS", "IOPS trace DTW distance"),
    ("dtw_bandwidth_distance", "bandwidth", "Bandwidth trace DTW distance"),
)
PAIR_PLOT_SPECS = (
    ("avg_IOPS_similarity", "Average IOPS similarity", "topk_avg_IOPS_similarity.png"),
    ("avg_bandwidth_similarity", "Average bandwidth similarity", "topk_avg_bandwidth_similarity.png"),
    ("peak_bandwidth_similarity", "Peak bandwidth similarity", "topk_peak_bandwidth_similarity.png"),
    ("peak_IOPS_similarity", "Peak IOPS similarity", "topk_peak_IOPS_similarity.png"),
    ("dtw_IOPS_distance", "IOPS trace DTW distance", "topk_dtw_IOPS_distance.png"),
    ("dtw_bandwidth_distance", "Bandwidth trace DTW distance", "topk_dtw_bandwidth_distance.png"),
)
METRIC_CV_PLOTS = (
    ("peak_bandwidth_cv", "Peak BW CV", "cluster_metric_peak_bandwidth_cv.png"),
    ("avg_bandwidth_cv", "Mean BW CV", "cluster_metric_avg_bandwidth_cv.png"),
    ("peak_IOPS_cv", "Peak IOPS CV", "cluster_metric_peak_IOPS_cv.png"),
    ("avg_IOPS_cv", "Mean IOPS CV", "cluster_metric_avg_IOPS_cv.png"),
)

plt.rcParams['font.family'] = ['serif']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

PAIR_WORKER_ITEMS: pd.DataFrame | None = None
PAIR_WORKER_METRIC_VALUES: dict[str, np.ndarray] | None = None
PAIR_WORKER_NORMALIZED_TRACES: dict[str, np.ndarray] | None = None
PAIR_WORKER_DTW_WINDOW: int | None = None


def init_pair_similarity_worker(
    items: pd.DataFrame,
    metric_values: dict[str, np.ndarray],
    normalized_traces: dict[str, np.ndarray],
    dtw_window: int,
) -> None:
    global PAIR_WORKER_ITEMS
    global PAIR_WORKER_METRIC_VALUES
    global PAIR_WORKER_NORMALIZED_TRACES
    global PAIR_WORKER_DTW_WINDOW
    PAIR_WORKER_ITEMS = items
    PAIR_WORKER_METRIC_VALUES = metric_values
    PAIR_WORKER_NORMALIZED_TRACES = normalized_traces
    PAIR_WORKER_DTW_WINDOW = dtw_window


def pair_similarity_worker(task: tuple[int, list[tuple[int, float]]]) -> dict[str, object]:
    if (
        PAIR_WORKER_ITEMS is None
        or PAIR_WORKER_METRIC_VALUES is None
        or PAIR_WORKER_NORMALIZED_TRACES is None
        or PAIR_WORKER_DTW_WINDOW is None
    ):
        raise RuntimeError("pair similarity worker was not initialized")
    source_idx, neighbors = task
    return pair_similarity_row(
        PAIR_WORKER_ITEMS,
        PAIR_WORKER_METRIC_VALUES,
        PAIR_WORKER_NORMALIZED_TRACES,
        source_idx,
        neighbors,
        PAIR_WORKER_DTW_WINDOW,
    )


class DisjointSet:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.rank[root_left] < self.rank[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        if self.rank[root_left] == self.rank[root_right]:
            self.rank[root_left] += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cluster disks by description embeddings and compare aligned weekly traces.",
    )
    parser.add_argument("--clusters", default=None, help="Comma-separated cluster indexes.")
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None, help="sentence-transformers device, e.g. cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--random-k", type=int, default=None, help="Random neighbors per item. Defaults to --top-k.")
    parser.add_argument("--pair-workers", type=int, default=32, help="Worker processes for pair similarity calculation.")
    parser.add_argument("--text-threshold", type=float, default=0.9)
    parser.add_argument("--min-cluster-size", type=int, default=3)
    parser.add_argument("--max-dtw-samples", type=int, default=600)
    parser.add_argument("--dtw-window", type=int, default=24)
    parser.add_argument("--max-detail-clusters", type=int, default=8)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def resolve_output_dir(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)
    if output_dir == DEFAULT_OUTPUT_DIR:
        return output_dir / f"threshold{args.text_threshold:g}-dtw-window{args.dtw_window:g}"
    return output_dir


def parse_clusters(raw_clusters: str | None) -> list[int]:
    if raw_clusters is None or raw_clusters.strip() == "":
        return list(DataConfig.CLUSTER_DIR_LIST)
    return [int(part.strip()) for part in raw_clusters.split(",") if part.strip()]


def aligned_trace_to_array(trace_df: pd.DataFrame, trace_len: int = DataConfig.TRACE_LEN) -> np.ndarray:
    if len(trace_df) < trace_len:
        raise ValueError(f"aligned trace length must be at least {trace_len}, got {len(trace_df)}")
    return trace_df.loc[:, TRACE_CHANNELS].iloc[:trace_len].to_numpy(dtype=np.float32)


def cluster_by_text_neighbors(
    labels: np.ndarray,
    distances: np.ndarray,
    text_threshold: float,
    min_cluster_size: int,
) -> list[list[int]]:
    dsu = DisjointSet(labels.shape[0])
    for source_idx, neighbor_row in enumerate(labels):
        for neighbor_idx, distance in zip(neighbor_row, distances[source_idx]):
            neighbor_idx = int(neighbor_idx)
            if neighbor_idx == source_idx:
                continue
            similarity = 1.0 - float(distance)
            if similarity >= text_threshold:
                dsu.union(source_idx, neighbor_idx)

    groups: dict[int, list[int]] = {}
    for idx in range(labels.shape[0]):
        groups.setdefault(dsu.find(idx), []).append(idx)
    clusters = [members for members in groups.values() if len(members) >= min_cluster_size]
    clusters.sort(key=len, reverse=True)
    return clusters


def upper_mean(values: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    return float(np.nanmean(values))


def trace_channel(traces: np.ndarray, channel_index: int) -> np.ndarray:
    traces = np.asarray(traces)
    if traces.ndim == 3:
        return traces[:, :, channel_index]
    return traces


def calculate_text_similarity(embeddings: np.ndarray, members: list[int]) -> tuple[float, float]:
    cluster_embeddings = embeddings[members]
    similarity_matrix = np.matmul(cluster_embeddings, cluster_embeddings.T)
    values = matrix_upper_values(similarity_matrix)
    if len(values) == 0:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.min(values))


def metric_summary(cluster_items: pd.DataFrame) -> dict[str, float]:
    summary = {}
    for column in METRIC_COLUMNS:
        values = pd.to_numeric(cluster_items[column], errors="coerce")
        mean = float(values.mean())
        std = float(values.std(ddof=0))
        summary[f"{column}_mean"] = mean
        summary[f"{column}_std"] = std
        summary[f"{column}_cv"] = float(std / mean) if mean else float("nan")
    return summary


def average_or_nan(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def scalar_similarity(left: float, right: float, eps: float = 1e-8) -> float:
    if not np.isfinite(left) or not np.isfinite(right):
        return float("nan")
    denominator = max(abs(left), abs(right))
    if denominator < eps:
        return 1.0
    return max(0.0, 1.0 - abs(left - right) / denominator)


def dtw_similarity(distance: float) -> float:
    if not np.isfinite(distance):
        return float("nan")
    return 1.0 / (1.0 + max(0.0, distance))


def build_pair_similarity_inputs(
    items: pd.DataFrame,
    traces: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    metric_values = {
        source_column: pd.to_numeric(items[source_column], errors="coerce").to_numpy(dtype=np.float64)
        for _, source_column, _ in PAIR_SCALAR_METRICS
    }
    normalized_traces = {
        channel_name: normalize_traces(trace_channel(traces, channel_index))
        for channel_index, channel_name in enumerate(TRACE_CHANNELS)
    }
    return metric_values, normalized_traces


def pair_similarity_row(
    items: pd.DataFrame,
    metric_values: dict[str, np.ndarray],
    normalized_traces: dict[str, np.ndarray],
    source_idx: int,
    neighbors: list[tuple[int, float]],
    dtw_window: int,
) -> dict[str, object]:
    pair_values = {column: [] for column, _, _ in PAIR_SCALAR_METRICS}
    pair_values.update({column: [] for column, _, _ in PAIR_TRACE_METRICS})
    semantic_similarities = []

    for neighbor_idx, semantic_similarity in neighbors:
        neighbor_idx = int(neighbor_idx)
        semantic_similarity = float(semantic_similarity)
        if (
            neighbor_idx == source_idx
            or neighbor_idx < 0
            or neighbor_idx >= len(items)
            or not np.isfinite(semantic_similarity)
        ):
            continue

        semantic_similarities.append(semantic_similarity)
        for output_column, source_column, _ in PAIR_SCALAR_METRICS:
            similarity = scalar_similarity(
                metric_values[source_column][source_idx],
                metric_values[source_column][neighbor_idx],
            )
            if np.isfinite(similarity):
                pair_values[output_column].append(similarity)

        for output_column, channel_name, _ in PAIR_TRACE_METRICS:
            distance = calc_constrained_dtw_distance(
                normalized_traces[channel_name][source_idx],
                normalized_traces[channel_name][neighbor_idx],
                window_size=dtw_window,
            )
            pair_values[output_column].append(distance)

    row = {
        "item_index": source_idx,
        "disk_ID": items.iloc[source_idx]["disk_ID"],
        "cluster_index": items.iloc[source_idx]["cluster_index"],
        "description": items.iloc[source_idx]["description"],
        "neighbor_count": len(semantic_similarities),
        "mean_text_similarity": average_or_nan(semantic_similarities),
    }
    for output_column in pair_values:
        row[output_column] = average_or_nan(pair_values[output_column])
    return row


def run_pair_similarity_tasks(
    items: pd.DataFrame,
    metric_values: dict[str, np.ndarray],
    normalized_traces: dict[str, np.ndarray],
    tasks,
    total: int,
    dtw_window: int,
    pair_workers: int,
    desc: str,
) -> list[dict[str, object]]:
    if pair_workers < 1:
        raise ValueError(f"pair_workers must be at least 1, got {pair_workers}")

    if pair_workers == 1:
        return [
            pair_similarity_row(items, metric_values, normalized_traces, source_idx, neighbors, dtw_window)
            for source_idx, neighbors in tqdm(tasks, total=total, desc=desc)
        ]

    worker_count = min(pair_workers, max(1, total))
    chunksize = max(1, total // (worker_count * 8))
    context_name = "fork" if sys.platform != "win32" else None
    mp_context = multiprocessing.get_context(context_name) if context_name else multiprocessing.get_context()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=mp_context,
        initializer=init_pair_similarity_worker,
        initargs=(items, metric_values, normalized_traces, dtw_window),
    ) as executor:
        return list(
            tqdm(
                executor.map(pair_similarity_worker, tasks, chunksize=chunksize),
                total=total,
                desc=desc,
            )
        )


def topk_pair_similarity_summary(
    items: pd.DataFrame,
    traces: np.ndarray,
    labels: np.ndarray,
    distances: np.ndarray,
    text_threshold: float,
    dtw_window: int,
    pair_workers: int = 1,
) -> pd.DataFrame:
    metric_values, normalized_traces = build_pair_similarity_inputs(items, traces)

    def tasks():
        item_count = len(items)
        for source_idx, neighbor_row in enumerate(labels):
            neighbors = []
            for neighbor_idx, distance in zip(neighbor_row, distances[source_idx]):
                neighbor_idx = int(neighbor_idx)
                if neighbor_idx == source_idx or neighbor_idx < 0 or neighbor_idx >= item_count:
                    continue
                semantic_similarity = 1.0 - float(distance)
                if semantic_similarity < text_threshold:
                    continue
                neighbors.append((neighbor_idx, semantic_similarity))
            yield source_idx, neighbors

    rows = run_pair_similarity_tasks(
        items,
        metric_values,
        normalized_traces,
        tasks(),
        total=len(labels),
        dtw_window=dtw_window,
        pair_workers=pair_workers,
        desc="Top-k pair similarity",
    )
    return pd.DataFrame(rows)


def random_pair_similarity_summary(
    items: pd.DataFrame,
    traces: np.ndarray,
    embeddings: np.ndarray,
    sample_k: int,
    dtw_window: int,
    rng: random.Random,
    pair_workers: int = 1,
) -> pd.DataFrame:
    if sample_k < 0:
        raise ValueError(f"sample_k must be non-negative, got {sample_k}")

    embeddings = np.asarray(embeddings, dtype=np.float32)
    if len(embeddings) != len(items):
        raise ValueError(f"embeddings length {len(embeddings)} does not match items length {len(items)}")

    metric_values, normalized_traces = build_pair_similarity_inputs(items, traces)
    item_count = len(items)

    def tasks():
        for source_idx in range(item_count):
            sample_size = min(sample_k, max(0, item_count - 1))
            sampled_positions = rng.sample(range(item_count - 1), sample_size) if sample_size else []
            neighbor_indices = [
                sampled_idx if sampled_idx < source_idx else sampled_idx + 1
                for sampled_idx in sampled_positions
            ]
            neighbors = [
                (neighbor_idx, float(np.dot(embeddings[source_idx], embeddings[neighbor_idx])))
                for neighbor_idx in neighbor_indices
            ]
            yield source_idx, neighbors

    rows = run_pair_similarity_tasks(
        items,
        metric_values,
        normalized_traces,
        tasks(),
        total=item_count,
        dtw_window=dtw_window,
        pair_workers=pair_workers,
        desc="Random pair similarity",
    )
    return pd.DataFrame(rows)


def plot_pair_similarity_summary(
    summary: pd.DataFrame,
    output_dir: Path,
    output_filename,
    empty_message: str,
    x_label: str,
    title_prefix: str,
) -> None:
    if summary.empty:
        LOGGER.warning(empty_message)
        return

    for column, y_label, filename in PAIR_PLOT_SPECS:
        values = summary[column].replace([np.inf, -np.inf], np.nan)
        valid = values.notna() & summary["mean_text_similarity"].notna()
        if not valid.any():
            LOGGER.warning("no valid values for %s", column)
            continue

        plot_summary = summary[valid]
        sizes = 1 + 0.5 * np.sqrt(plot_summary["neighbor_count"].astype(float).clip(lower=1))
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.scatter(
            plot_summary["mean_text_similarity"],
            values[valid],
            s=sizes,
            c="#eb6262",
            alpha=0.3,
            linewidths=0,
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f"{title_prefix} vs {y_label}")
        if column.endswith("_similarity"):
            ax.set_ylim(0, 1)
        elif column.endswith("_distance"):
            ax.set_ylim(0, 70)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_dir / output_filename(filename), dpi=180)
        plt.close(fig)


def plot_topk_pair_similarity(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_pair_similarity_summary(
        summary,
        output_dir,
        output_filename=lambda filename: filename,
        empty_message="no top-k pair summary to visualize",
        x_label="Mean semantic similarity to filtered top-k neighbors",
        title_prefix="Top-k semantic neighbors",
    )


def plot_random_pair_similarity(summary: pd.DataFrame, output_dir: Path) -> None:
    plot_pair_similarity_summary(
        summary,
        output_dir,
        output_filename=lambda filename: filename.replace("topk_", "random_", 1),
        empty_message="no random pair summary to visualize",
        x_label="Mean semantic similarity to random neighbors",
        title_prefix="Random neighbors",
    )


def sample_members(members: list[int], max_samples: int, rng: random.Random) -> list[int]:
    if len(members) <= max_samples:
        return list(members)
    return sorted(rng.sample(members, max_samples))


def cluster_trace_summary(
    traces: np.ndarray,
    members: list[int],
    max_dtw_samples: int,
    dtw_window: int,
    rng: random.Random,
) -> tuple[dict[str, float], list[int], dict[str, np.ndarray]]:
    sampled_members = sample_members(members, max_dtw_samples, rng)
    summary = {
        "trace_sample_size": len(sampled_members),
    }
    dtw_matrices: dict[str, np.ndarray] = {}

    for channel_index, channel_name in enumerate(TRACE_CHANNELS):
        sampled_traces = trace_channel(traces[sampled_members], channel_index)
        prefix = f"trace_{channel_name}"
        dtw_matrix = calc_constrained_dtw_matrix(
            sampled_traces,
            window_size=dtw_window,
            normalize=True,
        )
        dtw_values = matrix_upper_values(dtw_matrix)
        summary[f"{prefix}_dtw_mean"] = upper_mean(dtw_values)
        summary[f"{prefix}_dtw_median"] = float(np.nanmedian(dtw_values)) if len(dtw_values) else float("nan")
        summary[f"{prefix}_dtw_max"] = float(np.nanmax(dtw_values)) if len(dtw_values) else float("nan")
        dtw_matrices[channel_name] = dtw_matrix

    return summary, sampled_members, dtw_matrices


def short_description(text: object, limit: int = 120) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def make_cluster_record(
    cluster_id: int,
    members: list[int],
    items: pd.DataFrame,
    embeddings: np.ndarray,
    traces: np.ndarray,
    args,
    rng: random.Random,
) -> tuple[dict[str, object], dict[str, object]]:
    cluster_items = items.iloc[members]
    text_mean, text_min = calculate_text_similarity(embeddings, members)
    trace_stats, sampled_members, dtw_matrices = cluster_trace_summary(
        traces,
        members,
        args.max_dtw_samples,
        args.dtw_window,
        rng,
    )

    record: dict[str, object] = {
        "cluster_id": cluster_id,
        "size": len(members),
        "text_similarity_mean": text_mean,
        "text_similarity_min": text_min,
    }
    record.update(metric_summary(cluster_items))
    record.update(trace_stats)

    detail = {
        "cluster_id": cluster_id,
        "members": members,
        "sampled_members": sampled_members,
        "dtw_matrices": dtw_matrices,
    }
    return record, detail


def sample_random_clusters(cluster_sizes: list[int], item_count: int, rng: random.Random) -> list[list[int]]:
    total_size = sum(cluster_sizes)
    if total_size > item_count:
        raise ValueError(f"random cluster sample size {total_size} exceeds item count {item_count}")

    sampled_items = rng.sample(range(item_count), total_size)
    clusters = []
    start = 0
    for size in cluster_sizes:
        clusters.append(sorted(sampled_items[start:start + size]))
        start += size
    return clusters


def make_random_cluster_summary(
    cluster_sizes: list[int],
    items: pd.DataFrame,
    embeddings: np.ndarray,
    traces: np.ndarray,
    args,
    rng: random.Random,
) -> pd.DataFrame:
    random_clusters = sample_random_clusters(cluster_sizes, len(items), rng)
    records = []
    for cluster_id, members in enumerate(random_clusters):
        record, _ = make_cluster_record(
            cluster_id,
            members,
            items,
            embeddings,
            traces,
            args,
            rng,
        )
        records.append(record)
    return pd.DataFrame(records)



def plot_overview(
    summary: pd.DataFrame,
    output_path: Path,
    channel_name: str,
    random_summary: pd.DataFrame | None = None,
) -> None:
    if summary.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 7))
    dtw_col = f"trace_{channel_name}_dtw_mean"
    y_label = f"{channel_name} DTW distance mean"
    if random_summary is not None and not random_summary.empty:
        random_values = random_summary[dtw_col].replace([np.inf, -np.inf], np.nan)
        random_valid = random_values.notna() & random_summary["text_similarity_mean"].notna()
        if random_valid.any():
            random_plot = random_summary[random_valid]
            random_sizes = 30 + 12 * np.sqrt(random_plot["size"].astype(float))
            ax.scatter(
                random_plot["text_similarity_mean"],
                random_values[random_valid],
                s=random_sizes,
                color="#e45756",
                alpha=0.48,
                edgecolors="black",
                linewidths=0.25,
                label="Random size-matched clusters",
            )
    sizes = 30 + 12 * np.sqrt(summary["size"].astype(float))
    ax.scatter(
        summary["text_similarity_mean"],
        summary[dtw_col],
        s=sizes,
        color="#4c78a8",
        alpha=0.78,
        edgecolors="black",
        linewidths=0.35,
        label="HNSW description clusters",
    )
    ax.set_xlabel("Text similarity mean")
    ax.set_ylabel(y_label)
    ax.set_title(f"Description clusters: text vs {channel_name} trace/metric consistency")
    ax.grid(alpha=0.25)
    ax.legend()
    for _, row in summary.nlargest(min(8, len(summary)), "size").iterrows():
        ax.annotate(
            str(int(row["cluster_id"])),
            (row["text_similarity_mean"], row[dtw_col]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_metric_cv_overview(
    summary: pd.DataFrame,
    output_path: Path,
    cv_col: str,
    y_label: str,
    random_summary: pd.DataFrame | None = None,
) -> None:
    if summary.empty:
        return
    values = summary[cv_col].replace([np.inf, -np.inf], np.nan)
    valid = values.notna() & summary["text_similarity_mean"].notna()
    if not valid.any():
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    if random_summary is not None and not random_summary.empty:
        random_values = random_summary[cv_col].replace([np.inf, -np.inf], np.nan)
        random_valid = random_values.notna() & random_summary["text_similarity_mean"].notna()
        if random_valid.any():
            random_plot = random_summary[random_valid]
            random_sizes = 30 + 12 * np.sqrt(random_plot["size"].astype(float))
            ax.scatter(
                random_plot["text_similarity_mean"],
                random_values[random_valid],
                s=random_sizes,
                color="#54a24b",
                alpha=0.48,
                edgecolors="black",
                linewidths=0.25,
                label="Random size-matched clusters",
            )
    plot_summary = summary[valid]
    sizes = 30 + 12 * np.sqrt(plot_summary["size"].astype(float))
    ax.scatter(
        plot_summary["text_similarity_mean"],
        values[valid],
        s=sizes,
        color="#f58518",
        alpha=0.78,
        edgecolors="black",
        linewidths=0.35,
        label="HNSW description clusters",
    )
    ax.set_xlabel("Text similarity mean")
    ax.set_ylabel(y_label)
    ax.set_title(f"Description clusters: text similarity vs {y_label}")
    ax.grid(alpha=0.25)
    ax.legend()
    for _, row in plot_summary.nlargest(min(8, len(plot_summary)), "size").iterrows():
        ax.annotate(
            str(int(row["cluster_id"])),
            (row["text_similarity_mean"], row[cv_col]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_trace_overlay(
    cluster_items: pd.DataFrame,
    cluster_traces: np.ndarray,
    title: str,
    output_path: Path,
    channel_index: int,
    channel_name: str,
    max_lines: int = 24,
) -> None:
    normalized = normalize_traces(trace_channel(cluster_traces, channel_index))
    if len(normalized) > max_lines:
        normalized = normalized[:max_lines]
    x = np.arange(normalized.shape[1])
    mean_trace = normalized.mean(axis=0)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 7),
        gridspec_kw={"height_ratios": [3.0, 1.0]},
    )
    ax = axes[0]
    for trace in normalized:
        ax.plot(x, trace, color="#4c78a8", alpha=0.18, linewidth=0.8)
    ax.plot(x, mean_trace, color="#d62728", linewidth=1.8, label="mean")
    day_ticks = np.arange(len(DAY_LABELS)) * SLOTS_PER_DAY
    ax.set_xticks(day_ticks)
    ax.set_xticklabels(DAY_LABELS)
    ax.set_xlim(0, normalized.shape[1] - 1)
    for day_start in day_ticks[1:]:
        ax.axvline(day_start, color="#666666", alpha=0.22, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Day of aligned week")
    ax.set_ylabel(f"Normalized {channel_name}")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

    # text_ax = axes[1]
    # text_ax.axis("off")
    # descriptions = [
    #     short_description(text, 150)
    #     for text in cluster_items["description"].head(4).tolist()
    # ]
    # metric_text = ", ".join(
    #     f"{column} cv={cluster_items[column].std(ddof=0) / cluster_items[column].mean():.3g}"
    #     for column in METRIC_COLUMNS
    #     if cluster_items[column].mean()
    # )
    # text_ax.text(
    #     0.0,
    #     0.95,
    #     "Samples:\n" + "\n".join(f"- {desc}" for desc in descriptions) + f"\n\n{metric_text}",
    #     va="top",
    #     ha="left",
    #     fontsize=9,
    #     wrap=True,
    # )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_similarity_heatmap(
    text_matrix: np.ndarray,
    trace_matrix: np.ndarray,
    title: str,
    output_path: Path,
    trace_vmax: float | None = None,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    im0 = axes[0].imshow(text_matrix, vmin=0, vmax=1, cmap="magma")
    axes[0].set_title("Text cosine similarity")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(trace_matrix, vmin=0, vmax=trace_vmax, cmap="viridis")
    axes[1].set_title("Trace distance")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("sample")
        ax.set_ylabel("sample")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def max_trace_matrix_value(details: list[dict[str, object]]) -> float | None:
    max_values = []
    for detail in details:
        for matrix in detail["dtw_matrices"].values():
            values = np.asarray(matrix)
            finite_values = values[np.isfinite(values)]
            if finite_values.size:
                max_values.append(float(np.max(finite_values)))
    if not max_values:
        return None
    max_value = max(max_values)
    return max_value if max_value > 0 else None


def write_visualizations(
    summary: pd.DataFrame,
    details: list[dict[str, object]],
    items: pd.DataFrame,
    embeddings: np.ndarray,
    traces: np.ndarray,
    output_dir: Path,
    max_detail_clusters: int,
    random_summary: pd.DataFrame | None = None,
) -> None:
    if summary.empty:
        LOGGER.warning("no clusters to visualize")
        return

    for cv_col, y_label, filename in METRIC_CV_PLOTS:
        plot_metric_cv_overview(summary, output_dir / filename, cv_col, y_label, random_summary)

    detail_by_id = {int(detail["cluster_id"]): detail for detail in details}
    trace_matrix_vmax = max_trace_matrix_value(details)
    for channel_index, channel_name in enumerate(TRACE_CHANNELS):
        try:
            plot_overview(summary, output_dir / f"cluster_overview_{channel_name}.png", channel_name, random_summary)
        except ImportError as exc:
            LOGGER.warning("%s", exc)
            return

        counter_dir = output_dir / "counterexamples" / channel_name
        consistent_dir = output_dir / "consistent" / channel_name
        counter_dir.mkdir(parents=True, exist_ok=True)
        consistent_dir.mkdir(parents=True, exist_ok=True)

        dtw_col = f"trace_{channel_name}_dtw_mean"
        counter_ids = summary.sort_values(
            ["text_similarity_mean", dtw_col],
            ascending=[False, False],
        )["cluster_id"].head(max_detail_clusters)
        consistent_ids = summary.sort_values(
            ["text_similarity_mean", dtw_col],
            ascending=[False, True],
        )["cluster_id"].head(max_detail_clusters)

        render_sets = [(counter_ids, counter_dir, "counterexample"), (consistent_ids, consistent_dir, "consistent")]
        for cluster_ids, target_dir, label in render_sets:
            for cluster_id in cluster_ids:
                detail = detail_by_id[int(cluster_id)]
                members = detail["members"]
                sampled_members = detail["sampled_members"]
                cluster_items = items.iloc[members]
                cluster_traces = traces[members]
                title = f"{label} {channel_name} cluster {int(cluster_id)} size={len(members)}"
                plot_trace_overlay(
                    cluster_items,
                    cluster_traces,
                    title,
                    target_dir / f"cluster_{int(cluster_id):04d}_overlay.png",
                    channel_index,
                    channel_name,
                )

                text_matrix = np.matmul(embeddings[sampled_members], embeddings[sampled_members].T)
                dtw_matrices = detail["dtw_matrices"]
                trace_matrix = dtw_matrices[channel_name]
                plot_similarity_heatmap(
                    text_matrix,
                    trace_matrix,
                    title,
                    target_dir / f"cluster_{int(cluster_id):04d}_heatmap.png",
                    trace_matrix_vmax,
                )


def write_pair_examples(
    summary: pd.DataFrame,
    details: list[dict[str, object]],
    items: pd.DataFrame,
    output_path: Path,
) -> None:
    if summary.empty:
        pd.DataFrame().to_csv(output_path, index=False)
        return
    rows = []
    summary_by_id = summary.set_index("cluster_id").to_dict("index")
    for detail in details:
        cluster_id = int(detail["cluster_id"])
        sampled_members = list(detail["sampled_members"])
        if len(sampled_members) < 2:
            continue
        dtw_matrices = detail["dtw_matrices"]
        for channel_name in TRACE_CHANNELS:
            matrix = dtw_matrices[channel_name]
            values = np.asarray(matrix)
            rows_idx, cols_idx = np.triu_indices(values.shape[0], k=1)
            if len(rows_idx) == 0:
                continue
            worst_pos = int(np.nanargmax(values[rows_idx, cols_idx]))
            left = sampled_members[int(rows_idx[worst_pos])]
            right = sampled_members[int(cols_idx[worst_pos])]
            left_item = items.iloc[left]
            right_item = items.iloc[right]
            row = {
                "cluster_id": cluster_id,
                "channel": channel_name,
                "pair_score": float(values[rows_idx[worst_pos], cols_idx[worst_pos]]),
                "left_disk_ID": left_item["disk_ID"],
                "right_disk_ID": right_item["disk_ID"],
                "left_description": short_description(left_item["description"], 220),
                "right_description": short_description(right_item["description"], 220),
            }
            row.update({f"cluster_{k}": v for k, v in summary_by_id[cluster_id].items()})
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def write_disk_assignments(
    text_clusters: list[list[int]],
    items: pd.DataFrame,
    output_path: Path,
) -> None:
    rows = []
    for cluster_id, members in enumerate(text_clusters):
        cluster_items = items.iloc[members]
        for _, row in cluster_items.iterrows():
            rows.append(
                {
                    "cluster_id": cluster_id,
                    "disk_ID": row["disk_ID"],
                    "cluster_index": row["cluster_index"],
                    "description": row["description"],
                    **{column: row[column] for column in METRIC_COLUMNS},
                }
            )
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    rng = random.Random(args.random_seed)
    np.random.seed(args.random_seed)

    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    clusters = parse_clusters(args.clusters)
    loader = DiskDataLoader()
    raw_items, disks_trace = loader.load_items_and_aligned_trace(clusters)
    aligned_rows = []
    aligned_traces = []
    missing_trace = 0
    invalid_trace = 0
    for _, row in raw_items.iterrows():
        cluster_index = int(row["cluster_index"])
        disk_id = row["disk_ID"]
        trace_df = disks_trace.get(cluster_index, {}).get(disk_id)
        if trace_df is None:
            missing_trace += 1
            continue
        try:
            aligned_trace = aligned_trace_to_array(trace_df)
        except Exception as exc:
            LOGGER.debug("failed to load aligned trace for disk %s: %s", disk_id, exc)
            invalid_trace += 1
            continue
        aligned_rows.append(row)
        aligned_traces.append(aligned_trace)

    items = pd.DataFrame(aligned_rows).reset_index(drop=True)
    traces = np.stack(aligned_traces) if aligned_traces else np.empty((0, TRACE_LEN, len(TRACE_CHANNELS)), dtype=np.float32)
    LOGGER.info(
        "loaded %s aligned disks, skipped %s missing traces and %s invalid traces",
        len(items),
        missing_trace,
        invalid_trace,
    )
    if items.empty:
        raise RuntimeError("No valid disks with aligned traces were loaded.")

    LOGGER.info("embedding %s descriptions with device=%s", len(items), args.device)
    embeddings, _ = embed_texts(
        items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )
    index = build_hnsw_index(embeddings)
    labels, distances = query_embedding_neighbors(index, embeddings, top_k=args.top_k)

    summary = topk_pair_similarity_summary(
        items,
        traces,
        labels,
        distances,
        text_threshold=args.text_threshold,
        dtw_window=args.dtw_window,
        pair_workers=args.pair_workers,
    )
    summary_path = output_dir / "topk_item_similarity_summary.csv"
    summary.to_csv(summary_path, index=False)
    plot_topk_pair_similarity(summary, output_dir)

    random_k = args.top_k if args.random_k is None else args.random_k
    random_summary = random_pair_similarity_summary(
        items,
        traces,
        embeddings,
        sample_k=random_k,
        dtw_window=args.dtw_window,
        rng=rng,
        pair_workers=args.pair_workers,
    )
    random_summary_path = output_dir / "random_item_similarity_summary.csv"
    random_summary.to_csv(random_summary_path, index=False)
    plot_random_pair_similarity(random_summary, output_dir)
    LOGGER.info("wrote results to %s", output_dir)


if __name__ == "__main__":
    main()
