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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig
from data.loader import DiskDataLoader
from data.text_embadding import build_hnsw_index, embed_texts
from data.waveform_similarity import calc_constrained_dtw_distance, normalize_traces


LOGGER = logging.getLogger(__name__)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "motivation" / "topk_trace_similarity"
TRACE_CHANNELS = ("bandwidth", "IOPS")
WORKER_TRACES: np.ndarray | None = None
WORKER_DTW_WINDOW: int | None = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Load all disks, find the semantic nearest other disk for each disk, "
            "and compare semantic similarity with trace similarity."
        )
    )
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None, help="sentence-transformers device, e.g. cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dtw-window", type=int, default=24)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(32, multiprocessing.cpu_count())),
        help="DTW worker processes. Defaults to min(32, available CPU cores).",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def resolve_output_dir(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir)
    if output_dir == DEFAULT_OUTPUT_DIR:
        return output_dir / f"dtw-window{args.dtw_window:g}"
    return output_dir


def aligned_trace_to_array(trace_df: pd.DataFrame, trace_len: int = DataConfig.TRACE_LEN) -> np.ndarray:
    if len(trace_df) < trace_len:
        raise ValueError(f"aligned trace length must be at least {trace_len}, got {len(trace_df)}")
    return trace_df.loc[:, TRACE_CHANNELS].iloc[:trace_len].to_numpy(dtype=np.float32)


def dtw_similarity(distance: float) -> float:
    if not np.isfinite(distance):
        return float("nan")
    return 1.0 / (1.0 + max(0.0, distance))


def trace_similarity(left_trace: np.ndarray, right_trace: np.ndarray, dtw_window: int) -> float:
    left_trace = normalize_traces(left_trace)
    right_trace = normalize_traces(right_trace)
    similarities: list[float] = []
    for channel_index in range(left_trace.shape[1]):
        distance = calc_constrained_dtw_distance(
            left_trace[:, channel_index],
            right_trace[:, channel_index],
            window_size=dtw_window,
        )
        similarities.append(dtw_similarity(distance))
    return float(np.nanmean(similarities)) if similarities else float("nan")


def init_dtw_worker(traces: np.ndarray, dtw_window: int) -> None:
    global WORKER_TRACES, WORKER_DTW_WINDOW
    WORKER_TRACES = traces
    WORKER_DTW_WINDOW = dtw_window


def dtw_pair_worker(pair: tuple[int, int]) -> float:
    if WORKER_TRACES is None or WORKER_DTW_WINDOW is None:
        raise RuntimeError("DTW worker has not been initialized")
    left_idx, right_idx = pair
    similarities = []
    for channel_index in range(len(TRACE_CHANNELS)):
        distance = calc_constrained_dtw_distance(
            WORKER_TRACES[left_idx, :, channel_index],
            WORKER_TRACES[right_idx, :, channel_index],
            window_size=WORKER_DTW_WINDOW,
        )
        similarities.append(dtw_similarity(distance))
    # return float(np.mean(similarities))
    return float(similarities[0])


def calculate_pair_trace_similarities(
    traces: np.ndarray,
    pairs: list[tuple[int, int]],
    dtw_window: int,
    workers: int,
) -> np.ndarray:
    LOGGER.info(
        "normalizing %d aligned traces before DTW calculation",
        len(traces),
    )
    normalized_traces = np.empty_like(traces, dtype=np.float32)
    for channel_index, channel_name in enumerate(TRACE_CHANNELS):
        LOGGER.info("normalizing %s traces", channel_name)
        normalized_traces[:, :, channel_index] = normalize_traces(
            traces[:, :, channel_index]
        )

    workers = max(1, min(int(workers), len(pairs)))
    LOGGER.info(
        "starting %d DTW pair calculations on %d worker processes",
        len(pairs),
        workers,
    )
    if workers == 1:
        init_dtw_worker(normalized_traces, dtw_window)
        values = [
            dtw_pair_worker(pair)
            for pair in tqdm(
                pairs,
                total=len(pairs),
                desc="DTW pairs completed",
                unit="pair",
                mininterval=1.0,
            )
        ]
    else:
        # Linux fork keeps the large normalized trace array copy-on-write shared.
        context = multiprocessing.get_context("fork")
        with context.Pool(
            processes=workers,
            initializer=init_dtw_worker,
            initargs=(normalized_traces, dtw_window),
        ) as pool:
            values = list(
                tqdm(
                    pool.imap(dtw_pair_worker, pairs, chunksize=16),
                    total=len(pairs),
                    desc="DTW pairs completed",
                    unit="pair",
                    mininterval=1.0,
                )
            )
    LOGGER.info("completed all %d DTW pair calculations", len(pairs))
    return np.asarray(values, dtype=np.float32)


def load_valid_items_and_traces() -> tuple[pd.DataFrame, np.ndarray]:
    loader = DiskDataLoader()
    raw_items, disks_trace = loader.load_items_and_aligned_trace(DataConfig.CLUSTER_DIR_LIST)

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
    traces = np.stack(aligned_traces) if aligned_traces else np.empty((0, DataConfig.TRACE_LEN, len(TRACE_CHANNELS)), dtype=np.float32)
    LOGGER.info(
        "loaded %s aligned disks, skipped %s missing traces and %s invalid traces",
        len(items),
        missing_trace,
        invalid_trace,
    )
    if items.empty:
        raise RuntimeError("No valid items with aligned traces were loaded.")
    return items, traces


def nearest_other_neighbor_indices(labels: np.ndarray) -> np.ndarray:
    if labels.ndim != 2 or labels.shape[1] < 2:
        raise ValueError(f"labels must be 2-D with at least two neighbors, got shape={labels.shape}")

    neighbor_indices = []
    for source_idx, neighbor_row in enumerate(labels):
        selected = None
        for neighbor_idx in neighbor_row:
            neighbor_idx = int(neighbor_idx)
            if neighbor_idx != source_idx:
                selected = neighbor_idx
                break
        if selected is None:
            raise RuntimeError(f"no non-self neighbor found for item index {source_idx}")
        neighbor_indices.append(selected)
    return np.asarray(neighbor_indices, dtype=int)


def build_topk_pairs(
    items: pd.DataFrame,
    embeddings: np.ndarray,
) -> pd.DataFrame:
    index = build_hnsw_index(embeddings, space="cosine")
    labels, distances = index.knn_query(np.asarray(embeddings, dtype=np.float32), k=min(2, len(items)))
    nearest_indices = nearest_other_neighbor_indices(labels)

    rows = []
    for source_idx, neighbor_idx in enumerate(nearest_indices):
        neighbor_positions = np.flatnonzero(labels[source_idx] == neighbor_idx)
        if len(neighbor_positions) == 0:
            raise RuntimeError(f"neighbor {neighbor_idx} not found in query result for item {source_idx}")
        semantic_similarity = 1.0 - float(distances[source_idx][neighbor_positions[0]])
        rows.append(
            {
                "pair_type": "hnsw_top1",
                "source_idx": source_idx,
                "neighbor_idx": int(neighbor_idx),
                "source_disk_ID": items.iloc[source_idx]["disk_ID"],
                "neighbor_disk_ID": items.iloc[neighbor_idx]["disk_ID"],
                "semantic_similarity": semantic_similarity,
            }
        )
    return pd.DataFrame(rows)


def build_random_pairs(
    items: pd.DataFrame,
    embeddings: np.ndarray,
    rng: random.Random,
) -> pd.DataFrame:
    item_count = len(items)
    if item_count < 2:
        raise RuntimeError("At least two items are required to sample random pairs.")

    rows = []
    for source_idx in range(item_count):
        target_idx = rng.randrange(item_count - 1)
        if target_idx >= source_idx:
            target_idx += 1
        rows.append(
            {
                "pair_type": "random_pair",
                "source_idx": source_idx,
                "neighbor_idx": target_idx,
                "source_disk_ID": items.iloc[source_idx]["disk_ID"],
                "neighbor_disk_ID": items.iloc[target_idx]["disk_ID"],
                "semantic_similarity": float(np.dot(embeddings[source_idx], embeddings[target_idx])),
            }
        )
    return pd.DataFrame(rows)


def plot_scatter(topk_pairs: pd.DataFrame, random_pairs: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))

    if not topk_pairs.empty:
        topk_valid = topk_pairs.replace([np.inf, -np.inf], np.nan).dropna(subset=["semantic_similarity", "trace_similarity"])
        topk_valid["semantic_similarity"]=(topk_valid["semantic_similarity"]-0.8758)/0.0245
        ax.scatter(
            topk_valid["semantic_similarity"],
            topk_valid["trace_similarity"],
            s=10,
            color="#4C78A8",
            alpha=0.5,
            label="HNSW nearest other disk",
            linewidths=0
        )

    if not random_pairs.empty:
        random_valid = random_pairs.replace([np.inf, -np.inf], np.nan).dropna(subset=["semantic_similarity", "trace_similarity"])
        random_valid["semantic_similarity"]=(random_valid["semantic_similarity"]-0.8758)/0.0245
        ax.scatter(
            random_valid["semantic_similarity"],
            random_valid["trace_similarity"],
            s=10,
            color="#E45756",
            alpha=0.5,
            label="Random pairs",
            linewidths=0
        )

    ax.set_xlabel("Semantic similarity")
    ax.set_ylabel("Trace similarity")
    ax.set_title("Semantic similarity vs. trace similarity")
    ax.grid(alpha=0.25)
    # ax.set_xlim(-0.05, 1.05)
    # ax.set_ylim(-0.05, 1.05)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    rng = random.Random(args.random_seed)

    output_dir = resolve_output_dir(args)
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("stage 1/5: loading all disk metadata and aligned traces")
    items, traces = load_valid_items_and_traces()
    LOGGER.info(
        "stage 2/5: embedding %s descriptions with device=%s",
        len(items),
        args.device,
    )
    embeddings, _ = embed_texts(
        items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )

    LOGGER.info("stage 3/5: building HNSW index and selecting nearest/random pairs")
    topk_pairs = build_topk_pairs(items, embeddings)
    random_pairs = build_random_pairs(items, embeddings, rng)
    pair_indices = list(
        zip(topk_pairs["source_idx"].astype(int), topk_pairs["neighbor_idx"].astype(int))
    )
    pair_indices.extend(
        zip(random_pairs["source_idx"].astype(int), random_pairs["neighbor_idx"].astype(int))
    )

    LOGGER.info(
        "stage 4/5: calculating DTW similarities for %d nearest pairs and %d random pairs",
        len(topk_pairs),
        len(random_pairs),
    )
    trace_similarities = calculate_pair_trace_similarities(
        traces,
        pair_indices,
        dtw_window=args.dtw_window,
        workers=args.workers,
    )
    topk_count = len(topk_pairs)
    topk_pairs["trace_similarity"] = trace_similarities[:topk_count]
    random_pairs["trace_similarity"] = trace_similarities[topk_count:]

    LOGGER.info("stage 5/5: writing CSV files and scatter plot")
    topk_path = output_dir / "topk_pairs.csv"
    random_path = output_dir / "random_pairs.csv"
    scatter_path = output_dir / "trace_similarity_vs_semantic_similarity.png"
    topk_pairs.to_csv(topk_path, index=False)
    random_pairs.to_csv(random_path, index=False)
    plot_scatter(topk_pairs, random_pairs, scatter_path)

    LOGGER.info("wrote top-k pairs to %s", topk_path)
    LOGGER.info("wrote random pairs to %s", random_path)
    LOGGER.info("wrote scatter plot to %s", scatter_path)


if __name__ == "__main__":
    main()
    # The file previously contained a second, accidentally appended implementation.
    # Stop after the canonical implementation above when invoked as a script.
    raise SystemExit(0)
# Duplicate implementation retained below temporarily for import compatibility.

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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig, DirConfig
from data.loader import DiskDataLoader
from data.text_embadding import build_hnsw_index, embed_texts, query_embedding_neighbors
from data.waveform_similarity import calc_constrained_dtw_distance, normalize_traces


LOGGER = logging.getLogger(__name__)
TRACE_CHANNELS = ("bandwidth", "IOPS")
DEFAULT_OUTPUT_DIR = Path(DirConfig.MOTIVATION_DIR) / "topk_trace_similarity"

_WORKER_TRACES: np.ndarray | None = None
_WORKER_DTW_WINDOW = 24


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the trace similarity of each disk's nearest description "
            "neighbor with that of the same number of random disk pairs."
        )
    )
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None, help="Embedding device, e.g. cuda or cpu.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--dtw-window", type=int, default=24)
    parser.add_argument("--workers", type=int, default=max(1, min(32, multiprocessing.cpu_count())))
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def aligned_trace_to_array(trace_df: pd.DataFrame) -> np.ndarray:
    if len(trace_df) < DataConfig.TRACE_LEN:
        raise ValueError(
            f"trace has only {len(trace_df)} samples; expected at least {DataConfig.TRACE_LEN}"
        )
    return (
        trace_df.loc[:, TRACE_CHANNELS]
        .iloc[: DataConfig.TRACE_LEN]
        .to_numpy(dtype=np.float32)
    )


def load_valid_disks() -> tuple[pd.DataFrame, np.ndarray]:
    """Load items and retain only rows having a valid aligned weekly trace."""
    items, trace_db = DiskDataLoader().load_items_and_aligned_trace(
        DataConfig.CLUSTER_DIR_LIST
    )
    valid_rows: list[pd.Series] = []
    valid_traces: list[np.ndarray] = []
    missing = invalid = 0

    for _, row in items.iterrows():
        trace_df = trace_db.get(int(row["cluster_index"]), {}).get(row["disk_ID"])
        if trace_df is None:
            missing += 1
            continue
        try:
            trace = aligned_trace_to_array(trace_df)
        except (KeyError, TypeError, ValueError) as exc:
            LOGGER.debug("invalid trace for disk %s: %s", row["disk_ID"], exc)
            invalid += 1
            continue
        if not np.isfinite(trace).all():
            invalid += 1
            continue
        valid_rows.append(row)
        valid_traces.append(trace)

    valid_items = pd.DataFrame(valid_rows).reset_index(drop=True)
    traces = (
        np.stack(valid_traces)
        if valid_traces
        else np.empty((0, DataConfig.TRACE_LEN, len(TRACE_CHANNELS)), dtype=np.float32)
    )
    LOGGER.info(
        "loaded %d disks with aligned traces; skipped %d missing and %d invalid",
        len(valid_items),
        missing,
        invalid,
    )
    return valid_items, traces


def nearest_other_pairs(
    embeddings: np.ndarray,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Return one HNSW nearest non-self neighbor and its cosine similarity per disk."""
    index = build_hnsw_index(embeddings, ef_search=max(50, min(len(embeddings), 200)))
    # With unique HNSW labels, k=2 contains self and at least one other disk.
    labels, distances = query_embedding_neighbors(index, embeddings, top_k=2)
    pairs: list[tuple[int, int]] = []
    similarities: list[float] = []
    for source, (neighbor_row, distance_row) in enumerate(zip(labels, distances)):
        candidates = [
            (int(neighbor), float(distance))
            for neighbor, distance in zip(neighbor_row, distance_row)
            if int(neighbor) != source
        ]
        if not candidates:
            raise RuntimeError(f"HNSW returned no non-self neighbor for disk row {source}")
        neighbor, distance = candidates[0]
        pairs.append((source, neighbor))
        similarities.append(float(np.clip(1.0 - distance, -1.0, 1.0)))
    return pairs, np.asarray(similarities, dtype=np.float32)


def random_pairs(count: int, rng: random.Random) -> list[tuple[int, int]]:
    """Generate count ordered pairs without self-pairs."""
    pairs = []
    for left in range(count):
        right = rng.randrange(count - 1)
        if right >= left:
            right += 1
        pairs.append((left, right))
    return pairs


def init_trace_worker(traces: np.ndarray, dtw_window: int) -> None:
    global _WORKER_TRACES, _WORKER_DTW_WINDOW
    _WORKER_TRACES = traces
    _WORKER_DTW_WINDOW = dtw_window


def pair_trace_similarity(pair: tuple[int, int]) -> float:
    """Average DTW similarity of normalized bandwidth and IOPS traces."""
    if _WORKER_TRACES is None:
        raise RuntimeError("trace worker is not initialized")
    left, right = pair
    similarities = []
    for channel_index in range(len(TRACE_CHANNELS)):
        distance = calc_constrained_dtw_distance(
            _WORKER_TRACES[left, :, channel_index],
            _WORKER_TRACES[right, :, channel_index],
            window_size=_WORKER_DTW_WINDOW,
        )
        similarities.append(1.0 / (1.0 + max(0.0, distance)))
    return float(np.mean(similarities))


def calculate_trace_similarities(
    traces: np.ndarray,
    pairs: list[tuple[int, int]],
    dtw_window: int,
    workers: int,
    description: str,
) -> np.ndarray:
    # Normalize every disk/channel once rather than once for every pair.
    normalized = np.empty_like(traces, dtype=np.float32)
    for channel_index in range(len(TRACE_CHANNELS)):
        normalized[:, :, channel_index] = normalize_traces(
            traces[:, :, channel_index]
        )

    if workers <= 1:
        init_trace_worker(normalized, dtw_window)
        values = [
            pair_trace_similarity(pair)
            for pair in tqdm(pairs, desc=description)
        ]
    else:
        context = multiprocessing.get_context("fork")
        with context.Pool(
            processes=workers,
            initializer=init_trace_worker,
            initargs=(normalized, dtw_window),
        ) as pool:
            values = list(
                tqdm(
                    pool.imap(pair_trace_similarity, pairs, chunksize=16),
                    total=len(pairs),
                    desc=description,
                )
            )
    return np.asarray(values, dtype=np.float32)


def pair_records(
    pair_type: str,
    pairs: list[tuple[int, int]],
    semantic_similarity: np.ndarray,
    trace_similarity: np.ndarray,
    items: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for (left, right), semantic, trace in zip(
        pairs, semantic_similarity, trace_similarity
    ):
        rows.append(
            {
                "pair_type": pair_type,
                "left_disk_ID": items.iloc[left]["disk_ID"],
                "left_cluster_index": int(items.iloc[left]["cluster_index"]),
                "right_disk_ID": items.iloc[right]["disk_ID"],
                "right_cluster_index": int(items.iloc[right]["cluster_index"]),
                "semantic_similarity": float(semantic),
                "trace_similarity": float(trace),
            }
        )
    return pd.DataFrame(rows)


def plot_pairs(results: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    styles = {
        "nearest": ("#4C78A8", "HNSW nearest semantic neighbor"),
        "random": ("#E45756", "Random pairs"),
    }
    for pair_type, (color, label) in styles.items():
        values = results[results["pair_type"] == pair_type]
        ax.scatter(
            values["semantic_similarity"],
            values["trace_similarity"],
            s=18,
            alpha=0.5,
            color=color,
            edgecolors="none",
            label=f"{label} (n={len(values)})",
        )
    ax.set_xlabel("Semantic cosine similarity")
    ax.set_ylabel("Trace similarity (mean bandwidth/IOPS DTW similarity)")
    ax.set_title("Semantic similarity vs. aligned trace similarity")
    ax.grid(linestyle="--", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items, traces = load_valid_disks()
    if len(items) < 2:
        raise RuntimeError("At least two disks with valid aligned traces are required.")

    LOGGER.info("embedding %d disk descriptions", len(items))
    embeddings, _ = embed_texts(
        items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )

    nearest_pairs, nearest_semantic = nearest_other_pairs(embeddings)
    rng = random.Random(args.random_seed)
    baseline_pairs = random_pairs(len(items), rng)
    baseline_semantic = np.asarray(
        [np.dot(embeddings[left], embeddings[right]) for left, right in baseline_pairs],
        dtype=np.float32,
    )

    all_pairs = nearest_pairs + baseline_pairs
    all_trace_similarity = calculate_trace_similarities(
        traces,
        all_pairs,
        dtw_window=args.dtw_window,
        workers=args.workers,
        description="Calculating pair trace similarity",
    )
    n = len(items)
    results = pd.concat(
        [
            pair_records(
                "nearest",
                nearest_pairs,
                nearest_semantic,
                all_trace_similarity[:n],
                items,
            ),
            pair_records(
                "random",
                baseline_pairs,
                baseline_semantic,
                all_trace_similarity[n:],
                items,
            ),
        ],
        ignore_index=True,
    )

    csv_path = args.output_dir / "semantic_trace_pair_similarity.csv"
    plot_path = args.output_dir / "semantic_trace_similarity_scatter.png"
    results.to_csv(csv_path, index=False)
    plot_pairs(results, plot_path)
    LOGGER.info("wrote %s and %s", csv_path, plot_path)


if __name__ == "__main__":
    main()
