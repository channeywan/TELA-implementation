from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.cluster import kmeans_plusplus
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DirConfig
from data.text_embadding import build_hnsw_index, embed_texts, query_embedding_neighbors


LOGGER = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(DirConfig.MOTIVATION_DIR) / "trace_cluster_shape_classifier"
ITEMS_TRACES_CACHE = (
    Path(DirConfig.CLUSTER_INFO_ROOT) / "trace_cluster_shape_items_and_traces.joblib"
)
RAW_INTERVAL_MINUTES = 5
MINUTES_PER_DAY = 24 * 60
DAYS_PER_WEEK = 7

NUMERIC_CONFIG_FEATURES = [
    "disk_capacity",
    "vm_cpu",
    "vm_memory",
]
CATEGORICAL_CONFIG_FEATURES = ["disk_type"]


@dataclass
class SemanticCalibration:
    mean: float
    std: float
    sample_count: int

    def zscore(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / max(self.std, 1e-8)

@dataclass
class TraceClusterResult:
    method: str
    estimator: Any
    labels: np.ndarray
    centers: np.ndarray


class SphericalKMeans:
    """K-Means on the unit sphere with normalized centers after every update."""

    def __init__(
        self,
        n_clusters: int,
        n_init: int = 3,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit_once(
        self,
        normalized_shapes: np.ndarray,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        centers, _ = kmeans_plusplus(
            normalized_shapes,
            n_clusters=self.n_clusters,
            random_state=seed,
        )
        centers = row_l2_normalize(np.asarray(centers, dtype=np.float32))
        previous_labels: np.ndarray | None = None

        for iteration in range(1, self.max_iter + 1):
            similarities = normalized_shapes @ centers.T
            labels = np.argmax(similarities, axis=1)
            if previous_labels is not None and np.array_equal(labels, previous_labels):
                break

            new_centers = np.empty_like(centers)
            weakest_order = np.argsort(similarities.max(axis=1))
            replacement_position = 0
            for cluster_id in range(self.n_clusters):
                members = normalized_shapes[labels == cluster_id]
                if len(members):
                    center_sum = members.sum(axis=0)
                    norm = float(np.linalg.norm(center_sum))
                    if norm > 1e-8:
                        new_centers[cluster_id] = center_sum / norm
                        continue
                # Reinitialize an empty or cancelling cluster with a poorly
                # represented sample, which is already a unit vector.
                new_centers[cluster_id] = normalized_shapes[
                    weakest_order[replacement_position]
                ]
                replacement_position += 1

            center_shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
            centers = new_centers
            previous_labels = labels
            if center_shift <= self.tol:
                break

        final_similarities = normalized_shapes @ centers.T
        final_labels = np.argmax(final_similarities, axis=1)
        objective = float(final_similarities[np.arange(len(normalized_shapes)), final_labels].sum())
        return final_labels, centers, objective, iteration

    def fit(self, shapes: np.ndarray) -> "SphericalKMeans":
        normalized_shapes = row_l2_normalize(np.asarray(shapes, dtype=np.float32))
        seed_generator = np.random.default_rng(self.random_state)
        best_result: tuple[np.ndarray, np.ndarray, float, int] | None = None
        for _ in range(self.n_init):
            seed = int(seed_generator.integers(0, np.iinfo(np.int32).max))
            result = self._fit_once(normalized_shapes, seed)
            if best_result is None or result[2] > best_result[2]:
                best_result = result
        if best_result is None:
            raise RuntimeError("SphericalKMeans failed to initialize")
        self.labels_, self.cluster_centers_, self.objective_, self.n_iter_ = best_result
        return self

    def fit_predict(self, shapes: np.ndarray) -> np.ndarray:
        return self.fit(shapes).labels_

    def predict(self, shapes: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("SphericalKMeans must be fitted before predict")
        normalized_shapes = row_l2_normalize(np.asarray(shapes, dtype=np.float32))
        return np.argmax(normalized_shapes @ self.cluster_centers_.T, axis=1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Cluster normalized training traces, build out-of-fold semantic-neighbor "
            "features, and classify the workload-shape cluster of held-out disks."
        )
    )
    parser.add_argument(
        "--cluster-method",
        default="spherical_kmeans",
        choices=["kmeans", "minibatch_kmeans", "spherical_kmeans"],
    )
    parser.add_argument(
        "--classifier-method",
        default="random_forest",
        choices=["decision_tree", "random_forest", "extra_trees", "logistic", "lightgbm"],
    )
    parser.add_argument("--n-clusters", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--neighbor-folds", type=int, default=5)
    parser.add_argument("--softmax-temperature", type=float, default=0.0245)
    parser.add_argument("--window-minutes", type=int, default=60)
    parser.add_argument("--aggregation", choices=["mean", "max"], default="max")
    parser.add_argument(
        "--normalization",
        choices=["mean", "zscore"],
        default="zscore",
        help=(
            "normalize each disk trace with trace / mean - 1, or with "
            "(trace - mean) / standard deviation"
        ),
    )
    parser.add_argument(
        "--trace-period",
        choices=["day", "week"],
        default="day",
        help=(
            "use the original aligned week, or average the seven values at "
            "the same time of day into one daily trace"
        ),
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--calibration-pairs", type=int, default=100_000)
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def load_valid_items_and_traces(
    cache_path: Path = ITEMS_TRACES_CACHE,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the prepacked items/trace cache without checking individual traces."""
    if not cache_path.exists():
        raise FileNotFoundError(
            f"data cache does not exist: {cache_path}; run "
            "src/motivation/build_trace_cluster_data_cache.py first"
        )
    items, traces = joblib.load(cache_path, mmap_mode="r")
    LOGGER.info(
        "loaded %d cached items and traces with shape %s from %s",
        len(items),
        traces.shape,
        cache_path,
    )
    return items, traces


def resample_and_normalize_traces(
    traces: np.ndarray,
    window_minutes: int,
    aggregation: str,
    trace_period: str = "week",
    normalization: str = "mean",
) -> np.ndarray:
    if trace_period not in {"day", "week"}:
        raise ValueError(f"unsupported trace period: {trace_period}")
    if normalization not in {"mean", "zscore"}:
        raise ValueError(f"unsupported trace normalization: {normalization}")
    if window_minutes % RAW_INTERVAL_MINUTES:
        raise ValueError(f"window must be divisible by {RAW_INTERVAL_MINUTES} minutes")
    traces_to_resample = traces
    if trace_period == "day":
        if MINUTES_PER_DAY % window_minutes:
            raise ValueError(
                "using --trace-period day requires --window-minutes to "
                f"divide {MINUTES_PER_DAY}, got {window_minutes}"
            )
        raw_slots_per_day = MINUTES_PER_DAY // RAW_INTERVAL_MINUTES
        expected_raw_slots = DAYS_PER_WEEK * raw_slots_per_day
        if traces.shape[1] != expected_raw_slots:
            raise ValueError(
                "folding requires exactly seven complete raw days: "
                f"expected {expected_raw_slots} slots, got {traces.shape[1]}"
            )
        traces_to_resample = traces.reshape(
            len(traces), DAYS_PER_WEEK, raw_slots_per_day
        ).mean(axis=1, dtype=np.float32)
        LOGGER.info(
            "folded seven raw days into a %d-slot mean daily trace",
            raw_slots_per_day,
        )
    window_steps = window_minutes // RAW_INTERVAL_MINUTES
    usable = traces_to_resample.shape[1] // window_steps * window_steps
    windows = traces_to_resample[:, :usable].reshape(
        len(traces_to_resample), usable // window_steps, window_steps
    )
    if aggregation == "mean":
        resampled = windows.mean(axis=2, dtype=np.float32)
    elif aggregation == "max":
        resampled = np.max(windows, axis=2).astype(np.float32)
    else:
        raise ValueError(f"unsupported aggregation: {aggregation}")
    if normalization == "mean":
        means = resampled.mean(axis=1, keepdims=True, dtype=np.float32)
        if np.any(means <= 1e-8):
            raise RuntimeError("resampling produced zero-mean traces")
        return resampled / means - 1.0

    stable_values = np.asarray(resampled, dtype=np.float64)
    means = stable_values.mean(axis=1, keepdims=True)
    standard_deviations = stable_values.std(axis=1, keepdims=True)
    near_constant = standard_deviations <= 1e-8
    if np.any(near_constant):
        LOGGER.warning(
            "z-score normalization found %d near-constant traces; "
            "their normalized values are set to zero",
            int(near_constant.sum()),
        )
    safe_standard_deviations = np.where(
        near_constant, 1.0, standard_deviations
    )
    return ((stable_values - means) / safe_standard_deviations).astype(np.float32)


def row_l2_normalize(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def centers_from_labels(shapes: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    centers = []
    for cluster_id in range(n_clusters):
        members = shapes[labels == cluster_id]
        if not len(members):
            raise RuntimeError(f"trace cluster {cluster_id} is empty")
        centers.append(members.mean(axis=0))
    return np.asarray(centers, dtype=np.float32)


def fit_trace_clusterer(
    train_shapes: np.ndarray,
    method: str,
    n_clusters: int,
    random_state: int,
) -> TraceClusterResult:
    LOGGER.info("fitting %s with %d trace clusters", method, n_clusters)
    if method == "kmeans":
        estimator = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
        labels = estimator.fit_predict(train_shapes)
    elif method == "minibatch_kmeans":
        estimator = MiniBatchKMeans(
            n_clusters=n_clusters,
            batch_size=2048,
            n_init=5,
            random_state=random_state,
        )
        labels = estimator.fit_predict(train_shapes)
    elif method == "spherical_kmeans":
        estimator = SphericalKMeans(
            n_clusters=n_clusters,
            n_init=3,
            max_iter=100,
            tol=1e-5,
            random_state=random_state,
        )
        labels = estimator.fit_predict(train_shapes)
    else:
        raise ValueError(f"unsupported cluster method: {method}")
    labels = np.asarray(labels, dtype=np.int64)
    centers = centers_from_labels(train_shapes, labels, n_clusters)
    return TraceClusterResult(method, estimator, labels, centers)


def predict_trace_clusters(result: TraceClusterResult, shapes: np.ndarray) -> np.ndarray:
    """Assign held-out shapes with the same representation used during fitting."""
    if result.method in {"kmeans", "minibatch_kmeans"}:
        labels = result.estimator.predict(shapes)
    elif result.method == "spherical_kmeans":
        labels = result.estimator.predict(shapes)
    else:
        raise ValueError(f"unsupported cluster method: {result.method}")
    return np.asarray(labels, dtype=np.int64)


def estimate_semantic_calibration(
    train_embeddings: np.ndarray,
    pair_count: int,
    random_state: int,
) -> SemanticCalibration:
    rng = np.random.default_rng(random_state)
    count = len(train_embeddings)
    left = rng.integers(0, count, size=pair_count)
    right = rng.integers(0, count - 1, size=pair_count)
    right += right >= left
    similarities = np.einsum(
        "ij,ij->i", train_embeddings[left], train_embeddings[right], optimize=True
    ).astype(np.float32)
    mean = float(similarities.mean())
    std = float(similarities.std(ddof=0))
    LOGGER.info(
        "training-only semantic calibration: mean=%.6f std=%.6f pairs=%d",
        mean,
        std,
        pair_count,
    )
    return SemanticCalibration(mean, std, pair_count)


def query_reference_neighbors(
    reference_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(reference_embeddings) < k:
        raise ValueError(f"reference set size {len(reference_embeddings)} is smaller than k={k}")
    index = build_hnsw_index(
        reference_embeddings,
        space="cosine",
        ef_search=max(100, min(len(reference_embeddings), 2 * k)),
    )
    labels, distances = query_embedding_neighbors(index, query_embeddings, top_k=k)
    return labels.astype(np.int64), (1.0 - distances).astype(np.float32)


def neighbor_arrays_out_of_fold(
    embeddings: np.ndarray,
    cluster_labels: np.ndarray,
    k: int,
    folds: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    neighbor_clusters = np.empty((len(embeddings), k), dtype=np.int64)
    similarities = np.empty((len(embeddings), k), dtype=np.float32)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fold_id, (reference_idx, query_idx) in enumerate(splitter.split(embeddings), start=1):
        LOGGER.info("building semantic neighbor features for training fold %d/%d", fold_id, folds)
        local_labels, fold_similarities = query_reference_neighbors(
            embeddings[reference_idx], embeddings[query_idx], k
        )
        global_neighbors = reference_idx[local_labels]
        neighbor_clusters[query_idx] = cluster_labels[global_neighbors]
        similarities[query_idx] = fold_similarities
    return neighbor_clusters, similarities


def neighbor_arrays_for_test(
    train_embeddings: np.ndarray,
    train_cluster_labels: np.ndarray,
    test_embeddings: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    labels, similarities = query_reference_neighbors(train_embeddings, test_embeddings, k)
    return train_cluster_labels[labels], similarities


def softmax_neighbor_weights(similarities: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("softmax temperature must be positive")
    logits = (similarities - similarities.max(axis=1, keepdims=True)) / temperature
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def build_neighbor_feature_frame(
    neighbor_clusters: np.ndarray,
    similarities: np.ndarray,
    n_clusters: int,
    calibration: SemanticCalibration,
    temperature: float,
) -> pd.DataFrame:
    count, k = similarities.shape
    weights = softmax_neighbor_weights(similarities, temperature)
    zscores = calibration.zscore(similarities)
    features: dict[str, np.ndarray] = {}
    weighted_cluster_probabilities = np.empty((count, n_clusters), dtype=np.float32)

    for cluster_id in range(n_clusters):
        mask = neighbor_clusters == cluster_id
        cluster_counts = mask.sum(axis=1)
        weighted_ratio = (weights * mask).sum(axis=1)
        weighted_cluster_probabilities[:, cluster_id] = weighted_ratio
        # Both ratio families lie on a simplex (their C values sum to one).
        # Omit the final/reference cluster ratio to remove exact linear redundancy.
        if cluster_id < n_clusters - 1:
            features[f"neighbor_cluster_{cluster_id}_count_ratio"] = cluster_counts / k
            features[f"neighbor_cluster_{cluster_id}_weighted_ratio"] = weighted_ratio
        max_z = np.where(mask, zscores, -np.inf).max(axis=1)
        features[f"neighbor_cluster_{cluster_id}_max_similarity_z"] = np.where(
            np.isfinite(max_z), max_z, 0.0
        )
        z_sum = (zscores * mask).sum(axis=1)
        features[f"neighbor_cluster_{cluster_id}_mean_similarity_z"] = np.divide(
            z_sum,
            cluster_counts,
            out=np.zeros(count, dtype=np.float32),
            where=cluster_counts > 0,
        )

    entropy = -np.sum(
        weighted_cluster_probabilities
        * np.log(np.maximum(weighted_cluster_probabilities, 1e-12)),
        axis=1,
    )
    if n_clusters > 1:
        entropy /= np.log(n_clusters)

    features.update(
        {
            "neighbor_top1_similarity": similarities[:, 0],
            "neighbor_cluster_entropy": entropy,
            "neighbor_top2_similarity": similarities[:, min(1, k - 1)],
            "neighbor_top5_similarity_mean": similarities[:, : min(5, k)].mean(axis=1),
            "neighbor_topk_similarity_std": similarities.std(axis=1),
            "neighbor_topk_similarity_min": similarities.min(axis=1),
        }
    )
    return pd.DataFrame(features)


def build_classifier_features(
    items: pd.DataFrame,
    neighbor_features: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    config = items[NUMERIC_CONFIG_FEATURES + CATEGORICAL_CONFIG_FEATURES].reset_index(drop=True).copy()
    for column in NUMERIC_CONFIG_FEATURES:
        config[column] = pd.to_numeric(config[column], errors="coerce")
    for column in CATEGORICAL_CONFIG_FEATURES:
        config[column] = config[column].fillna("missing").astype(str)
    features = pd.concat([config, neighbor_features.reset_index(drop=True)], axis=1)
    numeric = NUMERIC_CONFIG_FEATURES + neighbor_features.columns.tolist()
    return features, numeric, CATEGORICAL_CONFIG_FEATURES


def make_classifier(method: str, random_state: int) -> Any:
    if method == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=random_state,
        )
    if method == "random_forest":
        return RandomForestClassifier(
            n_estimators=500,
            min_samples_leaf=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )
    if method == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=500,
            min_samples_leaf=10,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )
    if method == "logistic":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )
    if method == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError("lightgbm classifier requires lightgbm") from exc
        return lgb.LGBMClassifier(
            objective="multiclass",
            n_estimators=600,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
            verbosity=-1,
        )
    raise ValueError(f"unsupported classifier method: {method}")


def fit_classifier_pipeline(
    train_features: pd.DataFrame,
    labels: np.ndarray,
    numeric_columns: list[str],
    categorical_columns: list[str],
    method: str,
    random_state: int,
) -> Pipeline:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if method == "logistic":
        numeric_steps.append(("scaler", StandardScaler()))
    preprocessor = ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric_columns),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", drop="first"),
                        ),
                    ]
                ),
                categorical_columns,
            ),
        ]
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", make_classifier(method, random_state)),
        ]
    )
    LOGGER.info("training %s classifier on %d rows and %d raw features", method, len(labels), train_features.shape[1])
    pipeline.fit(train_features, labels)
    return pipeline


def nearest_center_labels(shapes: np.ndarray, centers: np.ndarray) -> np.ndarray:
    shape_norms = np.sum(shapes * shapes, axis=1, keepdims=True)
    center_norms = np.sum(centers * centers, axis=1)[None, :]
    distances = shape_norms + center_norms - 2 * shapes @ centers.T
    return np.argmin(distances, axis=1)


def row_cosine(left: np.ndarray, right: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    numerator = np.einsum("ij,ij->i", left, right, optimize=True)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(len(left), np.nan, dtype=np.float32),
        where=denominator > eps,
    )


def shape_reconstruction_metrics(true_shapes: np.ndarray, predicted_shapes: np.ndarray) -> dict[str, float]:
    errors = predicted_shapes - true_shapes
    cosine = row_cosine(true_shapes, predicted_shapes)
    return {
        "shape_rmse": float(np.sqrt(np.mean(errors * errors))),
        "shape_mae": float(np.mean(np.abs(errors))),
        "shape_cosine_mean": float(np.nanmean(cosine)),
        "shape_cosine_median": float(np.nanmedian(cosine)),
    }


def classification_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    probabilities: np.ndarray,
    probability_classes: np.ndarray,
) -> dict[str, float]:
    top_count = min(2, probabilities.shape[1])
    top_positions = np.argpartition(probabilities, -top_count, axis=1)[:, -top_count:]
    top_classes = probability_classes[top_positions]
    return {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true_labels, predicted_labels, average="weighted", zero_division=0)),
        "top2_accuracy": float(np.mean(np.any(top_classes == true_labels[:, None], axis=1))),
    }


def plot_cluster_centers(
    centers: np.ndarray,
    output_path: Path,
    window_minutes: int,
    trace_period: str = "week",
    normalization: str = "mean",
) -> None:
    columns = 4
    rows = int(np.ceil(len(centers) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 3 * rows), squeeze=False)
    if trace_period == "day":
        x = np.arange(centers.shape[1]) * window_minutes / 60
        x_limits = (0, 24)
        x_ticks = np.arange(0, 25, 4)
        x_labels = x_ticks
        x_label = "Hour of averaged day"
    else:
        x = np.arange(centers.shape[1]) * window_minutes / MINUTES_PER_DAY
        x_limits = (0, DAYS_PER_WEEK)
        x_ticks = np.arange(DAYS_PER_WEEK)
        x_labels = np.arange(1, DAYS_PER_WEEK + 1)
        x_label = "Day of aligned week"
    if normalization == "mean":
        displayed_centers = centers + 1.0
        baseline = 1.0
        y_label = "trace / mean"
    elif normalization == "zscore":
        displayed_centers = centers
        baseline = 0.0
        y_label = "trace z-score"
    else:
        raise ValueError(f"unsupported trace normalization: {normalization}")
    for cluster_id, ax in enumerate(axes.flat):
        if cluster_id >= len(centers):
            ax.axis("off")
            continue
        ax.plot(x, displayed_centers[cluster_id], linewidth=1.1)
        ax.axhline(baseline, color="black", linewidth=0.6, alpha=0.5)
        ax.set_title(f"Cluster {cluster_id}")
        ax.set_xlim(*x_limits)
        ax.set_xticks(x_ticks, labels=x_labels)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_largest_oracle_test_cluster_raw_traces(
    raw_traces: np.ndarray,
    test_indices: np.ndarray,
    test_items: pd.DataFrame,
    oracle_test_clusters: np.ndarray,
    output_root: Path,
) -> Path:
    """Plot every raw weekly trace in the largest oracle test cluster."""
    test_indices = np.asarray(test_indices, dtype=np.int64)
    oracle_test_clusters = np.asarray(oracle_test_clusters, dtype=np.int64)
    if not (
        len(test_indices) == len(test_items) == len(oracle_test_clusters)
    ):
        raise ValueError(
            "test indices, items, and oracle cluster labels must have equal lengths"
        )
    if not len(oracle_test_clusters):
        raise ValueError("oracle test cluster labels are empty")
    if np.any(oracle_test_clusters < 0):
        raise ValueError("oracle test cluster labels must be non-negative")

    raw_slots_per_day = MINUTES_PER_DAY // RAW_INTERVAL_MINUTES
    expected_raw_slots = DAYS_PER_WEEK * raw_slots_per_day
    if raw_traces.ndim != 2 or raw_traces.shape[1] != expected_raw_slots:
        raise ValueError(
            "raw traces must contain exactly seven complete days: "
            f"expected shape (n, {expected_raw_slots}), got {raw_traces.shape}"
        )

    cluster_counts = np.bincount(oracle_test_clusters)
    largest_cluster = int(np.argmax(cluster_counts))
    member_positions = np.flatnonzero(oracle_test_clusters == largest_cluster)
    output_dir = output_root / f"oracle_test_cluster_{largest_cluster}_raw_traces"
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info(
        "plotting %d raw weekly traces from largest oracle test cluster %d into %s",
        len(member_positions),
        largest_cluster,
        output_dir,
    )

    x_days = np.arange(expected_raw_slots) * RAW_INTERVAL_MINUTES / MINUTES_PER_DAY
    day_ticks = np.arange(DAYS_PER_WEEK)
    day_labels = np.arange(1, DAYS_PER_WEEK + 1)
    x_hours = np.arange(raw_slots_per_day) * RAW_INTERVAL_MINUTES / 60
    hour_ticks = np.arange(0, 25, 4)
    for rank, test_position in enumerate(member_positions):
        raw_index = int(test_indices[test_position])
        item = test_items.iloc[test_position]
        raw_trace = np.asarray(raw_traces[raw_index], dtype=np.float32)
        raw_mean = float(raw_trace.mean())
        if raw_mean <= 1e-8:
            raise RuntimeError(f"raw trace at index {raw_index} has zero mean")
        normalized_trace = raw_trace / raw_mean
        raw_mean_day = raw_trace.reshape(
            DAYS_PER_WEEK, raw_slots_per_day
        ).mean(axis=0, dtype=np.float32)
        normalized_mean_day = normalized_trace.reshape(
            DAYS_PER_WEEK, raw_slots_per_day
        ).mean(axis=0, dtype=np.float32)

        fig, axes = plt.subplots(2, 2, figsize=(16, 9), squeeze=False)
        weekly_plots = (
            (axes[0, 0], raw_trace, "Raw weekly trace", "Raw trace load"),
            (axes[0, 1], normalized_trace, "Weekly trace / mean", "trace / mean"),
        )
        for ax, values, title, ylabel in weekly_plots:
            ax.plot(x_days, values, linewidth=0.8)
            ax.set_xlim(0, DAYS_PER_WEEK)
            ax.set_xticks(day_ticks, labels=day_labels)
            ax.set_xlabel("Day of aligned week")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.2)

        daily_plots = (
            (
                axes[1, 0],
                raw_mean_day,
                "Raw mean day (same time averaged over 7 days)",
                "Mean raw trace load",
            ),
            (
                axes[1, 1],
                normalized_mean_day,
                "Normalized mean day (same time averaged over 7 days)",
                "Mean trace / mean",
            ),
        )
        for ax, values, title, ylabel in daily_plots:
            ax.plot(x_hours, values, linewidth=0.8)
            ax.set_xlim(0, 24)
            ax.set_xticks(hour_ticks)
            ax.set_xlabel("Hour of averaged day")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.2)

        axes[0, 1].axhline(1.0, color="black", linewidth=0.6, alpha=0.5)
        axes[1, 1].axhline(1.0, color="black", linewidth=0.6, alpha=0.5)
        fig.suptitle(
            f"Oracle cluster {largest_cluster} | source cluster "
            f"{item['cluster_index']} | disk {item['disk_ID']}"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(output_dir / f"trace_{rank:05d}.png", dpi=150)
        plt.close(fig)
        if (rank + 1) % 100 == 0 or rank + 1 == len(member_positions):
            LOGGER.info(
                "raw trace plots completed: %d/%d",
                rank + 1,
                len(member_positions),
            )
    return output_dir


def plot_confusion(matrix: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xlabel("Predicted cluster")
    ax.set_ylabel("Oracle test cluster")
    ax.set_title("Trace-shape cluster confusion matrix")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    random.seed(args.random_state)
    np.random.seed(args.random_state)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("stage 1/8: loading and preprocessing aligned traces")
    items, raw_traces = load_valid_items_and_traces()
    shapes = resample_and_normalize_traces(
        raw_traces,
        args.window_minutes,
        args.aggregation,
        trace_period=args.trace_period,
        normalization=args.normalization,
    )
    LOGGER.info("prepared normalized trace shapes with shape %s", shapes.shape)

    LOGGER.info("stage 2/8: group-splitting disks by exact description")
    groups = items["description"].fillna("").astype(str).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.random_state)
    train_idx, test_idx = next(splitter.split(items, groups=groups))
    train_items = items.iloc[train_idx].reset_index(drop=True)
    test_items = items.iloc[test_idx].reset_index(drop=True)
    train_shapes = shapes[train_idx]
    test_shapes = shapes[test_idx]
    LOGGER.info("split into %d training and %d test disks", len(train_idx), len(test_idx))

    LOGGER.info("stage 3/8: clustering training trace shapes")
    clustering = fit_trace_clusterer(
        train_shapes, args.cluster_method, args.n_clusters, args.random_state
    )
    test_oracle_labels = predict_trace_clusters(clustering, test_shapes)

    LOGGER.info("stage 4/8: embedding train and test descriptions")
    all_embeddings, _ = embed_texts(
        items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )
    train_embeddings = all_embeddings[train_idx]
    test_embeddings = all_embeddings[test_idx]

    LOGGER.info("stage 5/8: estimating training-only semantic background")
    calibration = estimate_semantic_calibration(
        train_embeddings, args.calibration_pairs, args.random_state
    )

    LOGGER.info("stage 6/8: building out-of-fold train and train-only test neighbor features")
    train_neighbor_clusters, train_neighbor_similarities = neighbor_arrays_out_of_fold(
        train_embeddings,
        clustering.labels,
        args.neighbors,
        args.neighbor_folds,
        args.random_state,
    )
    test_neighbor_clusters, test_neighbor_similarities = neighbor_arrays_for_test(
        train_embeddings, clustering.labels, test_embeddings, args.neighbors
    )
    train_neighbor_features = build_neighbor_feature_frame(
        train_neighbor_clusters,
        train_neighbor_similarities,
        args.n_clusters,
        calibration,
        args.softmax_temperature,
    )
    test_neighbor_features = build_neighbor_feature_frame(
        test_neighbor_clusters,
        test_neighbor_similarities,
        args.n_clusters,
        calibration,
        args.softmax_temperature,
    )
    train_features, numeric_columns, categorical_columns = build_classifier_features(
        train_items, train_neighbor_features
    )
    test_features, _, _ = build_classifier_features(test_items, test_neighbor_features)

    LOGGER.info("stage 7/8: training classifier and predicting test shape clusters")
    classifier = fit_classifier_pipeline(
        train_features,
        clustering.labels,
        numeric_columns,
        categorical_columns,
        args.classifier_method,
        args.random_state,
    )
    predicted_labels = classifier.predict(test_features).astype(np.int64)
    probabilities = classifier.predict_proba(test_features)
    probability_classes = classifier.named_steps["classifier"].classes_.astype(np.int64)
    full_probabilities = np.zeros((len(test_items), args.n_clusters), dtype=np.float32)
    full_probabilities[:, probability_classes] = probabilities
    hard_shapes = clustering.centers[predicted_labels]
    soft_shapes = full_probabilities @ clustering.centers

    LOGGER.info("stage 8/8: evaluating and writing artifacts")
    metrics = {
        "cluster_method": args.cluster_method,
        "classifier_method": args.classifier_method,
        "n_clusters": args.n_clusters,
        "neighbors": args.neighbors,
        "window_minutes": args.window_minutes,
        "aggregation": args.aggregation,
        "trace_period": args.trace_period,
        "normalization": args.normalization,
        "trace_shape_steps": shapes.shape[1],
        "train_size": len(train_items),
        "test_size": len(test_items),
        **classification_metrics(
            test_oracle_labels, predicted_labels, probabilities, probability_classes
        ),
        **{f"hard_{key}": value for key, value in shape_reconstruction_metrics(test_shapes, hard_shapes).items()},
        **{f"soft_{key}": value for key, value in shape_reconstruction_metrics(test_shapes, soft_shapes).items()},
        **{
            f"oracle_{key}": value
            for key, value in shape_reconstruction_metrics(
                test_shapes, clustering.centers[test_oracle_labels]
            ).items()
        },
    }
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(
        confusion_matrix(
            test_oracle_labels,
            predicted_labels,
            labels=np.arange(args.n_clusters),
        )
    ).to_csv(args.output_dir / "confusion_matrix.csv", index=False)
    prediction_frame = test_items[["disk_ID", "cluster_index", "description"]].copy()
    prediction_frame["oracle_cluster"] = test_oracle_labels
    prediction_frame["predicted_cluster"] = predicted_labels
    prediction_frame["predicted_cluster_probability"] = full_probabilities.max(axis=1)
    prediction_frame.to_csv(args.output_dir / "test_predictions.csv", index=False)
    np.save(args.output_dir / "trace_cluster_centers.npy", clustering.centers)
    joblib.dump(classifier, args.output_dir / "cluster_classifier.joblib")
    joblib.dump(clustering.estimator, args.output_dir / "trace_clusterer.joblib")
    with (args.output_dir / "semantic_calibration.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "mean": calibration.mean,
                "std": calibration.std,
                "sample_count": calibration.sample_count,
                "embedding_model": args.model_name,
                "random_state": args.random_state,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    plot_cluster_centers(
        clustering.centers,
        args.output_dir / "trace_cluster_centers.png",
        args.window_minutes,
        args.trace_period,
        args.normalization,
    )
    # plot_largest_oracle_test_cluster_raw_traces(raw_traces, test_idx, test_items, test_oracle_labels, args.output_dir)
    matrix = confusion_matrix(
        test_oracle_labels, predicted_labels, labels=np.arange(args.n_clusters)
    )
    plot_confusion(matrix, args.output_dir / "confusion_matrix.png")
    if args.classifier_method == "decision_tree":
        transformed_names = classifier.named_steps["preprocessor"].get_feature_names_out()
        rules = export_text(
            classifier.named_steps["classifier"],
            feature_names=list(transformed_names),
            max_depth=8,
        )
        (args.output_dir / "decision_tree_rules.txt").write_text(rules, encoding="utf-8")
    LOGGER.info("metrics: %s", metrics)
    LOGGER.info("workflow completed; artifacts written to %s", args.output_dir)


if __name__ == "__main__":
    main()
