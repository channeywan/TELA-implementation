from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json
import logging
import os
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import kmeans_plusplus
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from config.settings import DirConfig
from data.dataset_split import entity_keys
from data.text_embadding import (
    build_hnsw_index,
    embed_texts,
    query_embedding_neighbors,
)
from .artifacts import load_pickle, save_pickle_bundle
from .base_algorithm import BaseAlgorithm


LOGGER = logging.getLogger(__name__)

SCHEDULING_METHODS = (
    "min_peak_utilization",
    "min_delta_utilization_variance",
)

NUMERIC_CONFIG_FEATURES = ["disk_capacity", "vm_cpu", "vm_memory"]
CATEGORICAL_CONFIG_FEATURES = ["disk_type"]
CATEGORICAL_NEIGHBOR_FEATURES = [
    "neighbor_top1_cluster",
    "neighbor_top2_cluster",
]

RAW_INTERVAL_MINUTES = 5
DAYS_PER_WEEK = 7
RAW_SLOTS_PER_DAY = 24 * 60 // RAW_INTERVAL_MINUTES
TRACE_WINDOW_MINUTES = 180
TRACE_WINDOW_STEPS = TRACE_WINDOW_MINUTES // RAW_INTERVAL_MINUTES
TRACE_SLOTS_PER_DAY = 24 * 60 // TRACE_WINDOW_MINUTES
N_TRACE_CLUSTERS = 8
N_NEIGHBORS = 10
N_NEIGHBOR_FOLDS = 5
SOFTMAX_TEMPERATURE = 0.0245
CALIBRATION_PAIR_COUNT = 100_000
EPSILON = 1e-8

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
ITEMS_TRACES_CACHE = (
    Path(DirConfig.CLUSTER_INFO_ROOT)
    / "disk_items_and_aligned_bandwidth_traces.joblib"
)
EMBEDDING_CACHE = (
    Path(DirConfig.CLUSTER_INFO_ROOT)
    / "trace_cluster_classifier_description_embeddings.joblib"
)


@dataclass(frozen=True)
class SemanticCalibration:
    mean: float
    std: float
    sample_count: int

    def zscore(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / max(self.std, EPSILON)


class SphericalKMeans:
    """K-Means on unit-length trace directions."""

    def __init__(
        self,
        n_clusters: int = N_TRACE_CLUSTERS,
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
        self, normalized_shapes: np.ndarray, seed: int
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
            if previous_labels is not None and np.array_equal(
                labels, previous_labels
            ):
                break

            new_centers = np.empty_like(centers)
            weakest_order = np.argsort(similarities.max(axis=1))
            replacement_position = 0
            for cluster_id in range(self.n_clusters):
                members = normalized_shapes[labels == cluster_id]
                if len(members):
                    center_sum = members.sum(axis=0)
                    norm = float(np.linalg.norm(center_sum))
                    if norm > EPSILON:
                        new_centers[cluster_id] = center_sum / norm
                        continue
                new_centers[cluster_id] = normalized_shapes[
                    weakest_order[replacement_position]
                ]
                replacement_position += 1

            center_shift = float(
                np.max(np.linalg.norm(new_centers - centers, axis=1))
            )
            centers = new_centers
            previous_labels = labels
            if center_shift <= self.tol:
                break

        similarities = normalized_shapes @ centers.T
        labels = np.argmax(similarities, axis=1)
        objective = float(
            similarities[np.arange(len(normalized_shapes)), labels].sum()
        )
        return labels, centers, objective, iteration

    def fit(self, shapes: np.ndarray) -> "SphericalKMeans":
        normalized = row_l2_normalize(np.asarray(shapes, dtype=np.float32))
        seed_generator = np.random.default_rng(self.random_state)
        best: tuple[np.ndarray, np.ndarray, float, int] | None = None
        for _ in range(self.n_init):
            seed = int(seed_generator.integers(0, np.iinfo(np.int32).max))
            result = self._fit_once(normalized, seed)
            if best is None or result[2] > best[2]:
                best = result
        if best is None:
            raise RuntimeError("SphericalKMeans failed to initialize")
        self.labels_, self.cluster_centers_, self.objective_, self.n_iter_ = best
        return self

    def fit_predict(self, shapes: np.ndarray) -> np.ndarray:
        return self.fit(shapes).labels_

    def predict(self, shapes: np.ndarray) -> np.ndarray:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("SphericalKMeans must be fitted before predict")
        normalized = row_l2_normalize(np.asarray(shapes, dtype=np.float32))
        return np.argmax(normalized @ self.cluster_centers_.T, axis=1)


def row_l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, EPSILON)


def row_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    means = values.mean(axis=1, keepdims=True)
    standard_deviations = values.std(axis=1, keepdims=True, ddof=0)
    return (
        (values - means) / np.maximum(standard_deviations, EPSILON)
    ).astype(np.float32)


def fold_and_resample_traces(traces: np.ndarray) -> np.ndarray:
    """Convert complete 5-minute weeks to eight mean time-of-day bins."""
    traces = np.asarray(traces)
    expected_length = DAYS_PER_WEEK * RAW_SLOTS_PER_DAY
    if traces.ndim != 2 or traces.shape[1] != expected_length:
        raise ValueError(
            "TIDAL requires a [disk, 2016] aligned trace matrix, got "
            f"{traces.shape}"
        )
    if not np.isfinite(traces).all() or np.any(traces < 0):
        raise ValueError("TIDAL traces must be finite and non-negative")
    daily = traces.reshape(
        len(traces), DAYS_PER_WEEK, RAW_SLOTS_PER_DAY
    ).mean(axis=1, dtype=np.float32)
    return daily.reshape(
        len(daily), TRACE_SLOTS_PER_DAY, TRACE_WINDOW_STEPS
    ).mean(axis=2, dtype=np.float32)


def trace_statistics(
    resampled_traces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    stable = np.asarray(resampled_traces, dtype=np.float64)
    means = stable.mean(axis=1)
    standard_deviations = stable.std(axis=1, ddof=0)
    cvs = np.divide(
        standard_deviations,
        means,
        out=np.zeros_like(standard_deviations),
        where=means > EPSILON,
    )
    shapes = np.divide(
        stable - means[:, np.newaxis],
        standard_deviations[:, np.newaxis],
        out=np.zeros_like(stable),
        where=standard_deviations[:, np.newaxis] > EPSILON,
    ).astype(np.float32)
    return means.astype(np.float64), cvs.astype(np.float64), shapes


def prototype_centers_from_labels(
    shapes: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    centers = []
    for cluster_id in range(N_TRACE_CLUSTERS):
        members = shapes[labels == cluster_id]
        if not len(members):
            raise RuntimeError(f"TIDAL trace cluster {cluster_id} is empty")
        centers.append(members.mean(axis=0))
    raw_centers = np.asarray(centers, dtype=np.float32)
    standard_deviations = raw_centers.std(axis=1, ddof=0)
    if np.any(standard_deviations <= EPSILON):
        invalid = np.flatnonzero(standard_deviations <= EPSILON).tolist()
        raise RuntimeError(
            "TIDAL produced near-constant prototypes: " f"{invalid}"
        )
    return row_zscore(raw_centers)


def estimate_semantic_calibration(
    embeddings: np.ndarray,
    pair_count: int,
    random_state: int,
) -> SemanticCalibration:
    if len(embeddings) < 2:
        raise ValueError("semantic calibration requires at least two disks")
    rng = np.random.default_rng(random_state)
    left = rng.integers(0, len(embeddings), size=pair_count)
    right = rng.integers(0, len(embeddings) - 1, size=pair_count)
    right += right >= left
    similarities = np.einsum(
        "ij,ij->i", embeddings[left], embeddings[right], optimize=True
    )
    return SemanticCalibration(
        mean=float(similarities.mean()),
        std=float(similarities.std(ddof=0)),
        sample_count=pair_count,
    )


def query_neighbors(
    reference_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    if k < 1 or len(reference_embeddings) < k:
        raise ValueError(
            f"cannot query k={k} from {len(reference_embeddings)} references"
        )
    index = build_hnsw_index(
        reference_embeddings,
        space="cosine",
        ef_search=max(100, 2 * k),
    )
    labels, distances = query_embedding_neighbors(index, query_embeddings, k)
    return labels.astype(np.int64), (1.0 - distances).astype(np.float32)


def query_neighbors_out_of_fold(
    embeddings: np.ndarray,
    k: int,
    folds: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    if folds < 2:
        raise ValueError("OOF neighbor generation requires at least two folds")
    smallest_reference = len(embeddings) * (folds - 1) // folds
    if smallest_reference < k:
        raise ValueError(
            f"OOF reference fold has {smallest_reference} rows, smaller than k={k}"
        )
    indices = np.empty((len(embeddings), k), dtype=np.int64)
    similarities = np.empty((len(embeddings), k), dtype=np.float32)
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fold_id, (reference, query) in enumerate(
        splitter.split(embeddings), start=1
    ):
        LOGGER.info("TIDAL OOF ANN fold %d/%d", fold_id, folds)
        local_indices, fold_similarities = query_neighbors(
            embeddings[reference], embeddings[query], k
        )
        indices[query] = reference[local_indices]
        similarities[query] = fold_similarities
    return indices, similarities


def build_neighbor_features(
    neighbor_clusters: np.ndarray,
    similarities: np.ndarray,
    calibration: SemanticCalibration,
) -> pd.DataFrame:
    count, k = similarities.shape
    logits = (
        similarities - similarities.max(axis=1, keepdims=True)
    ) / SOFTMAX_TEMPERATURE
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    similarity_zscores = calibration.zscore(similarities)
    features: dict[str, np.ndarray] = {}
    weighted_probabilities = np.zeros(
        (count, N_TRACE_CLUSTERS), dtype=np.float32
    )

    for cluster_id in range(N_TRACE_CLUSTERS):
        mask = neighbor_clusters == cluster_id
        cluster_counts = mask.sum(axis=1)
        weighted_ratio = (weights * mask).sum(axis=1)
        weighted_probabilities[:, cluster_id] = weighted_ratio
        # Each ratio family sums to one.  Drop the final coordinate to remove
        # its exact linear dependency while retaining every cluster's support
        # through the similarity features.
        if cluster_id < N_TRACE_CLUSTERS - 1:
            features[f"neighbor_cluster_{cluster_id}_count_ratio"] = (
                cluster_counts / k
            )
            features[f"neighbor_cluster_{cluster_id}_weighted_ratio"] = (
                weighted_ratio
            )
        cluster_max = np.where(mask, similarity_zscores, -np.inf).max(axis=1)
        features[f"neighbor_cluster_{cluster_id}_max_similarity_z"] = np.where(
            np.isfinite(cluster_max), cluster_max, 0.0
        )
        cluster_sum = (similarity_zscores * mask).sum(axis=1)
        features[f"neighbor_cluster_{cluster_id}_mean_similarity_z"] = np.divide(
            cluster_sum,
            cluster_counts,
            out=np.zeros(count, dtype=np.float32),
            where=cluster_counts > 0,
        )

    entropy = -np.sum(
        weighted_probabilities
        * np.log(np.maximum(weighted_probabilities, 1e-12)),
        axis=1,
    ) / np.log(N_TRACE_CLUSTERS)
    second = min(1, k - 1)
    features.update(
        {
            "neighbor_top1_cluster": neighbor_clusters[:, 0].astype(str),
            "neighbor_top2_cluster": neighbor_clusters[:, second].astype(str),
            "neighbor_top1_similarity": similarities[:, 0],
            "neighbor_top2_similarity": similarities[:, second],
            "neighbor_top1_top2_margin": (
                similarities[:, 0] - similarities[:, second]
            ),
            "neighbor_cluster_entropy": entropy,
            "neighbor_top5_similarity_mean": similarities[
                :, : min(5, k)
            ].mean(axis=1),
            "neighbor_topk_similarity_std": similarities.std(axis=1),
            "neighbor_topk_similarity_min": similarities.min(axis=1),
        }
    )
    return pd.DataFrame(features)


def config_features(items: pd.DataFrame) -> pd.DataFrame:
    required = NUMERIC_CONFIG_FEATURES + CATEGORICAL_CONFIG_FEATURES
    missing = [column for column in required if column not in items]
    if missing:
        raise ValueError(f"TIDAL items miss configuration columns: {missing}")
    result = items[required].reset_index(drop=True).copy()
    for column in NUMERIC_CONFIG_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in CATEGORICAL_CONFIG_FEATURES:
        result[column] = result[column].fillna("missing").astype(str)
    return result


def classifier_features(
    items: pd.DataFrame, neighbor_features: pd.DataFrame
) -> pd.DataFrame:
    return pd.concat(
        [config_features(items), neighbor_features.reset_index(drop=True)],
        axis=1,
    )


def amplitude_features(
    items: pd.DataFrame,
    nearest_means: np.ndarray,
    nearest_cvs: np.ndarray,
    nearest_similarities: np.ndarray,
) -> pd.DataFrame:
    result = config_features(items)
    result["nearest_train_mean"] = nearest_means
    result["nearest_train_cv"] = nearest_cvs
    result["nearest_train_similarity"] = nearest_similarities
    return result


def make_preprocessor(
    feature_columns: Iterable[str], categorical_columns: Iterable[str]
) -> ColumnTransformer:
    feature_columns = list(feature_columns)
    categorical = [
        column for column in categorical_columns if column in feature_columns
    ]
    numeric = [
        column for column in feature_columns if column not in categorical
    ]
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                numeric,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent"),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )


def make_cluster_classifier(
    feature_columns: Iterable[str], random_state: int
) -> Pipeline:
    categorical = CATEGORICAL_CONFIG_FEATURES + CATEGORICAL_NEIGHBOR_FEATURES
    return Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(feature_columns, categorical),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=600,
                    max_depth=20,
                    max_features="sqrt",
                    min_samples_leaf=5,
                    class_weight=None,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def make_amplitude_regressor(
    feature_columns: Iterable[str], random_state: int
) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocessor",
                make_preprocessor(
                    feature_columns, CATEGORICAL_CONFIG_FEATURES
                ),
            ),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=400,
                    max_depth=20,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def reconstruct_trace_vectors(
    prototype_centers: np.ndarray,
    predicted_clusters: np.ndarray,
    predicted_means: np.ndarray,
    predicted_cvs: np.ndarray,
) -> np.ndarray:
    shapes = prototype_centers[predicted_clusters]
    means = np.maximum(np.asarray(predicted_means, dtype=np.float64), 0.0)
    cvs = np.maximum(np.asarray(predicted_cvs, dtype=np.float64), 0.0)
    raw = means[:, np.newaxis] * (1.0 + cvs[:, np.newaxis] * shapes)
    clipped = np.maximum(raw, 0.0)
    clipped_means = clipped.mean(axis=1)
    scale = np.divide(
        means,
        clipped_means,
        out=np.zeros_like(means),
        where=clipped_means > EPSILON,
    )
    reconstructed = clipped * scale[:, np.newaxis]
    if not np.isfinite(reconstructed).all():
        raise FloatingPointError("TIDAL reconstructed NaN/inf trace values")
    return reconstructed.astype(np.float64)


def description_fingerprint(items: pd.DataFrame) -> str:
    descriptions = items["description"].fillna("").astype(str)
    hashes = pd.util.hash_pandas_object(descriptions, index=False).to_numpy()
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class TIDAL(BaseAlgorithm):
    """Trace-shape-aware disk allocation with a fixed labeled ANN index."""

    BUNDLE_FILENAME = "tidal_bundle.pkl"

    def __init__(
        self,
        *,
        scheduling_method: str = "min_peak_utilization",
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_batch_size: int = 512,
        embedding_device: str | None = None,
        **kwargs,
    ) -> None:
        if scheduling_method not in SCHEDULING_METHODS:
            raise ValueError(
                f"unsupported TIDAL scheduling method: {scheduling_method}"
            )
        self.scheduling_method = scheduling_method
        self.embedding_model = embedding_model
        self.embedding_batch_size = embedding_batch_size
        self.embedding_device = embedding_device
        self._all_items: pd.DataFrame | None = None
        self._labeled_indices: np.ndarray | None = None
        self._pending_indices: np.ndarray | None = None
        self._runtime_bundle: dict[str, Any] | None = None
        self._prepared_items: pd.DataFrame | None = None
        self._prediction_diagnostic: dict[str, int] | None = None

        super().__init__("TIDAL", **kwargs)
        self._all_items = self.dataset_all_items
        self._labeled_indices = self.dataset_train_indices
        self._pending_indices = self.dataset_placement_indices
        self.output_dir = (
            Path(DirConfig.TIDAL_DIR)
            / self.experiment_id
            / self.scheduling_method
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def model_dir(self) -> Path:
        path = (
            Path(DirConfig.MODEL_DIR) / self.algorithm_name / self.experiment_id
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def bundle_path(self) -> Path:
        return self.model_dir / self.BUNDLE_FILENAME

    def reset_state(self) -> None:
        super().reset_state()
        self.predicted_warehouse_trace = np.zeros(
            (self.warehouse_number, TRACE_SLOTS_PER_DAY), dtype=np.float64
        )
        self.rejected_by_capacity = 0

    def _load_cached_training_traces(self) -> np.ndarray:
        if not ITEMS_TRACES_CACHE.exists():
            raise FileNotFoundError(
                f"missing {ITEMS_TRACES_CACHE}; run "
                "src/motivation/build_trace_cluster_data_cache.py first"
            )
        cached_items, cached_traces = joblib.load(
            ITEMS_TRACES_CACHE, mmap_mode="r"
        )
        cached_keys = pd.Index(entity_keys(cached_items))
        if cached_keys.has_duplicates:
            duplicates = cached_keys[cached_keys.duplicated()].unique()[:10]
            raise ValueError(
                "trace cache contains duplicate composite disk identities: "
                f"{duplicates.tolist()}"
            )
        positions = cached_keys.get_indexer(entity_keys(self.train_items))
        if np.any(positions < 0):
            missing = entity_keys(self.train_items)[positions < 0][:10]
            raise KeyError(
                "training disks are absent from the packed trace cache: "
                f"{missing.tolist()}"
            )
        return np.asarray(cached_traces[positions], dtype=np.float32)

    def _load_or_compute_all_embeddings(self) -> np.ndarray:
        if self._all_items is None:
            combined = pd.concat(
                [self.train_items, self.test_items], ignore_index=True
            )
            embeddings, _ = embed_texts(
                combined["description"].fillna("").astype(str).tolist(),
                model_name=self.embedding_model,
                batch_size=self.embedding_batch_size,
                device=self.embedding_device,
            )
            return np.asarray(embeddings, dtype=np.float32)

        fingerprint = description_fingerprint(self._all_items)
        if EMBEDDING_CACHE.exists():
            cached = joblib.load(EMBEDDING_CACHE, mmap_mode="r")
            if (
                isinstance(cached, dict)
                and cached.get("model_name") == self.embedding_model
                and cached.get("description_fingerprint") == fingerprint
                and len(cached.get("embeddings", [])) == len(self._all_items)
            ):
                LOGGER.info("loading TIDAL embeddings from %s", EMBEDDING_CACHE)
                return np.asarray(cached["embeddings"], dtype=np.float32)
            LOGGER.warning("TIDAL embedding cache metadata do not match; rebuilding")

        embeddings, _ = embed_texts(
            self._all_items["description"].fillna("").astype(str).tolist(),
            model_name=self.embedding_model,
            batch_size=self.embedding_batch_size,
            device=self.embedding_device,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        EMBEDDING_CACHE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_name": self.embedding_model,
                "description_fingerprint": fingerprint,
                "embeddings": embeddings,
            },
            EMBEDDING_CACHE,
            compress=0,
        )
        return embeddings

    def _training_and_pending_embeddings(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        all_embeddings = self._load_or_compute_all_embeddings()
        if self._all_items is not None:
            assert self._labeled_indices is not None
            assert self._pending_indices is not None
            return (
                np.asarray(all_embeddings[self._labeled_indices]),
                np.asarray(all_embeddings[self._pending_indices]),
            )
        split = len(self.train_items)
        return all_embeddings[:split], all_embeddings[split:]

    def train_models(self) -> None:
        if len(self.train_items) < max(N_TRACE_CLUSTERS, N_NEIGHBOR_FOLDS):
            raise ValueError("TIDAL training set is too small")
        started = time.perf_counter()
        LOGGER.info(
            "TIDAL training stage 1/6: loading and resampling %d traces",
            len(self.train_items),
        )
        raw_traces = self._load_cached_training_traces()
        resampled = fold_and_resample_traces(raw_traces)
        train_means, train_cvs, train_shapes = trace_statistics(resampled)

        LOGGER.info("TIDAL training stage 2/6: fitting 8-cluster taxonomy")
        clusterer = SphericalKMeans(random_state=self.random_state)
        cluster_labels = clusterer.fit_predict(train_shapes).astype(np.int64)
        prototype_centers = prototype_centers_from_labels(
            train_shapes, cluster_labels
        )
        cluster_counts = np.bincount(
            cluster_labels, minlength=N_TRACE_CLUSTERS
        )
        LOGGER.info("TIDAL trace cluster counts=%s", cluster_counts.tolist())

        LOGGER.info("TIDAL training stage 3/6: loading description embeddings")
        train_embeddings, pending_embeddings = (
            self._training_and_pending_embeddings()
        )
        if len(train_embeddings) != len(self.train_items):
            raise RuntimeError("TIDAL embedding and training-item counts differ")

        LOGGER.info("TIDAL training stage 4/6: generating OOF ANN features")
        neighbor_indices, similarities = query_neighbors_out_of_fold(
            train_embeddings,
            N_NEIGHBORS,
            N_NEIGHBOR_FOLDS,
            self.random_state,
        )
        calibration = estimate_semantic_calibration(
            train_embeddings,
            CALIBRATION_PAIR_COUNT,
            self.random_state,
        )
        neighbor_frame = build_neighbor_features(
            cluster_labels[neighbor_indices], similarities, calibration
        )
        cluster_x = classifier_features(self.train_items, neighbor_frame)

        LOGGER.info("TIDAL training stage 5/6: fitting classifier and regressors")
        classifier = make_cluster_classifier(cluster_x.columns, self.random_state)
        classifier.fit(cluster_x, cluster_labels)

        nearest = neighbor_indices[:, 0]
        amplitude_x = amplitude_features(
            self.train_items,
            train_means[nearest],
            train_cvs[nearest],
            similarities[:, 0],
        )
        mean_regressor = make_amplitude_regressor(
            amplitude_x.columns, self.random_state
        )
        cv_regressor = make_amplitude_regressor(
            amplitude_x.columns, self.random_state + 1
        )
        mean_regressor.fit(amplitude_x, np.log1p(train_means))
        cv_regressor.fit(amplitude_x, np.log1p(train_cvs))

        bundle: dict[str, Any] = {
            "version": 1,
            "clusterer": clusterer,
            "prototype_centers": prototype_centers,
            "cluster_counts": cluster_counts,
            "cluster_classifier": classifier,
            "mean_regressor": mean_regressor,
            "cv_regressor": cv_regressor,
            "semantic_calibration": calibration,
            "reference_embeddings": np.asarray(
                train_embeddings, dtype=np.float32
            ).copy(),
            "reference_cluster_labels": cluster_labels,
            "reference_means": train_means,
            "reference_cvs": train_cvs,
            "reference_entity_keys": entity_keys(self.train_items),
            "embedding_model": self.embedding_model,
            "random_state": self.random_state,
            "configuration": self.model_configuration(),
        }
        save_pickle_bundle({self.bundle_path: bundle})
        self._runtime_bundle = bundle
        self._write_training_outputs(
            bundle,
            train_shapes,
            pending_embeddings,
            started,
        )
        LOGGER.info(
            "TIDAL training completed in %.3f seconds; bundle=%s",
            time.perf_counter() - started,
            self.bundle_path,
        )

    def _write_training_outputs(
        self,
        bundle: dict[str, Any],
        train_shapes: np.ndarray,
        pending_embeddings: np.ndarray,
        started: float,
    ) -> None:
        prototype_centers = bundle["prototype_centers"]
        pd.DataFrame(
            prototype_centers,
            index=pd.Index(range(N_TRACE_CLUSTERS), name="cluster_id"),
            columns=[f"time_slot_{slot}" for slot in range(TRACE_SLOTS_PER_DAY)],
        ).assign(cluster_count=bundle["cluster_counts"]).to_csv(
            self.model_dir / "prototype_centers.csv"
        )

        if self._all_items is not None:
            split = pd.DataFrame(
                {
                    "entity_key": entity_keys(self._all_items),
                    "partition": "unused",
                }
            )
            assert self._labeled_indices is not None
            assert self._pending_indices is not None
            split.loc[self._labeled_indices, "partition"] = "training"
            split.loc[self._pending_indices, "partition"] = "placement"
            split.to_csv(self.model_dir / "data_split.csv", index=False)

        metrics: dict[str, Any] = {
            "training_seconds": time.perf_counter() - started,
            "training_disks": len(self.train_items),
            "pending_disks": len(self.test_items),
            "configuration": self.model_configuration(),
        }
        if len(self.test_items) and len(pending_embeddings):
            LOGGER.info("TIDAL training stage 6/6: evaluating pending pool")
            predictions, diagnostic = self._predict_from_bundle(
                self.test_items, pending_embeddings, bundle
            )
            pending_traces = self._cached_traces_for_items(self.test_items)
            pending_resampled = fold_and_resample_traces(pending_traces)
            true_means, true_cvs, true_shapes = trace_statistics(
                pending_resampled
            )
            true_clusters = bundle["clusterer"].predict(true_shapes)
            predicted_clusters = predictions["predicted_cluster"].to_numpy(
                dtype=np.int64
            )
            predicted_traces = np.stack(predictions["pre_trace_vector"])
            trace_cosine_numerator = np.einsum(
                "ij,ij->i",
                pending_resampled,
                predicted_traces,
                optimize=True,
            )
            trace_cosines = trace_cosine_numerator / np.maximum(
                np.linalg.norm(pending_resampled, axis=1)
                * np.linalg.norm(predicted_traces, axis=1),
                EPSILON,
            )
            shape_cosines = np.einsum(
                "ij,ij->i",
                true_shapes,
                prototype_centers[predicted_clusters],
                optimize=True,
            ) / np.maximum(
                np.linalg.norm(true_shapes, axis=1)
                * np.linalg.norm(
                    prototype_centers[predicted_clusters], axis=1
                ),
                EPSILON,
            )
            metrics.update(
                {
                    "cluster_accuracy": float(
                        accuracy_score(true_clusters, predicted_clusters)
                    ),
                    "cluster_balanced_accuracy": float(
                        balanced_accuracy_score(
                            true_clusters, predicted_clusters
                        )
                    ),
                    "cluster_macro_f1": float(
                        f1_score(
                            true_clusters,
                            predicted_clusters,
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "hard_shape_cosine_mean": float(shape_cosines.mean()),
                    "mean_mae": float(
                        mean_absolute_error(
                            true_means, predictions["predicted_mean"]
                        )
                    ),
                    "mean_rmse": float(
                        mean_squared_error(
                            true_means,
                            predictions["predicted_mean"],
                        )
                        ** 0.5
                    ),
                    "mean_r2": float(
                        r2_score(true_means, predictions["predicted_mean"])
                    ),
                    "cv_mae": float(
                        mean_absolute_error(
                            true_cvs, predictions["predicted_cv"]
                        )
                    ),
                    "cv_rmse": float(
                        mean_squared_error(
                            true_cvs, predictions["predicted_cv"]
                        )
                        ** 0.5
                    ),
                    "cv_r2": float(
                        r2_score(true_cvs, predictions["predicted_cv"])
                    ),
                    "trace_rmse": float(
                        np.sqrt(np.mean((pending_resampled - predicted_traces) ** 2))
                    ),
                    "trace_cosine_mean": float(trace_cosines.mean()),
                    "mean_correction_count": int(
                        diagnostic["mean_correction_count"]
                    ),
                }
            )
        atomic_write_json(self.model_dir / "training_metrics.json", metrics)

    def _cached_traces_for_items(self, items: pd.DataFrame) -> np.ndarray:
        cached_items, cached_traces = joblib.load(
            ITEMS_TRACES_CACHE, mmap_mode="r"
        )
        cache_index = pd.Index(entity_keys(cached_items))
        positions = cache_index.get_indexer(entity_keys(items))
        if np.any(positions < 0):
            raise KeyError("pending disks are absent from the packed trace cache")
        return np.asarray(cached_traces[positions], dtype=np.float32)

    def model_configuration(self) -> dict[str, Any]:
        return {
            "trace_period": "day",
            "window_minutes": TRACE_WINDOW_MINUTES,
            "aggregation": "mean",
            "normalization": "zscore",
            "n_clusters": N_TRACE_CLUSTERS,
            "cluster_method": "spherical_kmeans",
            "neighbors": N_NEIGHBORS,
            "neighbor_folds": N_NEIGHBOR_FOLDS,
            "softmax_temperature": SOFTMAX_TEMPERATURE,
            "dataset_id": self.dataset_id,
            "experiment_id": self.experiment_id,
            "dataset_mode": self.dataset_mode,
            "training_disks": len(self.train_items),
            "placement_disks": len(self.test_items),
            "split_random_state": self.dataset_split_random_state,
            "estimator_random_state": self.random_state,
            "embedding_model": self.embedding_model,
            "shape_output": "hard_prototype",
            "amplitude_targets": ["mean", "cv"],
            "amplitude_target_transform": "log1p",
            "safety_upper_bound": False,
            "low_confidence_fallback": False,
            "ann_online_update": False,
        }

    def load_models(self, *, retrain: bool = False) -> dict[str, Any]:
        if retrain or not self.bundle_path.exists():
            self.train_models()
        try:
            bundle = load_pickle(self.bundle_path)
            self._validate_bundle(bundle)
        except Exception:
            if retrain or not self.bundle_path.exists():
                raise
            LOGGER.exception("TIDAL bundle is invalid; retraining once")
            self.train_models()
            bundle = load_pickle(self.bundle_path)
            self._validate_bundle(bundle)
        self._runtime_bundle = bundle
        return bundle

    def _validate_bundle(self, bundle: Any) -> None:
        required = {
            "clusterer",
            "prototype_centers",
            "cluster_classifier",
            "mean_regressor",
            "cv_regressor",
            "semantic_calibration",
            "reference_embeddings",
            "reference_cluster_labels",
            "reference_means",
            "reference_cvs",
            "reference_entity_keys",
            "embedding_model",
        }
        if not isinstance(bundle, dict) or not required.issubset(bundle):
            raise ValueError("TIDAL bundle is missing required artifacts")
        if bundle["embedding_model"] != self.embedding_model:
            raise ValueError("TIDAL bundle uses a different embedding model")
        reference_count = len(bundle["reference_embeddings"])
        for name in (
            "reference_cluster_labels",
            "reference_means",
            "reference_cvs",
            "reference_entity_keys",
        ):
            if len(bundle[name]) != reference_count:
                raise ValueError(f"TIDAL bundle has inconsistent {name}")
        if not np.array_equal(
            np.asarray(bundle["reference_entity_keys"], dtype=object),
            entity_keys(self.train_items),
        ):
            raise ValueError(
                "TIDAL labeled-index identities differ from the trained bundle"
            )

    def _pending_embeddings(self) -> np.ndarray:
        if self._all_items is not None:
            all_embeddings = self._load_or_compute_all_embeddings()
            assert self._pending_indices is not None
            return np.asarray(all_embeddings[self._pending_indices])
        embeddings, _ = embed_texts(
            self.test_items["description"].fillna("").astype(str).tolist(),
            model_name=self.embedding_model,
            batch_size=self.embedding_batch_size,
            device=self.embedding_device,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def _predict_from_bundle(
        self,
        items: pd.DataFrame,
        query_embeddings: np.ndarray,
        bundle: dict[str, Any],
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        reference_embeddings = bundle["reference_embeddings"]
        neighbor_indices, similarities = query_neighbors(
            reference_embeddings, query_embeddings, N_NEIGHBORS
        )
        neighbor_clusters = bundle["reference_cluster_labels"][
            neighbor_indices
        ]
        neighbor_frame = build_neighbor_features(
            neighbor_clusters,
            similarities,
            bundle["semantic_calibration"],
        )
        cluster_x = classifier_features(items, neighbor_frame)
        predicted_clusters = np.asarray(
            bundle["cluster_classifier"].predict(cluster_x), dtype=np.int64
        )
        probabilities = np.asarray(
            bundle["cluster_classifier"].predict_proba(cluster_x),
            dtype=np.float64,
        )

        nearest = neighbor_indices[:, 0]
        amplitude_x = amplitude_features(
            items,
            bundle["reference_means"][nearest],
            bundle["reference_cvs"][nearest],
            similarities[:, 0],
        )
        predicted_means = np.maximum(
            np.expm1(bundle["mean_regressor"].predict(amplitude_x)), 0.0
        )
        predicted_cvs = np.maximum(
            np.expm1(bundle["cv_regressor"].predict(amplitude_x)), 0.0
        )
        prototype_centers = bundle["prototype_centers"]
        raw_traces = predicted_means[:, np.newaxis] * (
            1.0
            + predicted_cvs[:, np.newaxis]
            * prototype_centers[predicted_clusters]
        )
        correction_count = int(np.any(raw_traces < 0, axis=1).sum())
        predicted_traces = reconstruct_trace_vectors(
            prototype_centers,
            predicted_clusters,
            predicted_means,
            predicted_cvs,
        )

        result = items.reset_index(drop=True).copy()
        result["predicted_cluster"] = predicted_clusters
        result["predicted_cluster_confidence"] = probabilities.max(axis=1)
        result["predicted_mean"] = predicted_means
        result["predicted_cv"] = predicted_cvs
        result["nearest_train_similarity"] = similarities[:, 0]
        reference_keys = bundle["reference_entity_keys"]
        result["nearest_train_entity"] = reference_keys[nearest]
        result["pre_trace_vector"] = list(predicted_traces)
        for slot in range(TRACE_SLOTS_PER_DAY):
            result[f"predicted_trace_slot_{slot}"] = predicted_traces[:, slot]
        return result, {"mean_correction_count": correction_count}

    def load_and_preprocess_items(self) -> pd.DataFrame:
        if self._prepared_items is not None:
            LOGGER.info(
                "reusing predictions for %d pending disks",
                len(self._prepared_items),
            )
            self._write_prediction_outputs(
                self._prepared_items,
                self._prediction_diagnostic or {},
            )
            return self._prepared_items.copy(deep=False)
        bundle = self.load_models()
        LOGGER.info(
            "predicting %d pending disks from fixed labeled ANN index",
            len(self.test_items),
        )
        result, diagnostic = self._predict_from_bundle(
            self.test_items, self._pending_embeddings(), bundle
        )
        self._prepared_items = result
        self._prediction_diagnostic = diagnostic
        self._write_prediction_outputs(result, diagnostic)
        return result.copy(deep=False)

    def _write_prediction_outputs(
        self,
        result: pd.DataFrame,
        diagnostic: dict[str, int],
    ) -> None:
        result.drop(columns=["pre_trace_vector"]).to_csv(
            self.output_dir / "items_predict.csv", index=False
        )
        atomic_write_json(
            self.output_dir / "prediction_diagnostics.json",
            {
                **diagnostic,
                "pending_disks": len(result),
                "scheduling_method": self.scheduling_method,
            },
        )

    def reuse_predictions_from(self, other: "TIDAL") -> None:
        """Share immutable per-disk predictions across policy-only runs."""
        if other._prepared_items is None:
            raise ValueError("source TIDAL instance has no prepared predictions")
        if not np.array_equal(
            entity_keys(self.test_items), entity_keys(other.test_items)
        ):
            raise ValueError("cannot share predictions across different pending pools")
        self._prepared_items = other._prepared_items
        self._prediction_diagnostic = other._prediction_diagnostic

    def select_warehouse(self, item: pd.Series) -> int:
        disk_capacity = float(item["disk_capacity"])
        capacity_after = (
            self.warehouses_resource_allocated[:, 0] + disk_capacity
        )
        capacity_mask = capacity_after <= self.warehouses_max[:, 0]
        eligible = np.flatnonzero(capacity_mask)
        if not len(eligible):
            self.rejected_by_capacity += 1
            return -1

        disk_trace = np.asarray(item["pre_trace_vector"], dtype=np.float64)
        if disk_trace.shape != (TRACE_SLOTS_PER_DAY,):
            raise ValueError(
                "TIDAL predicted trace must have shape "
                f"({TRACE_SLOTS_PER_DAY},), got {disk_trace.shape}"
            )
        if not np.isfinite(disk_trace).all() or np.any(disk_trace < 0):
            raise ValueError("TIDAL predicted trace must be finite and non-negative")

        before = self.predicted_warehouse_trace[eligible]
        after = before + disk_trace[np.newaxis, :]
        bandwidth_limits = self.warehouses_max[eligible, 1, np.newaxis]
        before_utilization = before / bandwidth_limits
        after_utilization = after / bandwidth_limits

        if self.scheduling_method == "min_peak_utilization":
            primary_score = after_utilization.max(axis=1)
        else:
            primary_score = after_utilization.var(axis=1) - before_utilization.var(
                axis=1
            )

        mean_utilization = after_utilization.mean(axis=1)
        capacity_utilization = (
            capacity_after[eligible] / self.warehouses_max[eligible, 0]
        )
        # np.lexsort uses the final key as the primary key.  Warehouse ID is
        # the final deterministic tie-breaker after mean and capacity load.
        order = np.lexsort(
            (
                eligible,
                capacity_utilization,
                mean_utilization,
                np.round(primary_score, decimals=12),
            )
        )
        return int(eligible[order[0]])

    def additional_state_update(
        self, selected_warehouse: int, item: pd.Series
    ) -> None:
        self.predicted_warehouse_trace[selected_warehouse] += np.asarray(
            item["pre_trace_vector"], dtype=np.float64
        )

    def evaluate_warehouses(self) -> dict[str, Any]:
        metrics = super().evaluate_warehouses()
        predicted_utilization = self.predicted_warehouse_trace / (
            self.warehouses_max[:, 1, np.newaxis]
        )
        metrics.update(
            {
                "scheduling_method": self.scheduling_method,
                "rejected_by_capacity": int(self.rejected_by_capacity),
                "predicted_peak_utilization_by_warehouse": predicted_utilization.max(
                    axis=1
                ).tolist(),
                "predicted_mean_utilization_by_warehouse": predicted_utilization.mean(
                    axis=1
                ).tolist(),
                "predicted_warehouse_trace": self.predicted_warehouse_trace.tolist(),
            }
        )
        return metrics
