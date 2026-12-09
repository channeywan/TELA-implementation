from __future__ import annotations

import argparse
import hashlib
import itertools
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
from scipy.optimize import nnls
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DirConfig
from data.text_embadding import embed_texts
from motivation import trace_cluster_shape_classifier_sweep as workflow


LOGGER = logging.getLogger(__name__)

# This script deliberately keeps the trace clustering configuration fixed.  The
# classification search must not silently change the meaning of its target.
FIXED_CLUSTER_CONFIG: dict[str, Any] = {
    "cluster_method": "spherical_kmeans",
    "n_clusters": 8,
    "window_minutes": 180,
    "aggregation": "mean",
    "normalization": "zscore",
    "trace_period": "day",
}

SOFT_SHAPE_CONFIG: dict[str, str] = {
    "prototype_normalization": "per-prototype zscore (ddof=0)",
    "final_soft_shape_normalization": "per-sample zscore (ddof=0)",
    "near_constant_soft_shape_fallback": "predicted hard prototype",
}

DEFAULT_OUTPUT_DIR = (
    Path(DirConfig.MOTIVATION_DIR) / "trace_cluster_classifier_tuning"
)
DEFAULT_EMBEDDING_CACHE = (
    Path(DirConfig.CLUSTER_INFO_ROOT)
    / "trace_cluster_classifier_description_embeddings.joblib"
)

MODEL_CHOICES = (
    "decision_tree",
    "random_forest",
    "extra_trees",
    "logistic",
    "lightgbm",
)

FEATURE_GROUPS = (
    "config",
    "weighted_ratio",
    "cluster_max_similarity",
    "cluster_mean_similarity",
    "rank_cluster",
    "rank_similarity",
    "rank_margin",
    "global_summary",
)

RANK_AND_GLOBAL_FEATURE_GROUPS = (
    "rank_cluster",
    "rank_similarity",
    "rank_margin",
    "global_summary",
)

# Named feature sets make ablation results easy to describe in a paper.  Add a
# new preset here when a different combination is needed.
FEATURE_SET_PRESETS: dict[str, tuple[str, ...]] = {
    "all": FEATURE_GROUPS,
    "neighbor_only": tuple(group for group in FEATURE_GROUPS if group != "config"),
    "config_only": ("config",),
    "distribution": ("config","weighted_ratio", ),
    "similarity": (
        "config",
        "cluster_max_similarity",
        "cluster_mean_similarity",
        *RANK_AND_GLOBAL_FEATURE_GROUPS,
    ),
    "no_weighted_ratio": tuple(
        group for group in FEATURE_GROUPS if group != "weighted_ratio"
    ),
    "no_cluster_similarity": tuple(
        group
        for group in FEATURE_GROUPS
        if group not in {"cluster_max_similarity", "cluster_mean_similarity"}
    ),
    "no_global_similarity": tuple(
        group
        for group in FEATURE_GROUPS
        if group not in RANK_AND_GLOBAL_FEATURE_GROUPS
    ),
    "no_rank_cluster": tuple(
        group for group in FEATURE_GROUPS if group != "rank_cluster"
    ),
    "no_rank_similarity": tuple(
        group for group in FEATURE_GROUPS if group != "rank_similarity"
    ),
    "no_rank_margin": tuple(
        group for group in FEATURE_GROUPS if group != "rank_margin"
    ),
    "no_global_summary": tuple(
        group for group in FEATURE_GROUPS if group != "global_summary"
    ),
}


# These grids are intentionally plain dictionaries so that the commonly tuned
# candidates can be edited without touching the search loop.  A JSON file passed
# through --parameter-grid-json replaces these built-in grids.
QUICK_PARAMETER_GRIDS: dict[str, dict[str, list[Any]]] = {
    "decision_tree": {
        "criterion": ["gini"],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [20, 50],
        "max_features": [None],
        "class_weight": ["balanced"],
    },
    "random_forest": {
        "n_estimators": [300],
        "max_depth": [12, None],
        "min_samples_leaf": [5, 20],
        "max_features": ["sqrt"],
        "class_weight": ["balanced_subsample"],
    },
    "extra_trees": {
        "n_estimators": [300],
        "max_depth": [12, None],
        "min_samples_leaf": [5, 20],
        "max_features": ["sqrt"],
        "class_weight": ["balanced"],
    },
    "logistic": {
        "C": [0.1, 1.0, 10.0],
        "class_weight": ["balanced"],
    },
    "lightgbm": {
        "n_estimators": [400],
        "learning_rate": [0.05],
        "num_leaves": [15, 31],
        "max_depth": [-1],
        "min_child_samples": [20, 50],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
        "class_weight": ["balanced"],
    },
}

FULL_PARAMETER_GRIDS: dict[str, dict[str, list[Any]]] = {
    "decision_tree": {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 6, 8, 10, 14, None],
        "min_samples_leaf": [5, 10, 20, 50, 100],
        "max_features": [None, "sqrt", 0.7],
        "class_weight": [None, "balanced"],
    },
    "random_forest": {
        "n_estimators": [300, 600, 1000],
        "max_depth": [None],
        "min_samples_leaf": [2, 5, 10, 20, 50],
        "max_features": ["sqrt", 0.5, 0.8],
        "class_weight": [None],
    },
    "extra_trees": {
        "n_estimators": [300, 600],
        "max_depth": [8, 12, 20, None],
        "min_samples_leaf": [2, 5, 10, 20, 50],
        "max_features": ["sqrt", 0.5, 0.8],
        "class_weight": [None, "balanced"],
    },
    "logistic": {
        "C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "class_weight": [None, "balanced"],
    },
    "lightgbm": {
        "n_estimators": [300, 600, 1000],
        "learning_rate": [0.02, 0.05, 0.1],
        "num_leaves": [15, 31, 63],
        "max_depth": [-1, 8, 12],
        "min_child_samples": [10, 20, 50, 100],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "class_weight": [None, "balanced"],
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tune classifiers, hyperparameters, semantic-neighbor K, and feature "
            "sets for the fixed 8-cluster/180-minute trace taxonomy."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default="random_forest",
    )
    parser.add_argument("--neighbors", type=int, nargs="+", default=[10])
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=tuple(FEATURE_SET_PRESETS),
        default=list(FEATURE_SET_PRESETS),
    )
    parser.add_argument(
        "--softmax-temperatures",
        type=float,
        nargs="+",
        default=[0.0245],
        help="candidate temperatures used by similarity-weighted cluster ratios",
    )
    parser.add_argument(
        "--search-profile",
        choices=["quick", "full"],
        default="full",
    )
    parser.add_argument(
        "--parameter-grid-json",
        type=Path,
        default=None,
        help=(
            "optional JSON object mapping each model name to a parameter grid; "
            "it replaces the selected built-in grid"
        ),
    )
    parser.add_argument(
        "--selection-metric",
        choices=[
            "balanced_accuracy",
            "macro_f1",
            "accuracy",
            "weighted_f1",
            "top2_accuracy",
            "hard_shape_cosine_mean",
            "soft_shape_cosine_mean",
        ],
        default="soft_shape_cosine_mean",
        help=(
            "validation metric used to select the final configuration; the default "
            "directly optimizes the normalized soft-shape objective"
        ),
    )
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--neighbor-folds", type=int, default=5)
    parser.add_argument("--calibration-pairs", type=int, default=100_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--device", default=None)
    parser.add_argument("--embedding-batch-size", type=int, default=512)
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=DEFAULT_EMBEDDING_CACHE,
        help="validated embedding cache reused across classification tuning runs",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--max-configurations",
        type=int,
        default=None,
        help="limit candidate fits for a smoke test; omitted means run the full grid",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def load_parameter_grids(
    profile: str,
    json_path: Path | None,
) -> dict[str, dict[str, list[Any]]]:
    if json_path is None:
        source = QUICK_PARAMETER_GRIDS if profile == "quick" else FULL_PARAMETER_GRIDS
        return {model: dict(grid) for model, grid in source.items()}
    with json_path.open("r", encoding="utf-8") as file:
        loaded = json.load(file)
    if not isinstance(loaded, dict):
        raise ValueError("parameter grid JSON must be an object keyed by model name")
    unknown = set(loaded) - set(MODEL_CHOICES)
    if unknown:
        raise ValueError(f"unknown model names in parameter grid JSON: {sorted(unknown)}")
    normalized: dict[str, dict[str, list[Any]]] = {}
    for model, grid in loaded.items():
        if not isinstance(grid, dict):
            raise ValueError(f"parameter grid for {model} must be an object")
        normalized[model] = {}
        for parameter, candidates in grid.items():
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(
                    f"parameter {model}.{parameter} must have a non-empty list"
                )
            normalized[model][parameter] = candidates
    return normalized


def feature_groups_for_columns(columns: list[str]) -> dict[str, list[str]]:
    config_columns = set(
        workflow.NUMERIC_CONFIG_FEATURES + workflow.CATEGORICAL_CONFIG_FEATURES
    )
    categorical_neighbor_columns = set(workflow.CATEGORICAL_NEIGHBOR_FEATURES)
    groups: dict[str, list[str]] = {name: [] for name in FEATURE_GROUPS}
    for column in columns:
        if column in config_columns:
            groups["config"].append(column)
        elif column in categorical_neighbor_columns:
            groups["rank_cluster"].append(column)
        elif column.endswith("_count_ratio"):
            # Intentionally excluded from the current compact feature search.
            # Its information is largely contained by weighted_ratio.
            continue
        elif column.endswith("_weighted_ratio"):
            groups["weighted_ratio"].append(column)
        elif column.endswith("_max_similarity_z"):
            groups["cluster_max_similarity"].append(column)
        elif column.endswith("_mean_similarity_z"):
            groups["cluster_mean_similarity"].append(column)
        elif column == "neighbor_cluster_entropy":
            # Entropy is a deterministic nonlinear summary of weighted_ratio
            # and is intentionally excluded from the current feature search.
            continue
        elif column in {
            "neighbor_top1_similarity",
            "neighbor_top2_similarity",
        }:
            groups["rank_similarity"].append(column)
        elif column == "neighbor_top1_top2_margin":
            groups["rank_margin"].append(column)
        elif column in {
            "neighbor_top5_similarity_mean",
            "neighbor_topk_similarity_std",
            "neighbor_topk_similarity_min",
        }:
            groups["global_summary"].append(column)
        else:
            raise ValueError(f"feature column does not belong to a known group: {column}")
    return groups


def select_feature_set(
    features: pd.DataFrame,
    feature_set: str,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    requested_groups = FEATURE_SET_PRESETS[feature_set]
    groups = feature_groups_for_columns(features.columns.tolist())
    selected = [
        column
        for group in requested_groups
        for column in groups[group]
    ]
    if not selected:
        raise RuntimeError(f"feature set {feature_set} selected no columns")
    categorical = [
        column
        for column in (
            workflow.CATEGORICAL_CONFIG_FEATURES
            + workflow.CATEGORICAL_NEIGHBOR_FEATURES
        )
        if column in selected
    ]
    numeric = [column for column in selected if column not in categorical]
    return features[selected].copy(), numeric, categorical, selected


def build_all_features(
    items: pd.DataFrame,
    neighbor_clusters: np.ndarray,
    similarities: np.ndarray,
    calibration: workflow.SemanticCalibration,
    temperature: float,
) -> pd.DataFrame:
    neighbor_features = workflow.build_neighbor_feature_frame(
        neighbor_clusters,
        similarities,
        FIXED_CLUSTER_CONFIG["n_clusters"],
        calibration,
        temperature,
    )
    features, _, _ = workflow.build_classifier_features(items, neighbor_features)
    return features


def make_classifier(
    method: str,
    parameters: dict[str, Any],
    random_state: int,
) -> Any:
    common = {"random_state": random_state}
    if method == "decision_tree":
        return DecisionTreeClassifier(**common, **parameters)
    if method == "random_forest":
        return RandomForestClassifier(n_jobs=-1, **common, **parameters)
    if method == "extra_trees":
        return ExtraTreesClassifier(n_jobs=-1, **common, **parameters)
    if method == "logistic":
        return LogisticRegression(
            max_iter=3000,
            solver="lbfgs",
            **common,
            **parameters,
        )
    if method == "lightgbm":
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise RuntimeError(
                "lightgbm was selected but is not installed in this environment"
            ) from exc
        return lgb.LGBMClassifier(
            objective="multiclass",
            n_jobs=-1,
            verbosity=-1,
            **common,
            **parameters,
        )
    raise ValueError(f"unsupported classifier: {method}")


def make_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    method: str,
    parameters: dict[str, Any],
    random_state: int,
) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median"))
        ]
        if method == "logistic":
            numeric_steps.append(("scaler", StandardScaler()))
        transformers.append(
            ("numeric", Pipeline(numeric_steps), numeric_columns)
        )
    if categorical_columns:
        transformers.append(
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
            )
        )
    preprocessor = ColumnTransformer(transformers)
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("classifier", make_classifier(method, parameters, random_state)),
        ]
    )


def row_zscore(
    values: np.ndarray,
    *,
    fallback: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Z-score every row with ddof=0 and optionally replace constant rows."""
    stable_values = np.asarray(values, dtype=np.float64)
    means = stable_values.mean(axis=1, keepdims=True)
    standard_deviations = stable_values.std(axis=1, keepdims=True, ddof=0)
    unstable = standard_deviations[:, 0] <= eps
    normalized = np.divide(
        stable_values - means,
        np.maximum(standard_deviations, eps),
    ).astype(np.float32)
    if np.any(unstable) and fallback is not None:
        fallback_values = np.asarray(fallback, dtype=np.float32)
        if fallback_values.shape != normalized.shape:
            raise ValueError(
                "z-score fallback shape does not match values: "
                f"{fallback_values.shape} != {normalized.shape}"
            )
        normalized[unstable] = fallback_values[unstable]
    return normalized, unstable


def normalize_prototype_centers(centers: np.ndarray) -> np.ndarray:
    """Remove cluster-compactness magnitude from every reconstruction center."""
    normalized, unstable = row_zscore(centers)
    if np.any(unstable):
        cluster_ids = np.flatnonzero(unstable).tolist()
        raise RuntimeError(
            "cannot z-score near-constant prototype centers: "
            f"cluster_ids={cluster_ids}"
        )
    return normalized


def ordered_class_probabilities(
    probabilities: np.ndarray,
    probability_classes: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Align classifier probability columns with prototype cluster IDs."""
    ordered = np.zeros((len(probabilities), n_clusters), dtype=np.float32)
    classes = np.asarray(probability_classes, dtype=np.int64)
    if np.any(classes < 0) or np.any(classes >= n_clusters):
        raise ValueError(f"probability classes are outside [0, {n_clusters}): {classes}")
    ordered[:, classes] = probabilities
    return ordered


def build_normalized_soft_shapes(
    probabilities: np.ndarray,
    probability_classes: np.ndarray,
    normalized_centers: np.ndarray,
    hard_predictions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix z-scored prototypes and z-score each resulting soft shape."""
    ordered_probabilities = ordered_class_probabilities(
        probabilities,
        probability_classes,
        len(normalized_centers),
    )
    raw_soft_shapes = ordered_probabilities @ normalized_centers
    normalized_soft_shapes, unstable = row_zscore(
        raw_soft_shapes,
        fallback=normalized_centers[hard_predictions],
    )
    return normalized_soft_shapes, ordered_probabilities, unstable


def oracle_normalized_soft_shapes(
    true_shapes: np.ndarray,
    normalized_centers: np.ndarray,
    oracle_hard_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find each target's best nonnegative prototype direction with NNLS."""
    center_dictionary = np.asarray(normalized_centers.T, dtype=np.float64)
    weights = np.zeros(
        (len(true_shapes), len(normalized_centers)),
        dtype=np.float32,
    )
    zero_weight_rows = np.zeros(len(true_shapes), dtype=bool)
    for row_index, true_shape in enumerate(true_shapes):
        coefficients, _ = nnls(
            center_dictionary,
            np.asarray(true_shape, dtype=np.float64),
        )
        coefficient_sum = float(coefficients.sum())
        if coefficient_sum <= 1e-12:
            zero_weight_rows[row_index] = True
            weights[row_index, oracle_hard_labels[row_index]] = 1.0
        else:
            weights[row_index] = coefficients / coefficient_sum
    raw_soft_shapes = weights @ normalized_centers
    normalized_soft_shapes, normalization_fallbacks = row_zscore(
        raw_soft_shapes,
        fallback=normalized_centers[oracle_hard_labels],
    )
    fallbacks = zero_weight_rows | normalization_fallbacks
    return normalized_soft_shapes, weights, fallbacks


def baseline_metric_row(
    baseline: str,
    true_shapes: np.ndarray,
    predicted_shapes: np.ndarray,
    *,
    uses_test_trace_to_predict: bool,
    true_labels: np.ndarray | None = None,
    predicted_labels: np.ndarray | None = None,
    fallback_count: int = 0,
) -> dict[str, Any]:
    """Build one comparable classification/shape baseline metric row."""
    row: dict[str, Any] = {
        "baseline": baseline,
        "uses_test_trace_to_predict": uses_test_trace_to_predict,
        "fallback_count": fallback_count,
    }
    if (true_labels is None) != (predicted_labels is None):
        raise ValueError("true and predicted baseline labels must be provided together")
    if true_labels is not None and predicted_labels is not None:
        row.update(
            {
                "accuracy": float(accuracy_score(true_labels, predicted_labels)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(true_labels, predicted_labels)
                ),
                "macro_f1": float(
                    f1_score(
                        true_labels,
                        predicted_labels,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "weighted_f1": float(
                    f1_score(
                        true_labels,
                        predicted_labels,
                        average="weighted",
                        zero_division=0,
                    )
                ),
            }
        )
    row.update(workflow.shape_reconstruction_metrics(true_shapes, predicted_shapes))
    return row


def calculate_final_test_baselines(
    test_shapes: np.ndarray,
    test_labels: np.ndarray,
    train_shapes: np.ndarray,
    train_labels: np.ndarray,
    test_neighbor_indices: np.ndarray,
    normalized_centers: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Calculate oracle and rank-1/rank-2 semantic-neighbor baselines."""
    if test_neighbor_indices.shape[1] < 2:
        raise ValueError("baseline calculation requires at least two test neighbors")

    oracle_hard_shapes = normalized_centers[test_labels]
    oracle_soft_shapes, oracle_soft_weights, oracle_soft_fallbacks = (
        oracle_normalized_soft_shapes(
            test_shapes,
            normalized_centers,
            test_labels,
        )
    )
    rows = [
        baseline_metric_row(
            "oracle_hard_shape",
            test_shapes,
            oracle_hard_shapes,
            uses_test_trace_to_predict=True,
            true_labels=test_labels,
            predicted_labels=test_labels,
        ),
        baseline_metric_row(
            "oracle_soft_shape",
            test_shapes,
            oracle_soft_shapes,
            uses_test_trace_to_predict=True,
            fallback_count=int(oracle_soft_fallbacks.sum()),
        ),
    ]

    for rank in (1, 2):
        neighbor_indices = test_neighbor_indices[:, rank - 1]
        neighbor_labels = train_labels[neighbor_indices]
        neighbor_shapes = train_shapes[neighbor_indices]
        rows.append(
            baseline_metric_row(
                f"top{rank}_semantic_neighbor_cluster",
                test_shapes,
                normalized_centers[neighbor_labels],
                uses_test_trace_to_predict=False,
                true_labels=test_labels,
                predicted_labels=neighbor_labels,
            )
        )
        rows.append(
            baseline_metric_row(
                f"top{rank}_semantic_neighbor_shape",
                test_shapes,
                neighbor_shapes,
                uses_test_trace_to_predict=False,
            )
        )
    return pd.DataFrame(rows), oracle_soft_weights


def evaluate_classifier(
    pipeline: Pipeline,
    features: pd.DataFrame,
    true_labels: np.ndarray,
    true_shapes: np.ndarray,
    centers: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    predictions = np.asarray(pipeline.predict(features), dtype=np.int64)
    probabilities = np.asarray(pipeline.predict_proba(features), dtype=np.float32)
    probability_classes = np.asarray(
        pipeline.named_steps["classifier"].classes_, dtype=np.int64
    )
    metrics = workflow.classification_metrics(
        true_labels,
        predictions,
        probabilities,
        probability_classes,
    )
    metrics.update(
        {
            f"hard_{name}": value
            for name, value in workflow.shape_reconstruction_metrics(
                true_shapes,
                centers[predictions],
            ).items()
        }
    )
    soft_shapes, ordered_probabilities, unstable = build_normalized_soft_shapes(
        probabilities,
        probability_classes,
        centers,
        predictions,
    )
    metrics.update(
        {
            f"soft_{name}": value
            for name, value in workflow.shape_reconstruction_metrics(
                true_shapes,
                soft_shapes,
            ).items()
        }
    )
    metrics["soft_shape_fallback_count"] = int(unstable.sum())
    return metrics, predictions, ordered_probabilities


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    n_clusters = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(n_clusters))
    ax.set_yticks(np.arange(n_clusters))
    ax.set_xlabel("Predicted cluster")
    ax.set_ylabel("Oracle trace cluster")
    ax.set_title(title)
    threshold = float(matrix.max()) / 2 if matrix.size else 0.0
    for row, column in itertools.product(range(n_clusters), repeat=2):
        value = matrix[row, column]
        label = (
            f"{int(value):,}"
            if np.issubdtype(matrix.dtype, np.integer)
            else f"{value:.2f}"
        )
        ax.text(
            column,
            row,
            label,
            ha="center",
            va="center",
            color="white" if value > threshold else "black",
            fontsize=8,
        )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_feature_importance(pipeline: Pipeline, output_dir: Path) -> None:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = np.asarray(preprocessor.get_feature_names_out(), dtype=object)
    if hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_, dtype=np.float64)
        importance_type = "feature_importance"
    elif hasattr(classifier, "coef_"):
        values = np.mean(np.abs(np.asarray(classifier.coef_)), axis=0)
        importance_type = "mean_absolute_coefficient"
    else:
        LOGGER.warning("selected classifier does not expose feature importance")
        return
    importance = pd.DataFrame(
        {"feature": names, importance_type: values}
    ).sort_values(importance_type, ascending=False, ignore_index=True)
    importance.to_csv(output_dir / "best_feature_importance.csv", index=False)

    displayed = importance.head(30).sort_values(importance_type)
    fig_height = max(6.0, 0.28 * len(displayed))
    fig, ax = plt.subplots(figsize=(11, fig_height))
    ax.barh(displayed["feature"], displayed[importance_type])
    ax.set_xlabel(importance_type.replace("_", " "))
    ax.set_title("Top features of the selected classifier")
    fig.tight_layout()
    fig.savefig(output_dir / "best_feature_importance.png", dpi=180)
    plt.close(fig)


def write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, default=str)


def description_fingerprint(descriptions: pd.Series) -> str:
    hashes = pd.util.hash_pandas_object(descriptions, index=False).to_numpy()
    return hashlib.sha256(hashes.tobytes()).hexdigest()


def load_or_compute_embeddings(
    items: pd.DataFrame,
    model_name: str,
    batch_size: int,
    device: str | None,
    cache_path: Path,
) -> np.ndarray:
    descriptions = items["description"].fillna("").astype(str)
    fingerprint = description_fingerprint(descriptions)
    if cache_path.exists():
        cached = joblib.load(cache_path, mmap_mode="r")
        if (
            isinstance(cached, dict)
            and cached.get("model_name") == model_name
            and cached.get("description_fingerprint") == fingerprint
            and "embeddings" in cached
            and len(cached["embeddings"]) == len(items)
        ):
            embeddings = np.asarray(cached["embeddings"])
            LOGGER.info(
                "loaded cached description embeddings with shape %s from %s",
                embeddings.shape,
                cache_path,
            )
            return embeddings
        LOGGER.warning(
            "embedding cache metadata does not match the current data/model; rebuilding %s",
            cache_path,
        )
    embeddings, _ = embed_texts(
        descriptions.tolist(),
        model_name=model_name,
        batch_size=batch_size,
        device=device,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": model_name,
            "description_fingerprint": fingerprint,
            "embeddings": embeddings,
        },
        cache_path,
        compress=0,
    )
    LOGGER.info(
        "saved description embeddings with shape %s to %s",
        embeddings.shape,
        cache_path,
    )
    return embeddings


def unique_preserving_order(values: list[Any]) -> list[Any]:
    return list(dict.fromkeys(values))


def build_candidate_specs(
    models: list[str],
    model_parameter_candidates: dict[str, list[dict[str, Any]]],
    neighbor_candidates: list[int],
    feature_sets: list[str],
    temperatures: list[float],
) -> list[dict[str, Any]]:
    """Expand the grid while removing configurations known to be identical."""
    specs: list[dict[str, Any]] = []
    temperature_sensitive_groups = {"weighted_ratio", "entropy"}
    for model in models:
        for parameters in model_parameter_candidates[model]:
            for feature_set in feature_sets:
                groups = set(FEATURE_SET_PRESETS[feature_set])
                # K and softmax temperature cannot affect config-only features.
                relevant_neighbors = (
                    neighbor_candidates if groups != {"config"} else neighbor_candidates[:1]
                )
                relevant_temperatures = (
                    temperatures
                    if groups & temperature_sensitive_groups
                    else temperatures[:1]
                )
                for k, temperature in itertools.product(
                    relevant_neighbors,
                    relevant_temperatures,
                ):
                    specs.append(
                        {
                            "model": model,
                            "parameters": parameters,
                            "neighbors": k,
                            "temperature": temperature,
                            "feature_set": feature_set,
                        }
                    )
    return specs


def validate_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not 0 < args.validation_size < 1:
        parser.error("--validation-size must be between zero and one")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between zero and one")
    if any(value < 1 for value in args.neighbors):
        parser.error("--neighbors values must be positive")
    if any(value <= 0 for value in args.softmax_temperatures):
        parser.error("--softmax-temperatures values must be positive")
    if args.neighbor_folds < 2:
        parser.error("--neighbor-folds must be at least two")
    if args.max_configurations is not None and args.max_configurations < 1:
        parser.error("--max-configurations must be positive")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    validate_arguments(parser, args)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    started = time.perf_counter()
    models = unique_preserving_order(args.models)
    neighbor_candidates = unique_preserving_order(args.neighbors)
    feature_sets = unique_preserving_order(args.feature_sets)
    temperatures = unique_preserving_order(args.softmax_temperatures)
    parameter_grids = load_parameter_grids(
        args.search_profile,
        args.parameter_grid_json,
    )
    missing_grids = [model for model in models if model not in parameter_grids]
    if missing_grids:
        parser.error(f"no parameter grid was supplied for models: {missing_grids}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output_dir / "fixed_cluster_configuration.json",
        {
            "clustering": FIXED_CLUSTER_CONFIG,
            "soft_shape": SOFT_SHAPE_CONFIG,
        },
    )
    write_json(
        args.output_dir / "parameter_grid_used.json",
        {model: parameter_grids[model] for model in models},
    )

    model_parameter_candidates = {
        model: list(ParameterGrid(parameter_grids[model])) for model in models
    }
    candidate_specs = build_candidate_specs(
        models,
        model_parameter_candidates,
        neighbor_candidates,
        feature_sets,
        temperatures,
    )
    if args.max_configurations is not None:
        candidate_specs = candidate_specs[: args.max_configurations]
    total_candidates = len(candidate_specs)
    LOGGER.info("fixed trace taxonomy: %s", FIXED_CLUSTER_CONFIG)
    LOGGER.info(
        "classification grid contains %d fits: models=%s K=%s feature_sets=%s "
        "temperatures=%s profile=%s",
        total_candidates,
        models,
        neighbor_candidates,
        feature_sets,
        temperatures,
        args.search_profile,
    )

    LOGGER.info("stage 1/6: loading data and creating train/validation/test partitions")
    items, raw_traces = workflow.load_valid_items_and_traces()
    groups = items["description"].fillna("").astype(str).to_numpy()
    outer_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    train_idx, test_idx = next(outer_splitter.split(items, groups=groups))
    train_items = items.iloc[train_idx].reset_index(drop=True)
    test_items = items.iloc[test_idx].reset_index(drop=True)
    train_groups = groups[train_idx]
    validation_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=args.validation_size,
        random_state=args.random_state + 1,
    )
    tuning_idx, validation_idx = next(
        validation_splitter.split(train_items, groups=train_groups)
    )
    tuning_items = train_items.iloc[tuning_idx].reset_index(drop=True)
    validation_items = train_items.iloc[validation_idx].reset_index(drop=True)
    LOGGER.info(
        "partition sizes: tuning_train=%d validation=%d outer_train=%d final_test=%d",
        len(tuning_idx),
        len(validation_idx),
        len(train_idx),
        len(test_idx),
    )

    LOGGER.info("stage 2/6: preparing trace shapes and fitting the fixed clusterer")
    shapes = workflow.resample_and_normalize_traces(
        raw_traces,
        FIXED_CLUSTER_CONFIG["window_minutes"],
        FIXED_CLUSTER_CONFIG["aggregation"],
        trace_period=FIXED_CLUSTER_CONFIG["trace_period"],
        normalization=FIXED_CLUSTER_CONFIG["normalization"],
    )
    train_shapes = shapes[train_idx]
    test_shapes = shapes[test_idx]
    clustering = workflow.fit_trace_clusterer(
        train_shapes,
        FIXED_CLUSTER_CONFIG["cluster_method"],
        FIXED_CLUSTER_CONFIG["n_clusters"],
        args.random_state,
    )
    train_labels = clustering.labels
    test_labels = workflow.predict_trace_clusters(clustering, test_shapes)
    validation_labels = train_labels[validation_idx]
    tuning_labels = train_labels[tuning_idx]
    prototype_centers = normalize_prototype_centers(clustering.centers)
    pd.DataFrame(
        prototype_centers,
        index=pd.Index(
            np.arange(FIXED_CLUSTER_CONFIG["n_clusters"]),
            name="cluster_id",
        ),
        columns=[f"time_slot_{index}" for index in range(prototype_centers.shape[1])],
    ).to_csv(args.output_dir / "normalized_prototype_centers.csv")
    LOGGER.info(
        "fixed cluster counts: train=%s test=%s; every reconstruction prototype "
        "was independently z-score normalized",
        np.bincount(train_labels, minlength=FIXED_CLUSTER_CONFIG["n_clusters"]).tolist(),
        np.bincount(test_labels, minlength=FIXED_CLUSTER_CONFIG["n_clusters"]).tolist(),
    )

    LOGGER.info("stage 3/6: embedding descriptions once")
    embeddings = load_or_compute_embeddings(
        items,
        model_name=args.model_name,
        batch_size=args.embedding_batch_size,
        device=args.device,
        cache_path=args.embedding_cache,
    )
    train_embeddings = embeddings[train_idx]
    test_embeddings = embeddings[test_idx]
    tuning_embeddings = train_embeddings[tuning_idx]
    validation_embeddings = train_embeddings[validation_idx]

    max_k = max(int(spec["neighbors"]) for spec in candidate_specs)
    smallest_fold_reference = len(tuning_embeddings) * (args.neighbor_folds - 1) // args.neighbor_folds
    if max_k > smallest_fold_reference:
        raise ValueError(
            f"maximum K={max_k} exceeds the smallest OOF reference set "
            f"({smallest_fold_reference})"
        )
    LOGGER.info("stage 4/6: querying tuning neighbors once at maximum K=%d", max_k)
    tuning_neighbor_indices, tuning_similarities_max = (
        workflow.neighbor_indices_out_of_fold(
            tuning_embeddings,
            max_k,
            args.neighbor_folds,
            args.random_state,
        )
    )
    validation_neighbor_indices, validation_similarities_max = (
        workflow.neighbor_indices_for_test(
            tuning_embeddings,
            validation_embeddings,
            max_k,
        )
    )
    tuning_neighbor_clusters_max = tuning_labels[tuning_neighbor_indices]
    validation_neighbor_clusters_max = tuning_labels[validation_neighbor_indices]
    tuning_calibration = workflow.estimate_semantic_calibration(
        tuning_embeddings,
        args.calibration_pairs,
        args.random_state,
    )

    LOGGER.info("stage 5/6: fitting and evaluating classification candidates")
    metrics_path = args.output_dir / "tuning_metrics.csv"
    rows: list[dict[str, Any]] = []
    experiment_id = 0
    feature_cache: dict[tuple[int, float], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for spec in candidate_specs:
        experiment_id += 1
        candidate_started = time.perf_counter()
        model = str(spec["model"])
        parameters = dict(spec["parameters"])
        k = int(spec["neighbors"])
        temperature = float(spec["temperature"])
        feature_set = str(spec["feature_set"])
        cache_key = (k, temperature)
        if cache_key not in feature_cache:
            feature_cache[cache_key] = (
                build_all_features(
                    tuning_items,
                    tuning_neighbor_clusters_max[:, :k],
                    tuning_similarities_max[:, :k],
                    tuning_calibration,
                    temperature,
                ),
                build_all_features(
                    validation_items,
                    validation_neighbor_clusters_max[:, :k],
                    validation_similarities_max[:, :k],
                    tuning_calibration,
                    temperature,
                ),
            )
        tuning_all, validation_all = feature_cache[cache_key]
        tuning_features, numeric, categorical, selected = select_feature_set(
            tuning_all,
            feature_set,
        )
        validation_features, _, _, validation_selected = select_feature_set(
            validation_all,
            feature_set,
        )
        if selected != validation_selected:
            raise RuntimeError("training and validation feature columns differ")
        LOGGER.info(
            "candidate %d/%d: model=%s K=%d temperature=%.6g "
            "feature_set=%s features=%d parameters=%s",
            experiment_id,
            total_candidates,
            model,
            k,
            temperature,
            feature_set,
            len(selected),
            parameters,
        )
        pipeline = make_pipeline(
            numeric,
            categorical,
            model,
            parameters,
            args.random_state,
        )
        pipeline.fit(tuning_features, tuning_labels)
        validation_metrics, _, _ = evaluate_classifier(
            pipeline,
            validation_features,
            validation_labels,
            train_shapes[validation_idx],
            prototype_centers,
        )
        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "model": model,
            "model_parameters": json.dumps(
                parameters,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "neighbors": k,
            "softmax_temperature": temperature,
            "feature_set": feature_set,
            "feature_count": len(selected),
            "feature_columns": ";".join(selected),
            **validation_metrics,
            "fit_seconds": time.perf_counter() - candidate_started,
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
        LOGGER.info(
            "candidate %d complete: balanced_accuracy=%.4f "
            "macro_f1=%.4f hard_shape_cosine=%.4f soft_shape_cosine=%.4f "
            "soft_fallbacks=%d elapsed=%.1fs",
            experiment_id,
            validation_metrics["balanced_accuracy"],
            validation_metrics["macro_f1"],
            validation_metrics["hard_shape_cosine_mean"],
            validation_metrics["soft_shape_cosine_mean"],
            int(validation_metrics["soft_shape_fallback_count"]),
            row["fit_seconds"],
        )
    if not rows:
        raise RuntimeError("classification search produced no results")

    tuning_metrics = pd.DataFrame(rows)
    selection_columns = unique_preserving_order(
        [args.selection_metric, "macro_f1", "balanced_accuracy"]
    )
    tuning_metrics = tuning_metrics.sort_values(
        selection_columns,
        ascending=False,
        ignore_index=True,
    )
    tuning_metrics.to_csv(metrics_path, index=False)
    best = tuning_metrics.iloc[0]
    best_parameters = json.loads(best["model_parameters"])
    LOGGER.info(
        "best validation candidate: model=%s K=%d feature_set=%s %s=%.4f",
        best["model"],
        int(best["neighbors"]),
        best["feature_set"],
        args.selection_metric,
        float(best[args.selection_metric]),
    )

    best_by_model = (
        tuning_metrics.sort_values(args.selection_metric, ascending=False)
        .groupby("model", sort=False, as_index=False)
        .head(1)
    )
    best_by_model.to_csv(args.output_dir / "best_validation_by_model.csv", index=False)

    LOGGER.info("stage 6/6: refitting the selected setup on all outer training data")
    best_k = int(best["neighbors"])
    best_temperature = float(best["softmax_temperature"])
    final_test_query_k = max(best_k, 2)
    final_train_neighbor_indices, final_train_similarities = (
        workflow.neighbor_indices_out_of_fold(
            train_embeddings,
            best_k,
            args.neighbor_folds,
            args.random_state,
        )
    )
    final_test_neighbor_indices, final_test_similarities = (
        workflow.neighbor_indices_for_test(
            train_embeddings,
            test_embeddings,
            final_test_query_k,
        )
    )
    LOGGER.info(
        "calculating final-test baselines with semantic-neighbor ranks 1 and 2"
    )
    baseline_metrics, oracle_soft_weights = calculate_final_test_baselines(
        test_shapes,
        test_labels,
        train_shapes,
        train_labels,
        final_test_neighbor_indices,
        prototype_centers,
    )
    baseline_metrics.to_csv(
        args.output_dir / "baseline_metrics.csv",
        index=False,
    )
    pd.DataFrame(
        oracle_soft_weights,
        columns=[
            f"cluster_{cluster_id}_weight"
            for cluster_id in range(FIXED_CLUSTER_CONFIG["n_clusters"])
        ],
    ).to_csv(
        args.output_dir / "oracle_soft_weights.csv",
        index=False,
    )
    for baseline_row in baseline_metrics.itertuples(index=False):
        LOGGER.info(
            "baseline %s: shape_cosine=%.4f shape_rmse=%.4f",
            baseline_row.baseline,
            baseline_row.shape_cosine_mean,
            baseline_row.shape_rmse,
        )
    final_train_calibration = workflow.estimate_semantic_calibration(
        train_embeddings,
        args.calibration_pairs,
        args.random_state,
    )
    final_train_all = build_all_features(
        train_items,
        train_labels[final_train_neighbor_indices],
        final_train_similarities,
        final_train_calibration,
        best_temperature,
    )
    final_test_all = build_all_features(
        test_items,
        train_labels[final_test_neighbor_indices[:, :best_k]],
        final_test_similarities[:, :best_k],
        final_train_calibration,
        best_temperature,
    )
    final_train_features, numeric, categorical, selected = select_feature_set(
        final_train_all,
        str(best["feature_set"]),
    )
    final_test_features, _, _, test_selected = select_feature_set(
        final_test_all,
        str(best["feature_set"]),
    )
    if selected != test_selected:
        raise RuntimeError("final training and test feature columns differ")
    final_pipeline = make_pipeline(
        numeric,
        categorical,
        str(best["model"]),
        best_parameters,
        args.random_state,
    )
    final_pipeline.fit(final_train_features, train_labels)
    final_metrics, final_predictions, final_probabilities = evaluate_classifier(
        final_pipeline,
        final_test_features,
        test_labels,
        test_shapes,
        prototype_centers,
    )
    final_row = {
        "model": str(best["model"]),
        "model_parameters": best["model_parameters"],
        "neighbors": best_k,
        "softmax_temperature": best_temperature,
        "feature_set": str(best["feature_set"]),
        "feature_count": len(selected),
        **final_metrics,
    }
    pd.DataFrame([final_row]).to_csv(
        args.output_dir / "final_test_metrics.csv",
        index=False,
    )
    joblib.dump(final_pipeline, args.output_dir / "best_classifier.joblib")
    joblib.dump(
        {
            "classifier": final_pipeline,
            "normalized_prototype_centers": prototype_centers,
            "fixed_cluster_configuration": FIXED_CLUSTER_CONFIG,
            "soft_shape_configuration": SOFT_SHAPE_CONFIG,
            "selected_features": selected,
        },
        args.output_dir / "best_soft_shape_predictor.joblib",
    )
    matrix = confusion_matrix(
        test_labels,
        final_predictions,
        labels=np.arange(FIXED_CLUSTER_CONFIG["n_clusters"]),
    )
    plot_confusion_matrix(
        matrix,
        args.output_dir / "best_confusion_matrix.png",
        (
            f"Final test: {best['model']} | K={best_k} | "
            f"features={best['feature_set']}"
        ),
    )
    normalized_matrix = np.divide(
        matrix,
        matrix.sum(axis=1, keepdims=True),
        out=np.zeros_like(matrix, dtype=np.float64),
        where=matrix.sum(axis=1, keepdims=True) > 0,
    )
    plot_confusion_matrix(
        normalized_matrix,
        args.output_dir / "best_confusion_matrix_normalized.png",
        (
            f"Final test row-normalized: {best['model']} | K={best_k} | "
            f"features={best['feature_set']}"
        ),
    )
    report = classification_report(
        test_labels,
        final_predictions,
        labels=np.arange(FIXED_CLUSTER_CONFIG["n_clusters"]),
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().to_csv(
        args.output_dir / "best_classification_report.csv"
    )
    prediction_columns = [
        column
        for column in ["cluster_index", "disk_ID", "description"]
        if column in test_items.columns
    ]
    prediction_frame = test_items[prediction_columns].copy()
    prediction_frame["oracle_cluster"] = test_labels
    prediction_frame["predicted_cluster"] = final_predictions
    prediction_frame["correct"] = final_predictions == test_labels
    prediction_frame["prediction_confidence"] = final_probabilities.max(axis=1)
    for cluster_id in range(FIXED_CLUSTER_CONFIG["n_clusters"]):
        prediction_frame[f"probability_cluster_{cluster_id}"] = final_probabilities[
            :, cluster_id
        ]
    prediction_frame.to_csv(
        args.output_dir / "final_test_predictions.csv",
        index=False,
    )
    final_soft_raw = final_probabilities @ prototype_centers
    final_soft_shapes, final_soft_unstable = row_zscore(
        final_soft_raw,
        fallback=prototype_centers[final_predictions],
    )
    soft_shape_frame = prediction_frame[prediction_columns].copy()
    soft_shape_frame["oracle_cluster"] = test_labels
    soft_shape_frame["predicted_cluster"] = final_predictions
    for time_slot in range(final_soft_shapes.shape[1]):
        soft_shape_frame[f"soft_shape_{time_slot}"] = final_soft_shapes[:, time_slot]
    soft_shape_frame.to_csv(
        args.output_dir / "final_test_soft_shapes.csv",
        index=False,
    )
    if int(final_soft_unstable.sum()) != int(
        final_metrics["soft_shape_fallback_count"]
    ):
        raise RuntimeError("inconsistent soft-shape fallback counts")
    save_feature_importance(final_pipeline, args.output_dir)
    summary = {
        "fixed_cluster_configuration": FIXED_CLUSTER_CONFIG,
        "soft_shape_configuration": SOFT_SHAPE_CONFIG,
        "selection_metric": args.selection_metric,
        "validation_best": best.to_dict(),
        "final_test": final_row,
        "partition_sizes": {
            "tuning_train": len(tuning_idx),
            "validation": len(validation_idx),
            "outer_train": len(train_idx),
            "final_test": len(test_idx),
        },
        "selected_features": selected,
        "baseline_metrics_file": "baseline_metrics.csv",
        "total_seconds": time.perf_counter() - started,
    }
    write_json(args.output_dir / "best_configuration.json", summary)
    LOGGER.info(
        "classification tuning complete in %.1fs; final test balanced_accuracy=%.4f "
        "macro_f1=%.4f soft_shape_cosine=%.4f; outputs=%s",
        summary["total_seconds"],
        final_metrics["balanced_accuracy"],
        final_metrics["macro_f1"],
        final_metrics["soft_shape_cosine_mean"],
        args.output_dir,
    )


if __name__ == "__main__":
    main()
