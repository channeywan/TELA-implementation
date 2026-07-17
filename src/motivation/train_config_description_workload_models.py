from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.text_embadding import build_hnsw_index
from config.settings import DataConfig, DirConfig
from data.text_embadding import embed_texts
from data.loader import DiskDataLoader

LOGGER = logging.getLogger(__name__)

BASE_FEATURES = [
    "disk_capacity",
    "vm_cpu",
    "vm_memory",
    "disk_if_VIP",
    "disk_type",
    "volume_type",
]
TARGET_COLUMNS = ["avg_bandwidth", "avg_IOPS"]
CATEGORICAL_FEATURES = ["disk_if_VIP", "disk_type", "volume_type"]
MODEL_ORDER = ["lightgbm", "randomforest", "xgboost"]
MODEL_LABELS = {
    "lightgbm": "LightGBM",
    "randomforest": "Random Forest",
    "xgboost": "XGBoost",
}
FEATURE_SETS = [
    ("config_only", "Config only"),
    ("config_plus_nearest_description_target", "Config + nearest description target"),
]
PLOT_TARGETS = [
    ("avg_bandwidth", "Bandwidth"),
    ("avg_IOPS", "IOPS"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare config-only workload prediction against config plus nearest "
            "description-neighbor workload features."
        )
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model-name", default="intfloat/multilingual-e5-small")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(DirConfig.MOTIVATION_DIR) / "config_description_workload_prediction",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=TARGET_COLUMNS,
        choices=TARGET_COLUMNS,
        help="Prediction targets to train. Defaults to avg_bandwidth and avg_IOPS.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def load_items() -> pd.DataFrame:
    loader = DiskDataLoader()
    items, _= loader.load_items_and_aligned_trace(DataConfig.CLUSTER_DIR_LIST)

    required_columns = sorted(set(BASE_FEATURES + TARGET_COLUMNS + ["description", "disk_ID", "cluster_index"]))
    missing_columns = [column for column in required_columns if column not in items.columns]
    if missing_columns:
        raise RuntimeError(f"Loaded items are missing required columns: {missing_columns}")

    items = items.copy()
    for column in ["disk_capacity", "vm_cpu", "vm_memory", "disk_if_VIP"] + TARGET_COLUMNS:
        items[column] = pd.to_numeric(items[column], errors="coerce")

    valid_mask = items[BASE_FEATURES + TARGET_COLUMNS].notna().all(axis=1)
    valid_mask &= (items[TARGET_COLUMNS] > 0).all(axis=1)
    valid_mask &= items["description"].notna()
    filtered_items = items.loc[valid_mask].reset_index(drop=True)
    LOGGER.info("loaded %s valid disks after filtering from %s raw disks", len(filtered_items), len(items))
    if filtered_items.empty:
        raise RuntimeError("No valid items remain after filtering.")
    return filtered_items
   


def add_nearest_train_target_feature(
    train_items: pd.DataFrame,
    test_items: pd.DataFrame,
    embeddings_train: np.ndarray,
    embeddings_test: np.ndarray,
    target: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Add one feature: target value of nearest description neighbor in train set."""

    if len(train_items) < 2:
        raise RuntimeError("At least two training rows are required to compute non-self nearest neighbors.")

    index = build_hnsw_index(embeddings_train, space="cosine")
    train_labels, train_distances = index.knn_query(embeddings_train, k=min(2, len(train_items)))
    test_labels, test_distances = index.knn_query(embeddings_test, k=1)

    train_neighbor_idx = []
    for row_idx, neighbors in enumerate(train_labels):
        selected = int(neighbors[0])
        if selected == row_idx and len(neighbors) > 1:
            selected = int(neighbors[1])
        train_neighbor_idx.append(selected)

    feature_name = f"nearest_train_{target}"
    train_augmented = train_items.copy()
    test_augmented = test_items.copy()
    train_targets = train_items[target].to_numpy(dtype=float)
    train_augmented[feature_name] = train_targets[np.asarray(train_neighbor_idx, dtype=int)]
    test_augmented[feature_name] = train_targets[test_labels[:, 0].astype(int)]

    train_augmented[f"{feature_name}_cosine"] = 1.0 - train_distances[:, 1 if train_distances.shape[1] > 1 else 0]
    test_augmented[f"{feature_name}_cosine"] = 1.0 - test_distances[:, 0]
    return train_augmented, test_augmented, feature_name


def prepare_tree_features(
    train_items: pd.DataFrame,
    test_items: pd.DataFrame,
    features: list[str],
    categorical_features: list[str],
    model_family: str,
):
    train_x = train_items[features].copy()
    test_x = test_items[features].copy()
    active_categoricals = [column for column in categorical_features if column in features]

    if model_family in {"lightgbm", "xgboost"}:
        for column in active_categoricals:
            categories = pd.Index(train_x[column].astype(str).unique())
            train_x[column] = pd.Categorical(train_x[column].astype(str), categories=categories)
            test_x[column] = pd.Categorical(test_x[column].astype(str), categories=categories)
        return train_x, test_x
    
    if active_categoricals:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        train_x[active_categoricals] = encoder.fit_transform(train_x[active_categoricals].astype(str))
        test_x[active_categoricals] = encoder.transform(test_x[active_categoricals].astype(str))

    return train_x, test_x


def build_models(random_state: int) -> dict[str, tuple[str, Any]]:
    return {
        "lightgbm": (
            "lightgbm",
            lgb.LGBMRegressor(
                objective="regression",
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
        "randomforest": (
            "sklearn",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "xgboost": (
            "xgboost",
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=600,
                learning_rate=0.05,
                max_depth=8,
                subsample=0.9,
                colsample_bytree=0.9,
                tree_method="hist",
                enable_categorical=True,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
    }


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.maximum(np.abs(y_true), 1e-12)
    mape = float(np.mean(np.abs((y_true - y_pred) / denom)))
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "true_mean": float(np.mean(y_true)),
        "pred_mean": float(np.mean(y_pred)),
    }


def fit_predict(
    train_items: pd.DataFrame,
    test_items: pd.DataFrame,
    features: list[str],
    target: str,
    model_name: str,
    model_family: str,
    model: Any,
    log_target: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], pd.DataFrame]:
    train_x, test_x = prepare_tree_features(
        train_items,
        test_items,
        features,
        CATEGORICAL_FEATURES,
        model_family,
    )
    y_train_raw = train_items[target].to_numpy(dtype=float)
    y_test = test_items[target].to_numpy(dtype=float)
    y_train = np.log1p(y_train_raw) if log_target else y_train_raw

    if model_family == "lightgbm":
        categorical_feature = [column for column in CATEGORICAL_FEATURES if column in train_x.columns]
        model.fit(train_x, y_train, categorical_feature=categorical_feature)
    else:
        model.fit(train_x, y_train)

    y_pred = model.predict(test_x)
    if log_target:
        y_pred = np.expm1(y_pred)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    metrics = evaluate_predictions(y_test, y_pred)

    predictions = test_items[["disk_ID", "cluster_index"]].copy()
    predictions["target"] = target
    predictions["model"] = model_name
    predictions["log_target"] = log_target
    predictions["y_true"] = y_test
    predictions["y_pred"] = y_pred
    return y_test, y_pred, metrics, predictions


def train_all(args: argparse.Namespace) -> Path:

    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = load_items()
    train_items, test_items = train_test_split(items,test_size=args.test_size,random_state=args.random_state,shuffle=True)
    train_items = train_items.reset_index(drop=True)
    test_items = test_items.reset_index(drop=True)
    LOGGER.info("train rows=%s, test rows=%s", len(train_items), len(test_items))

    LOGGER.info("embedding descriptions with %s", args.model_name)
    train_embeddings, _model = embed_texts(
        train_items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )
    test_embeddings, _ = embed_texts(
        test_items["description"].fillna("").tolist(),
        model_name=args.model_name,
        batch_size=args.batch_size,
        device=args.device,
    )

    all_metrics = []
    all_predictions = []
    for target in args.targets:
        train_with_neighbor, test_with_neighbor, neighbor_feature = add_nearest_train_target_feature(
            train_items,
            test_items,
            train_embeddings,
            test_embeddings,
            target,
        )
        feature_sets = {
            "config_only": BASE_FEATURES,
            "config_plus_nearest_description_target": BASE_FEATURES + [neighbor_feature],
        }
        for log_target in (False, True):
            for feature_set_name, features in feature_sets.items():
                for model_name, (model_family, model) in build_models(args.random_state).items():
                    LOGGER.info(
                        "training target=%s feature_set=%s model=%s log_target=%s",
                        target,
                        feature_set_name,
                        model_name,
                        log_target,
                    )
                    current_train = train_with_neighbor if neighbor_feature in features else train_items
                    current_test = test_with_neighbor if neighbor_feature in features else test_items
                    _y_test, _y_pred, metrics, predictions = fit_predict(
                        current_train,
                        current_test,
                        features,
                        target,
                        model_name,
                        model_family,
                        model,
                        log_target,
                    )
                    metrics.update(
                        {
                            "target": target,
                            "feature_set": feature_set_name,
                            "model": model_name,
                            "log_target": log_target,
                        }
                    )
                    all_metrics.append(metrics)
                    predictions["feature_set"] = feature_set_name
                    all_predictions.append(predictions)

    metrics_df = pd.DataFrame(all_metrics).sort_values(["target", "feature_set", "mae"])
    predictions_df = pd.concat(all_predictions, ignore_index=True)
    metrics_path = args.output_dir / "model_metrics.csv"
    predictions_path = args.output_dir / "model_predictions.csv"
    metrics_df.to_csv(metrics_path, index=False)
    predictions_df.to_csv(predictions_path, index=False)
    LOGGER.info("wrote metrics to %s", metrics_path)
    LOGGER.info("wrote predictions to %s", predictions_path)
    LOGGER.info("\n%s", metrics_df.to_string(index=False))
    return metrics_path


def normalize_model_name(model_name: Any) -> str:
    return str(model_name).strip().lower().replace("_", "")


def load_metrics(csv_path: Path) -> pd.DataFrame:
    metrics = pd.read_csv(csv_path)
    required_columns = {"r2", "target", "feature_set", "model", "log_target"}
    missing_columns = required_columns.difference(metrics.columns)
    if missing_columns:
        raise ValueError(f"Metrics file is missing required columns: {sorted(missing_columns)}")

    metrics = metrics.copy()
    metrics["model_key"] = metrics["model"].map(normalize_model_name)
    return metrics[metrics["model_key"].isin(MODEL_ORDER)]


def metric_values(
    metrics: pd.DataFrame,
    *,
    feature_set: str,
    target: str,
    log_target: bool,
    metric: str,
) -> pd.Series:
    selected = metrics[
        (metrics["feature_set"] == feature_set)
        & (metrics["target"] == target)
        & (metrics["log_target"] == log_target)
    ]
    values = (
        selected.drop_duplicates(subset=["model_key"], keep="last")
        .set_index("model_key")
        .reindex(MODEL_ORDER)[metric]
    )
    if values.isna().any():
        missing_models = [MODEL_LABELS[key] for key in values[values.isna()].index]
        raise ValueError(
            f"Missing data for feature_set={feature_set}, target={target}, "
            f"log_target={log_target}, metric={metric}: " + ", ".join(missing_models)
        )
    return values


def plot_metric(
    metrics: pd.DataFrame,
    *,
    log_target: bool,
    metric: str,
    output_path: Path,
    title: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = [(target, label) for target, label in PLOT_TARGETS if target in set(metrics["target"])]
    if not targets:
        raise ValueError("No supported targets are available for plotting.")

    fig, axes = plt.subplots(len(targets), 2, figsize=(12, 4 * len(targets)), squeeze=False, sharey=True)
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    x_labels = [MODEL_LABELS[key] for key in MODEL_ORDER]

    for row_index, (target, target_label) in enumerate(targets):
        for col_index, (feature_set, feature_label) in enumerate(FEATURE_SETS):
            ax = axes[row_index][col_index]
            values = metric_values(
                metrics,
                feature_set=feature_set,
                target=target,
                log_target=log_target,
                metric=metric,
            )
            bars = ax.bar(x_labels, values.values, color=colors, width=0.62)
            ax.set_title(f"{target_label} | {feature_label}", fontsize=11)
            ax.set_ylim(0, max(1.0, values.max() * 1.15))
            ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.45)
            ax.tick_params(axis="x", rotation=18)
            for bar, value in zip(bars, values.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            if col_index == 0:
                ax.set_ylabel(metric)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_training_results(metrics_path: Path, output_dir: Path) -> list[Path]:
    metrics = load_metrics(metrics_path)
    output_paths = []
    for log_target in (False, True):
        output_path = output_dir / f"r2_log_target_{str(log_target).lower()}.png"
        output_paths.append(
            plot_metric(
                metrics,
                log_target=log_target,
                metric="r2",
                output_path=output_path,
                title=f"R2 when log_target={str(log_target).lower()}",
            )
        )
        LOGGER.info("wrote plot to %s", output_path)
    return output_paths


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    metrics_path = train_all(args)
    plot_training_results(metrics_path, args.output_dir)


if __name__ == "__main__":
    main()
