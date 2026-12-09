from __future__ import annotations

from pathlib import Path
import logging
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

from config.settings import DirConfig, ModelConfig
from .artifacts import load_pickle, save_pickle_bundle
from .base_algorithm import BaseAlgorithm


LOGGER = logging.getLogger(__name__)
FEATURE_COLUMNS = ["disk_capacity", "disk_type", "vm_cpu", "vm_memory"]


class SCDA(BaseAlgorithm):
    """Static characterization based disk allocation."""

    MODEL_FILENAMES = {
        "cluster": "model_cluster.pkl",
        "classifier": "model_classify.pkl",
        "scaler": "scaler.pkl",
    }

    def __init__(self, **kwargs) -> None:
        super().__init__("SCDA", **kwargs)
        self.scaler: MinMaxScaler | None = None

    @property
    def model_dir(self) -> Path:
        path = (
            Path(DirConfig.MODEL_DIR) / self.algorithm_name / self.experiment_id
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def load_and_preprocess_items(self) -> pd.DataFrame:
        return self.predict(self.test_items.copy())

    def train_model(self) -> None:
        if self.train_items.empty:
            raise ValueError("SCDA training set is empty")
        model_cluster, cluster_labels = self.train_kmeans(self.train_items)
        model_classifier = self.train_decision_tree(
            self.train_items, cluster_labels
        )
        artifacts = {
            self.model_dir / self.MODEL_FILENAMES["cluster"]: model_cluster,
            self.model_dir / self.MODEL_FILENAMES["classifier"]: model_classifier,
            self.model_dir / self.MODEL_FILENAMES["scaler"]: self.scaler,
        }
        save_pickle_bundle(artifacts)
        LOGGER.info("SCDA models saved to %s", self.model_dir)

    def train_kmeans(
        self, items: pd.DataFrame
    ) -> tuple[KMeans, np.ndarray]:
        if len(items) < ModelConfig.SCDA_CLUSTER_K:
            raise ValueError(
                "not enough SCDA training disks for "
                f"{ModelConfig.SCDA_CLUSTER_K} clusters"
            )
        train_data = self.validated_numeric_features(
            items,
            ["avg_bandwidth", "peak_bandwidth"],
            context="SCDA clustering data",
        )
        if (train_data < 0).any().any():
            raise ValueError("SCDA bandwidth targets must be non-negative")
        self.scaler = MinMaxScaler()
        scaled = self.scaler.fit_transform(train_data)
        model = KMeans(
            n_clusters=ModelConfig.SCDA_CLUSTER_K,
            random_state=self.random_state,
            n_init=10,
        )
        labels = model.fit_predict(scaled)
        if len(np.unique(labels)) > 1 and len(labels) > len(np.unique(labels)):
            LOGGER.info(
                "SCDA clustering silhouette=%.6f",
                silhouette_score(scaled, labels),
            )
        return model, np.asarray(labels, dtype=np.int64)

    def train_decision_tree(
        self, items: pd.DataFrame, cluster_labels: np.ndarray
    ) -> DecisionTreeClassifier:
        parameter_grid = {
            "max_depth": [3, 4, 5, 6],
            "min_samples_split": [2, 3, 4, 5],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", "log2", None],
        }
        features = self.validated_numeric_features(
            self.encode_item(items),
            FEATURE_COLUMNS,
            context="SCDA classifier training data",
        )
        class_counts = np.unique(cluster_labels, return_counts=True)[1]
        if len(class_counts) < 2:
            raise ValueError(
                "SCDA clustering produced fewer than two populated clusters"
            )
        cv = min(5, int(class_counts.min()))
        if cv < 2:
            raise ValueError(
                "SCDA classifier needs at least two samples in every cluster"
            )
        if cv < 5:
            LOGGER.warning(
                "SCDA classifier reduces cross-validation folds from 5 to %d "
                "because the smallest cluster has %d samples",
                cv,
                int(class_counts.min()),
            )
        search = GridSearchCV(
            DecisionTreeClassifier(
                criterion="gini", random_state=self.random_state
            ),
            parameter_grid,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        search.fit(features, cluster_labels)
        LOGGER.info(
            "SCDA classifier best_params=%s accuracy=%.6f",
            search.best_params_,
            search.best_score_,
        )
        return search.best_estimator_

    def load_model(
        self, *, retrain: bool = False
    ) -> tuple[KMeans, DecisionTreeClassifier]:
        paths = {
            name: self.model_dir / filename
            for name, filename in self.MODEL_FILENAMES.items()
        }
        needs_training = retrain or any(
            not path.exists() for path in paths.values()
        )
        if needs_training:
            self.train_model()
        try:
            model_cluster = load_pickle(paths["cluster"])
            model_classifier = load_pickle(paths["classifier"])
            self.scaler = load_pickle(paths["scaler"])
            return model_cluster, model_classifier
        except Exception:
            if needs_training:
                raise
            LOGGER.exception("SCDA artifacts are unreadable; retraining once")
            self.train_model()
            model_cluster = load_pickle(paths["cluster"])
            model_classifier = load_pickle(paths["classifier"])
            self.scaler = load_pickle(paths["scaler"])
            return model_cluster, model_classifier

    def predict(self, items: pd.DataFrame) -> pd.DataFrame:
        model_cluster, model_classifier = self.load_model()
        self.start_time = time.perf_counter()
        encoded = self.validated_numeric_features(
            self.encode_item(items),
            FEATURE_COLUMNS,
            context="SCDA prediction data",
        )
        predicted_labels = model_classifier.predict(encoded).astype(np.int64)
        assert self.scaler is not None
        centers = self.scaler.inverse_transform(model_cluster.cluster_centers_)
        if np.any((predicted_labels < 0) | (predicted_labels >= len(centers))):
            raise ValueError("SCDA classifier predicted an invalid cluster index")
        predicted_centers = centers[predicted_labels]
        if not np.isfinite(predicted_centers).all():
            raise ValueError("SCDA produced non-finite bandwidth predictions")
        result = items.copy()
        result["predicted_cluster"] = predicted_labels
        # The original SCDA policy uses the average-bandwidth coordinate only.
        result["pre_bandwidth"] = predicted_centers[:, 0]
        result.to_csv(self.output_dir / "items_predict.csv", index=False)
        return result

    def select_warehouse(self, item: pd.Series) -> int:
        disk_capacity = float(item["disk_capacity"])
        disk_bandwidth = float(item["pre_bandwidth"])
        capacity_mask = (
            self.warehouses_resource_allocated[:, 0] + disk_capacity
            <= self.warehouses_max[:, 0]
        )
        if not capacity_mask.any():
            self.record_constraint_fallback("capacity")
            capacity_mask = np.ones_like(capacity_mask, dtype=bool)
        eligible = np.flatnonzero(capacity_mask)

        capacity_utilization = (
            self.warehouses_resource_allocated[eligible, 0] + disk_capacity
        ) / self.warehouses_max[eligible, 0]
        bandwidth_utilization = (
            self.warehouses_resource_allocated[eligible, 1] + disk_bandwidth
        ) / self.warehouses_max[eligible, 1]
        center = (capacity_utilization + bandwidth_utilization) / 2.0
        manhattan_distance = np.abs(capacity_utilization - center) + np.abs(
            bandwidth_utilization - center
        )
        return int(eligible[np.argmin(manhattan_distance)])

    def additional_state_update(
        self, selected_warehouse: int, item: pd.Series
    ) -> None:
        self.warehouses_resource_allocated[selected_warehouse, 1] += float(
            item["pre_bandwidth"]
        )
