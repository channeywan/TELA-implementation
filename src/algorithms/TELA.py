from __future__ import annotations

from pathlib import Path
from typing import Any
import logging
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from tqdm import tqdm

from config.settings import DataConfig, DirConfig, ModelConfig
from .artifacts import load_pickle, save_pickle_bundle
from .base_algorithm import BaseAlgorithm
from .models import make_first_degree_mars
from .ODA import ODA


LOGGER = logging.getLogger(__name__)
FEATURE_COLUMNS = ["disk_capacity", "disk_type", "vm_cpu", "vm_memory"]


class TELA(BaseAlgorithm):
    """Two-stage elastic load-aware disk allocation."""

    MODEL_FILENAMES = {
        "type_classifier": "type_classifier.pkl",
        "cluster_stable": "cluster_stable.pkl",
        "cluster_burst": "cluster_burst.pkl",
        "classify_stable": "classify_stable.pkl",
        "classify_burst": "classify_burst.pkl",
        "stable_scaler": "stable_scaler.pkl",
        "burst_scaler": "burst_scaler.pkl",
    }

    def __init__(self, **kwargs) -> None:
        super().__init__("TELA", **kwargs)
        self.peak_bandwidth_model = None
        self.avg_bandwidth_model = None
        self.reset_state()

    def reset_state(self) -> None:
        super().reset_state()
        self.warehouse_burst_type_counts = np.zeros(
            (self.warehouse_number, ModelConfig.TELA_CLUSTER_K),
            dtype=np.int64,
        )

    @property
    def model_dir(self) -> Path:
        path = (
            Path(DirConfig.MODEL_DIR) / self.algorithm_name / self.experiment_id
        )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def load_and_preprocess_items(self) -> pd.DataFrame:
        return self.predict_disk_types_and_loads(self.test_items.copy())

    @staticmethod
    def _decision_tree_parameter_grid() -> dict[str, list[Any]]:
        return {
            "max_depth": [3, 4, 5, 6, 8],
            "min_samples_split": [2, 3, 4, 5],
            "min_samples_leaf": [1, 2, 3, 4],
            "max_features": ["sqrt", "log2", None],
        }

    def train_models(self) -> None:
        """Train and persist reusable TELA classifiers and cluster models."""
        if self.train_items.empty:
            raise ValueError("TELA training set is empty")
        LOGGER.info("training reusable TELA classification/clustering models")
        encoded = self._prepare_training_items()
        type_classifier = self.train_type_classifier(encoded)
        (
            cluster_stable,
            cluster_burst,
            classify_stable,
            classify_burst,
            stable_scaler,
            burst_scaler,
        ) = self.train_cluster_classifier(encoded)
        self.save_models(
            type_classifier=type_classifier,
            cluster_stable=cluster_stable,
            cluster_burst=cluster_burst,
            classify_stable=classify_stable,
            classify_burst=classify_burst,
            stable_scaler=stable_scaler,
            burst_scaler=burst_scaler,
        )

    def _prepare_training_items(self) -> pd.DataFrame:
        if self.train_items.empty:
            raise ValueError("TELA training set is empty")
        encoded = self.encode_item(self.train_items.copy())
        validated = self.validated_numeric_features(
            encoded,
            FEATURE_COLUMNS + ["avg_bandwidth", "peak_bandwidth", "burst_label"],
            context="TELA training data",
        )
        encoded.loc[:, validated.columns] = validated
        if (encoded[["avg_bandwidth", "peak_bandwidth"]] < 0).any().any():
            raise ValueError("TELA bandwidth targets must be non-negative")
        return encoded

    def train_runtime_earth_models(self, models: dict[str, Any]) -> None:
        """Retrain both Earth load models for every TELA placement run."""
        started = time.perf_counter()
        LOGGER.info("retraining TELA Earth load models from current traces")
        encoded = self._prepare_training_items()
        burst_items = encoded.loc[encoded["burst_label"] == 1].copy()
        burst_scaled = models["burst_scaler"].transform(
            burst_items[["peak_bandwidth"]]
        )
        burst_items["cluster_label"] = models["cluster_burst"].predict(
            burst_scaled
        ).astype(np.int64)
        count_snapshots, peak_snapshots, average_snapshots = (
            self.simulate_warehouse_load(burst_items)
        )
        self.peak_bandwidth_model, self.avg_bandwidth_model = (
            self.train_warehouse_load_model(
                count_snapshots, peak_snapshots, average_snapshots
            )
        )
        LOGGER.info(
            "TELA Earth models retrained in %.3f seconds",
            time.perf_counter() - started,
        )

    def train_type_classifier(
        self, items: pd.DataFrame
    ) -> DecisionTreeClassifier:
        raw_labels = pd.to_numeric(items["burst_label"], errors="raise")
        invalid = sorted(set(raw_labels.unique()) - {0, 1})
        if invalid:
            raise ValueError(f"TELA burst_label must be 0/1, got {invalid}")
        labels = raw_labels.astype(int)
        class_counts = labels.value_counts()
        if len(class_counts) != 2:
            raise ValueError("TELA type classifier needs stable and burst disks")
        cv = min(5, int(class_counts.min()))
        if cv < 2:
            raise ValueError(
                "TELA type classifier needs at least two samples of each type"
            )
        if cv < 5:
            LOGGER.warning(
                "TELA type classifier reduces cross-validation folds from 5 "
                "to %d because the smaller type has %d samples",
                cv,
                int(class_counts.min()),
            )
        search = GridSearchCV(
            DecisionTreeClassifier(
                criterion="gini", random_state=self.random_state
            ),
            self._decision_tree_parameter_grid(),
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        features = self.validated_numeric_features(
            items,
            FEATURE_COLUMNS,
            context="TELA type-classifier training data",
        )
        search.fit(features, labels)
        LOGGER.info(
            "TELA stable/burst classifier best_params=%s accuracy=%.6f",
            search.best_params_,
            search.best_score_,
        )
        return search.best_estimator_

    def train_cluster_classifier(self, items: pd.DataFrame):
        stable_items = items.loc[items["burst_label"] == 0].copy()
        burst_items = items.loc[items["burst_label"] == 1].copy()
        if len(stable_items) < ModelConfig.TELA_CLUSTER_K:
            raise ValueError("not enough stable disks for TELA clustering")
        if len(burst_items) < ModelConfig.TELA_CLUSTER_K:
            raise ValueError("not enough burst disks for TELA clustering")
        LOGGER.info(
            "TELA training disks: stable=%d burst=%d",
            len(stable_items),
            len(burst_items),
        )

        stable_scaler = MinMaxScaler()
        burst_scaler = MinMaxScaler()
        stable_scaled = stable_scaler.fit_transform(
            stable_items[["avg_bandwidth"]]
        )
        burst_scaled = burst_scaler.fit_transform(
            burst_items[["peak_bandwidth"]]
        )
        cluster_stable = KMeans(
            n_clusters=ModelConfig.TELA_CLUSTER_K,
            random_state=self.random_state,
            n_init=10,
        ).fit(stable_scaled)
        cluster_burst = KMeans(
            n_clusters=ModelConfig.TELA_CLUSTER_K,
            random_state=self.random_state,
            n_init=10,
        ).fit(burst_scaled)
        stable_score = self._safe_silhouette(
            stable_scaled, cluster_stable.labels_, "stable"
        )
        burst_score = self._safe_silhouette(
            burst_scaled, cluster_burst.labels_, "burst"
        )
        LOGGER.info(
            "TELA silhouette: stable=%s burst=%s",
            f"{stable_score:.6f}" if stable_score is not None else "unavailable",
            f"{burst_score:.6f}" if burst_score is not None else "unavailable",
        )

        classify_stable = self._train_cluster_decision_tree(
            stable_items[FEATURE_COLUMNS], cluster_stable.labels_, "stable"
        )
        classify_burst = self._train_cluster_decision_tree(
            burst_items[FEATURE_COLUMNS], cluster_burst.labels_, "burst"
        )
        return (
            cluster_stable,
            cluster_burst,
            classify_stable,
            classify_burst,
            stable_scaler,
            burst_scaler,
        )

    @staticmethod
    def _safe_silhouette(
        features: np.ndarray, labels: np.ndarray, name: str
    ) -> float | None:
        populated = len(np.unique(labels))
        if 2 <= populated < len(labels):
            return float(silhouette_score(features, labels))
        LOGGER.warning(
            "TELA %s silhouette is undefined for %d populated cluster(s)",
            name,
            populated,
        )
        return None

    def _train_cluster_decision_tree(
        self, features: pd.DataFrame, labels: np.ndarray, label: str
    ) -> DecisionTreeClassifier:
        features = self.validated_numeric_features(
            features,
            FEATURE_COLUMNS,
            context=f"TELA {label} cluster-classifier training data",
        )
        class_counts = np.unique(labels, return_counts=True)[1]
        if len(class_counts) < 2:
            raise ValueError(
                f"TELA {label} clustering produced fewer than two populated clusters"
            )
        cv = min(3, int(class_counts.min()))
        if cv < 2:
            raise ValueError(
                f"TELA {label} classifier needs at least two samples in every cluster"
            )
        if cv < 3:
            LOGGER.warning(
                "TELA %s classifier reduces cross-validation folds from 3 to %d "
                "because the smallest cluster has %d samples",
                label,
                cv,
                int(class_counts.min()),
            )
        search = GridSearchCV(
            DecisionTreeClassifier(
                criterion="gini", random_state=self.random_state
            ),
            self._decision_tree_parameter_grid(),
            cv=cv,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        search.fit(features, labels)
        LOGGER.info(
            "TELA %s cluster classifier best_params=%s accuracy=%.6f",
            label,
            search.best_params_,
            search.best_score_,
        )
        return search.best_estimator_

    def train_warehouse_load_model(
        self,
        count_snapshots: np.ndarray,
        peak_snapshots: np.ndarray,
        average_snapshots: np.ndarray,
    ):
        peak_model = make_first_degree_mars()
        average_model = make_first_degree_mars()
        if len(count_snapshots) == 0:
            raise ValueError("TELA has no load snapshots for Earth training")
        for name, values in (
            ("count snapshots", count_snapshots),
            ("peak snapshots", peak_snapshots),
            ("average snapshots", average_snapshots),
        ):
            if not np.isfinite(np.asarray(values, dtype=float)).all():
                raise ValueError(f"TELA {name} contain NaN/inf")
        peak_model.fit(count_snapshots, peak_snapshots)
        average_model.fit(count_snapshots, average_snapshots)
        return peak_model, average_model

    def simulate_warehouse_load(
        self, burst_items: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate category-count/load snapshots using the ODA placement."""
        self._ensure_traces_loaded()
        oda = ODA(
            train_items=self.train_items,
            test_items=burst_items,
            disks_trace=self.disks_trace,
            disk_limit=None,
            random_state=self.random_state,
            dataset_mode=self.dataset_mode,
            flat_selection_path=self.flat_selection_path,
        )
        placements, available_items = oda.place_item(burst_items)
        valid_mask = placements >= 0
        placed_items = available_items.loc[valid_mask].reset_index(drop=True)
        placed_warehouses = placements[valid_mask]

        simulated_trace = np.zeros(
            (self.warehouse_number, DataConfig.EVALUATE_TIME_NUMBER),
            dtype=np.float64,
        )
        category_counts = np.zeros(
            (self.warehouse_number, ModelConfig.TELA_CLUSTER_K),
            dtype=np.int64,
        )
        count_snapshots = np.zeros(
            (len(placed_items), ModelConfig.TELA_CLUSTER_K), dtype=np.float64
        )
        peak_snapshots = np.zeros(len(placed_items), dtype=np.float64)
        average_snapshots = np.zeros(len(placed_items), dtype=np.float64)

        for position, (_, item) in enumerate(
            tqdm(
                placed_items.iterrows(),
                total=len(placed_items),
                desc="TELA load-model snapshots",
            )
        ):
            warehouse = int(placed_warehouses[position])
            trace = self._disk_circular_resource_trace(
                item, DataConfig.EVALUATE_TIME_NUMBER
            )[:, 1]
            simulated_trace[warehouse] += trace
            category = int(item["cluster_label"])
            if not 0 <= category < ModelConfig.TELA_CLUSTER_K:
                raise ValueError(
                    f"invalid TELA training cluster index: {category}"
                )
            category_counts[warehouse, category] += 1
            count_snapshots[position] = category_counts[warehouse]
            peak_snapshots[position] = simulated_trace[warehouse].max()
            average_snapshots[position] = simulated_trace[warehouse].mean()

        placed_items.to_csv(self.output_dir / "train_items.csv", index=False)
        return count_snapshots, peak_snapshots, average_snapshots

    def predict_disk_types_and_loads(
        self, items: pd.DataFrame
    ) -> pd.DataFrame:
        models = self.load_item_predict_models()
        self.train_runtime_earth_models(models)
        self.start_time = time.perf_counter()
        encoded = self.encode_item(items.copy())
        features = self.validated_numeric_features(
            encoded,
            FEATURE_COLUMNS,
            context="TELA prediction data",
        )
        predicted_type = models["type_classifier"].predict(features).astype(int)
        if not np.isin(predicted_type, [0, 1]).all():
            raise ValueError("TELA type classifier predicted a label outside {0, 1}")
        encoded["pre_burst_label"] = predicted_type
        if "burst_label" in encoded:
            LOGGER.info(
                "TELA stable/burst test accuracy=%.6f",
                float(np.mean(predicted_type == encoded["burst_label"].astype(int))),
            )

        encoded["belong_to_cluster"] = -1
        encoded["pre_bandwidth"] = np.nan
        stable_mask = encoded["pre_burst_label"] == 0
        burst_mask = ~stable_mask
        if stable_mask.any():
            stable_labels = models["classify_stable"].predict(
                encoded.loc[stable_mask, FEATURE_COLUMNS]
            ).astype(int)
            if np.any(
                (stable_labels < 0)
                | (stable_labels >= ModelConfig.TELA_CLUSTER_K)
            ):
                raise ValueError("TELA stable classifier predicted an invalid cluster")
            stable_centers = models["stable_scaler"].inverse_transform(
                models["cluster_stable"].cluster_centers_[stable_labels]
            )[:, 0]
            encoded.loc[stable_mask, "belong_to_cluster"] = stable_labels
            encoded.loc[stable_mask, "pre_bandwidth"] = stable_centers
        if burst_mask.any():
            burst_labels = models["classify_burst"].predict(
                encoded.loc[burst_mask, FEATURE_COLUMNS]
            ).astype(int)
            if np.any(
                (burst_labels < 0)
                | (burst_labels >= ModelConfig.TELA_CLUSTER_K)
            ):
                raise ValueError("TELA burst classifier predicted an invalid cluster")
            burst_centers = models["burst_scaler"].inverse_transform(
                models["cluster_burst"].cluster_centers_[burst_labels]
            )[:, 0]
            encoded.loc[burst_mask, "belong_to_cluster"] = burst_labels
            encoded.loc[burst_mask, "pre_bandwidth"] = burst_centers

        encoded["belong_to_cluster"] = encoded["belong_to_cluster"].astype(int)
        if not np.isfinite(encoded["pre_bandwidth"].to_numpy(dtype=float)).all():
            raise ValueError("TELA produced non-finite bandwidth predictions")
        encoded.to_csv(self.output_dir / "predict_items.csv", index=False)
        return encoded

    def select_warehouse(self, item: pd.Series) -> int:
        disk_capacity = float(item["disk_capacity"])
        capacity_mask = (
            self.warehouses_resource_allocated[:, 0] + disk_capacity
            <= self.warehouses_max[:, 0]
        )
        monitor_mask = ~self.warehouses_cannot_use_by_monitor

        predicted_type = int(item["pre_burst_label"])
        if predicted_type not in (0, 1):
            raise ValueError(f"invalid predicted TELA disk type: {predicted_type}")

        if predicted_type == 0:
            disk_bandwidth = float(item["pre_bandwidth"])
            combined_mask = capacity_mask & monitor_mask
            if not combined_mask.any():
                self.record_constraint_fallback("stable_capacity_or_monitor")
                combined_mask = np.ones_like(capacity_mask, dtype=bool)
            eligible = np.flatnonzero(combined_mask)
            capacity_utilization = (
                self.warehouses_resource_allocated[eligible, 0] + disk_capacity
            ) / self.warehouses_max[eligible, 0]
            bandwidth_utilization = (
                self.warehouses_resource_allocated[eligible, 1] + disk_bandwidth
            ) / self.warehouses_max[eligible, 1]
            center = (capacity_utilization + bandwidth_utilization) / 2.0
            distance = np.abs(capacity_utilization - center) + np.abs(
                bandwidth_utilization - center
            )
            return int(eligible[np.argmin(distance)])

        if self.peak_bandwidth_model is None:
            raise RuntimeError("TELA peak-bandwidth model is not loaded")
        category = int(item["belong_to_cluster"])
        if not 0 <= category < ModelConfig.TELA_CLUSTER_K:
            raise ValueError(f"invalid predicted TELA cluster index: {category}")
        one_hot = np.zeros(ModelConfig.TELA_CLUSTER_K, dtype=np.int64)
        one_hot[category] = 1
        after_counts = self.warehouse_burst_type_counts + one_hot
        predicted_peak = np.asarray(
            self.peak_bandwidth_model.predict(after_counts), dtype=np.float64
        ).reshape(-1)
        if predicted_peak.shape != (self.warehouse_number,):
            raise ValueError(
                "TELA Earth model returned shape "
                f"{predicted_peak.shape}, expected ({self.warehouse_number},)"
            )
        if not np.isfinite(predicted_peak).all():
            raise ValueError("TELA Earth model produced NaN/inf peak predictions")
        # A negative peak has no physical meaning and would make an invalid
        # warehouse look artificially attractive to the minimization rule.
        self.negative_peak_predictions_clipped += int(
            np.count_nonzero(predicted_peak < 0)
        )
        predicted_peak = np.maximum(predicted_peak, 0.0)
        protect_mask = (
            predicted_peak + self.warehouses_resource_allocated[:, 1]
            <= self.warehouses_max[:, 1]
        )
        combined_mask = capacity_mask & monitor_mask & protect_mask
        if not combined_mask.any():
            self.record_constraint_fallback(
                "burst_capacity_monitor_or_peak_protection"
            )
            combined_mask = np.ones_like(capacity_mask, dtype=bool)
        eligible = np.flatnonzero(combined_mask)
        peak_utilization = (
            predicted_peak[eligible] / self.warehouses_max[eligible, 1]
        )
        return int(eligible[np.argmin(peak_utilization)])

    def additional_state_update(
        self, selected_warehouse: int, item: pd.Series
    ) -> None:
        if int(item["pre_burst_label"]) == 0:
            self.warehouses_resource_allocated[selected_warehouse, 1] += float(
                item["pre_bandwidth"]
            )
        else:
            category = int(item["belong_to_cluster"])
            self.warehouse_burst_type_counts[selected_warehouse, category] += 1

    def save_models(self, **models) -> None:
        missing = set(self.MODEL_FILENAMES) - set(models)
        if missing:
            raise ValueError(f"missing TELA artifacts: {sorted(missing)}")
        artifacts = {
            self.model_dir / filename: models[name]
            for name, filename in self.MODEL_FILENAMES.items()
        }
        save_pickle_bundle(artifacts)
        LOGGER.info("TELA models saved to %s", self.model_dir)

    def load_item_predict_models(
        self, *, retrain: bool = False
    ) -> dict[str, Any]:
        paths = {
            name: self.model_dir / filename
            for name, filename in self.MODEL_FILENAMES.items()
        }
        needs_training = retrain or any(
            not path.exists() for path in paths.values()
        )
        if needs_training:
            self.train_models()
        try:
            return {name: load_pickle(path) for name, path in paths.items()}
        except Exception:
            if needs_training:
                raise
            LOGGER.exception("TELA artifacts are unreadable; retraining once")
            self.train_models()
            return {name: load_pickle(path) for name, path in paths.items()}
