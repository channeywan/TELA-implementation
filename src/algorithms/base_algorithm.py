from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any
import json
import logging
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from config.settings import DataConfig, DirConfig, ModelConfig, WarehouseConfig
from data.dataset_split import (
    DEFAULT_FLAT_SELECTION_PATH,
    RANDOM_30_70,
    build_algorithm_dataset,
    dataset_id_for_explicit_items,
)
from data.loader import DiskDataLoader
from data.utils import get_circular_trace


LOGGER = logging.getLogger(__name__)


class BaseAlgorithm(ABC):
    """Shared simulator and dataset split for all placement algorithms.

    The resource state follows the original implementation: dimension 0 is
    provisioned disk capacity and dimension 1 is bandwidth.  A disk is placed
    at each simulated timestamp, while its circular weekly trace is used over
    the complete placement and evaluation horizon.
    """

    def __init__(
        self,
        algorithm_name: str,
        *,
        train_items: pd.DataFrame | None = None,
        test_items: pd.DataFrame | None = None,
        disks_trace: dict[int, dict[str, pd.DataFrame]] | None = None,
        loader: DiskDataLoader | None = None,
        disk_limit: int | None = None,
        random_state: int = 42,
        dataset_mode: str = RANDOM_30_70,
        flat_selection_path: Path = DEFAULT_FLAT_SELECTION_PATH,
    ) -> None:
        self.algorithm_name = algorithm_name
        self.loader = loader or DiskDataLoader()
        self.dataset_mode = dataset_mode
        self.dataset_split_random_state = DataConfig.DATASET_SPLIT_RANDOM_STATE
        self.capacity_mean, self.bandwidth_mean = (
            WarehouseConfig.resource_means(dataset_mode)
        )
        self.warehouses_max = np.asarray(
            WarehouseConfig.warehouse_max(dataset_mode), dtype=np.float64
        )
        self.warehouse_number = WarehouseConfig.WAREHOUSE_NUMBER
        self.resource_dimension_number = 2
        self.disk_limit = disk_limit
        self.random_state = random_state
        self.flat_selection_path = Path(flat_selection_path)

        # Keep the effective monitoring settings of ../tidal's placement base,
        # but make them explicit configuration instead of hidden literals.
        self.violation_window_size = int(
            ModelConfig.PLACEMENT_VIOLATION_WINDOW_SIZE
        )
        self.max_violation_occurrence = int(
            ModelConfig.PLACEMENT_MAX_VIOLATION_OCCURRENCE
        )
        if self.violation_window_size < 1:
            raise ValueError("placement violation window must be positive")
        if self.max_violation_occurrence < 1:
            raise ValueError("placement violation threshold must be positive")
        if self.warehouses_max.shape != (self.warehouse_number, 2):
            raise ValueError(
                "warehouse max matrix must have shape "
                f"({self.warehouse_number}, 2), got {self.warehouses_max.shape}"
            )
        if not np.isfinite(self.warehouses_max).all() or np.any(
            self.warehouses_max <= 0
        ):
            raise ValueError("all warehouse limits must be finite and positive")
        if DataConfig.EVALUATE_TIME_NUMBER < 1:
            raise ValueError("DataConfig.EVALUATE_TIME_NUMBER must be positive")
        if disk_limit is not None and disk_limit < 1:
            raise ValueError("disk_limit must be positive")

        self.dataset_all_items: pd.DataFrame | None = None
        self.dataset_train_indices: np.ndarray | None = None
        self.dataset_placement_indices: np.ndarray | None = None
        if train_items is None and test_items is None:
            dataset = build_algorithm_dataset(
                self.loader,
                mode=dataset_mode,
                random_state=self.dataset_split_random_state,
                flat_selection_path=self.flat_selection_path,
            )
            self.dataset_all_items = dataset.all_items
            self.dataset_train_indices = dataset.train_indices
            self.dataset_placement_indices = dataset.placement_indices
            self.train_items = dataset.train_items
            self.test_items = dataset.placement_items
            self.dataset_id = dataset.dataset_id
            self.dataset_manifest_dir = dataset.write_manifest()
            self.dataset_unused_count = dataset.unused_count
            self._validate_configured_resource_means()
        elif train_items is not None and test_items is not None:
            self.train_items = train_items.reset_index(drop=True).copy()
            self.test_items = test_items.reset_index(drop=True).copy()
            self.dataset_id = dataset_id_for_explicit_items(
                dataset_mode,
                self.dataset_split_random_state,
                self.train_items,
                self.test_items,
            )
            self.dataset_manifest_dir = None
            self.dataset_unused_count = 0
        else:
            raise ValueError(
                "train_items and test_items must either both be provided or "
                "both be omitted"
            )

        self.placement_item_count = min(
            len(self.test_items),
            self.disk_limit if self.disk_limit is not None else len(self.test_items),
        )
        if self.placement_item_count < 1:
            raise ValueError("placement dataset is empty")
        self.experiment_id = f"{self.dataset_id}_algseed{self.random_state}"
        self.output_dir = (
            Path(getattr(DirConfig, f"{algorithm_name}_DIR"))
            / self.experiment_id
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.disks_trace = disks_trace

        self.place_items_number_list: list[int] = []
        self.start_time: float | None = None
        self.end_time: float | None = None
        self.last_placements = np.empty(0, dtype=np.int64)
        self.last_available_items = pd.DataFrame()
        self.reset_state()

    def reset_state(self) -> None:
        """Reset all mutable warehouse state before an independent episode."""
        trace_length = self.placement_item_count + DataConfig.EVALUATE_TIME_NUMBER
        self.current_time = -1
        self.warehouses_trace = np.zeros(
            (
                trace_length,
                self.warehouse_number,
                self.resource_dimension_number,
            ),
            dtype=np.float64,
        )
        self.warehouses_resource_allocated = np.zeros(
            (self.warehouse_number, self.resource_dimension_number),
            dtype=np.float64,
        )
        self.warehouses_cannot_use_by_monitor = np.zeros(
            self.warehouse_number, dtype=bool
        )
        self.violation_time_queues = [
            deque(maxlen=self.max_violation_occurrence)
            for _ in range(self.warehouse_number)
        ]
        self.peak_to_average_ratio = np.zeros(self.warehouse_number)
        self.constraint_fallback_counts: dict[str, int] = {}
        self.negative_peak_predictions_clipped = 0

    def record_constraint_fallback(self, reason: str) -> None:
        """Record preserved force-placement fallbacks without flooding logs."""
        count = self.constraint_fallback_counts.get(reason, 0) + 1
        self.constraint_fallback_counts[reason] = count
        if count == 1 or count % 500 == 0:
            LOGGER.warning(
                "%s found no eligible warehouse for %s; preserving the "
                "original force-placement policy (count=%d)",
                self.algorithm_name,
                reason,
                count,
            )

    def _ensure_traces_loaded(self) -> None:
        if self.disks_trace is None:
            LOGGER.info("loading the complete trace database")
            self.disks_trace = self.loader.load_all_trace()

    def run(self) -> dict[str, Any]:
        """Run placement episode(s), evaluate the final one, and save outputs."""
        metrics: dict[str, Any] | None = None
        for episode in range(ModelConfig.EPISODES):
            LOGGER.info(
                "%s episode %d/%d",
                self.algorithm_name,
                episode + 1,
                ModelConfig.EPISODES,
            )
            self.reset_state()
            self.start_time = time.perf_counter()
            items = self.load_and_preprocess_items()
            self.last_placements, self.last_available_items = self.place_item(items)
            self.end_time = time.perf_counter()
            metrics = self.evaluate_warehouses()
            metrics["runtime_seconds"] = self.end_time - self.start_time
            metrics["placed_items"] = int(np.sum(self.last_placements >= 0))
            metrics["requested_items"] = int(len(self.last_placements))
            metrics["episode"] = episode + 1
            metrics["dataset"] = {
                "dataset_id": self.dataset_id,
                "experiment_id": self.experiment_id,
                "mode": self.dataset_mode,
                "training_items": len(self.train_items),
                "placement_pool_items": len(self.test_items),
                "requested_placement_items": self.placement_item_count,
                "unused_items": self.dataset_unused_count,
                "split_random_state": self.dataset_split_random_state,
                "algorithm_random_state": self.random_state,
                "placement_capacity_sum": float(
                    pd.to_numeric(self.test_items["disk_capacity"]).sum()
                ),
                "placement_average_bandwidth_sum": float(
                    pd.to_numeric(self.test_items["avg_bandwidth"]).sum()
                ),
                "capacity_mean_per_warehouse": self.capacity_mean,
                "bandwidth_mean_per_warehouse": self.bandwidth_mean,
            }
            self.write_result(metrics)
            self.write_placements()
        assert metrics is not None
        LOGGER.info(
            "%s completed in %.3f seconds",
            self.algorithm_name,
            metrics["runtime_seconds"],
        )
        return metrics

    def _validate_configured_resource_means(self) -> None:
        required = ["disk_capacity", "avg_bandwidth"]
        missing = [column for column in required if column not in self.test_items]
        if missing:
            raise ValueError(
                f"placement dataset misses resource columns: {missing}"
            )
        capacity = pd.to_numeric(
            self.test_items["disk_capacity"], errors="raise"
        ).to_numpy(dtype=np.float64)
        bandwidth = pd.to_numeric(
            self.test_items["avg_bandwidth"], errors="raise"
        ).to_numpy(dtype=np.float64)
        if (
            not np.isfinite(capacity).all()
            or not np.isfinite(bandwidth).all()
            or np.any(capacity < 0)
            or np.any(bandwidth < 0)
        ):
            raise ValueError(
                "placement capacity and average bandwidth must be finite and "
                "non-negative"
            )
        configured_capacity_sum = self.capacity_mean * self.warehouse_number
        configured_bandwidth_sum = self.bandwidth_mean * self.warehouse_number
        actual_capacity_sum = float(capacity.sum())
        actual_bandwidth_sum = float(bandwidth.sum())
        if not np.isclose(
            configured_capacity_sum,
            actual_capacity_sum,
            rtol=1e-12,
            atol=1e-6,
        ):
            raise ValueError(
                "configured capacity mean does not match the placement pool: "
                f"{configured_capacity_sum} != {actual_capacity_sum}"
            )
        if not np.isclose(
            configured_bandwidth_sum,
            actual_bandwidth_sum,
            rtol=1e-12,
            atol=1e-6,
        ):
            raise ValueError(
                "configured bandwidth mean does not match the placement pool: "
                f"{configured_bandwidth_sum} != {actual_bandwidth_sum}"
            )

    @abstractmethod
    def load_and_preprocess_items(self) -> pd.DataFrame:
        """Prepare test items before placement."""

    @abstractmethod
    def select_warehouse(self, item: pd.Series) -> int:
        """Return the warehouse selected for one disk, or -1 if unavailable."""

    def additional_state_update(
        self, selected_warehouse: int, item: pd.Series
    ) -> None:
        """Update algorithm-specific predicted state after actual placement."""

    def _sample_items(self, items: pd.DataFrame) -> pd.DataFrame:
        count = min(self.placement_item_count, len(items))
        if count == 0:
            return items.iloc[0:0].copy()
        return items.sample(
            n=count, replace=False, random_state=self.random_state
        ).reset_index(drop=True)

    def place_item(
        self, items: pd.DataFrame
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Place a deterministic random sample using the subclass policy."""
        if items.empty:
            raise ValueError(f"{self.algorithm_name} received no items to place")
        required = ["cluster_index", "disk_ID", "disk_capacity"]
        missing = [column for column in required if column not in items.columns]
        if missing:
            raise ValueError(
                f"{self.algorithm_name} placement items miss columns: {missing}"
            )
        capacity = pd.to_numeric(items["disk_capacity"], errors="coerce")
        if not np.isfinite(capacity.to_numpy(dtype=np.float64)).all() or (
            capacity < 0
        ).any():
            raise ValueError("disk_capacity must be finite and non-negative")
        self._ensure_traces_loaded()
        available_items = self._sample_items(items)
        LOGGER.info(
            "%s starts placing %d disks", self.algorithm_name, len(available_items)
        )
        placements = np.full(len(available_items), -1, dtype=np.int64)
        for position, (_, item) in enumerate(
            tqdm(
                available_items.iterrows(),
                total=len(available_items),
                desc=f"{self.algorithm_name} placement",
            )
        ):
            self.current_time += 1
            selected_warehouse = int(self.select_warehouse(item))
            placements[position] = selected_warehouse
            if selected_warehouse < 0:
                LOGGER.warning(
                    "%s could not place cluster=%s disk=%s at time=%d",
                    self.algorithm_name,
                    item.get("cluster_index"),
                    item.get("disk_ID"),
                    self.current_time,
                )
                continue
            if selected_warehouse >= self.warehouse_number:
                raise IndexError(
                    f"selected warehouse {selected_warehouse} is outside "
                    f"[0, {self.warehouse_number})"
                )
            self.update_warehouse_state(selected_warehouse, item)
            self.monitor_warning_violation()

        LOGGER.info(
            "%s placed %d/%d disks",
            self.algorithm_name,
            int(np.sum(placements >= 0)),
            len(placements),
        )
        return placements, available_items

    def _disk_circular_resource_trace(
        self, item: pd.Series, trace_len: int
    ) -> np.ndarray:
        assert self.disks_trace is not None
        cluster_index = int(item["cluster_index"])
        disk_id = str(item["disk_ID"])
        try:
            disk_trace = self.disks_trace[cluster_index][disk_id]
        except KeyError as exc:
            raise KeyError(
                f"trace not found for cluster={cluster_index}, disk={disk_id}"
            ) from exc
        circular_trace = get_circular_trace(disk_trace, trace_len)
        if circular_trace is None:
            raise ValueError(
                f"cannot make a circular trace for cluster={cluster_index}, "
                f"disk={disk_id}"
            )
        bandwidth = np.asarray(circular_trace[:, 0], dtype=np.float64)
        if bandwidth.shape != (trace_len,):
            raise ValueError(
                f"circular trace for cluster={cluster_index}, disk={disk_id} "
                f"has length {len(bandwidth)}, expected {trace_len}"
            )
        if not np.isfinite(bandwidth).all() or np.any(bandwidth < 0):
            raise ValueError(
                f"bandwidth trace for cluster={cluster_index}, disk={disk_id} "
                "must be finite and non-negative"
            )
        capacity = np.full(trace_len, float(item["disk_capacity"]))
        return np.column_stack((capacity, bandwidth))

    def update_warehouse_state(
        self, selected_warehouse: int, item: pd.Series
    ) -> None:
        circular_trace = self._disk_circular_resource_trace(
            item, len(self.warehouses_trace)
        )
        self.warehouses_resource_allocated[selected_warehouse, 0] += float(
            item["disk_capacity"]
        )
        self.warehouses_trace[:, selected_warehouse] += circular_trace
        self.additional_state_update(selected_warehouse, item)

    def check_warehouse_overload_after_placement(
        self, item: pd.Series
    ) -> np.ndarray:
        future_trace = self._disk_circular_resource_trace(
            item, self.placement_item_count
        )
        after_bandwidth = (
            self.warehouses_trace[: self.placement_item_count, :, 1]
            + future_trace[:, 1, np.newaxis]
        )
        utilization = after_bandwidth / self.warehouses_max[:, 1]
        return (
            np.sum(utilization >= 1.0, axis=0)
            <= DataConfig.MAX_OVERLOAD_LIFETIME_OCCURRENCE
        )

    def monitor_warning_violation(self) -> None:
        """Apply the original sliding-window SLA monitor."""
        for warehouse in range(self.warehouse_number):
            if self.warehouses_cannot_use_by_monitor[warehouse]:
                continue
            if np.any(
                self.warehouses_trace[self.current_time, warehouse]
                > self.warehouses_max[warehouse]
            ):
                queue = self.violation_time_queues[warehouse]
                queue.append(self.current_time)
                while (
                    len(queue) >= 2
                    and queue[-1] - queue[0] >= self.violation_window_size
                ):
                    queue.popleft()
                if len(queue) >= self.max_violation_occurrence:
                    self.warehouses_cannot_use_by_monitor[warehouse] = True
                    LOGGER.warning(
                        "%s monitor disabled warehouse %d at placement time %d "
                        "after %d violations within %d slots",
                        self.algorithm_name,
                        warehouse,
                        self.current_time,
                        len(queue),
                        self.violation_window_size,
                    )

    def evaluate_warehouses(self) -> dict[str, Any]:
        """Calculate the placement metrics used by the original simulator."""
        start = self.placement_item_count
        stop = start + DataConfig.EVALUATE_TIME_NUMBER
        evaluation_trace = self.warehouses_trace[start:stop]
        utilization = evaluation_trace / self.warehouses_max[np.newaxis, :, :]
        bandwidth_utilization = utilization[:, :, 1]

        utilization_mean = utilization.mean(axis=0)
        violation_count = (bandwidth_utilization >= 1.0).sum(axis=0)
        mean_across_warehouses = utilization.mean(axis=1).mean(axis=0)
        std_across_warehouses = utilization.std(axis=1).mean(axis=0)
        load_imbalance = np.divide(
            std_across_warehouses,
            mean_across_warehouses,
            out=np.zeros_like(std_across_warehouses),
            where=mean_across_warehouses != 0,
        )

        all_durations: list[list[int]] = []
        max_durations = np.zeros(self.warehouse_number, dtype=np.int64)
        for warehouse in range(self.warehouse_number):
            series = bandwidth_utilization[:, warehouse] >= 1.0
            transitions = np.diff(
                np.concatenate(([False], series, [False])).astype(np.int8)
            )
            starts = np.flatnonzero(transitions == 1)
            ends = np.flatnonzero(transitions == -1)
            durations = (ends - starts).astype(np.int64)
            all_durations.append(durations.tolist())
            if len(durations):
                max_durations[warehouse] = int(durations.max())

        average_bandwidth = bandwidth_utilization.mean(axis=0)
        peak_bandwidth = bandwidth_utilization.max(axis=0)
        self.peak_to_average_ratio = np.divide(
            peak_bandwidth,
            average_bandwidth,
            out=np.zeros_like(peak_bandwidth),
            where=average_bandwidth != 0,
        )
        imbalance_by_window = self.evaluate_imbalance_in_one_day(utilization)
        self._plot_warehouse_trace(bandwidth_utilization)

        return {
            "algorithm": self.algorithm_name,
            "utilization_mean_by_warehouse": utilization_mean.tolist(),
            "average_utilization": utilization_mean.mean(axis=0).tolist(),
            "violation_count_by_warehouse": violation_count.tolist(),
            "average_violation_count": float(violation_count.mean()),
            "max_violation_duration_by_warehouse": max_durations.tolist(),
            "average_max_violation_duration": float(max_durations.mean()),
            "all_violation_durations": all_durations,
            "load_imbalance": load_imbalance.tolist(),
            "peak_to_average_ratio": self.peak_to_average_ratio.tolist(),
            "average_peak_to_average_ratio": float(
                self.peak_to_average_ratio.mean()
            ),
            "imbalance_by_window": imbalance_by_window,
            "constraint_fallback_counts": self.constraint_fallback_counts.copy(),
            "negative_peak_predictions_clipped": int(
                self.negative_peak_predictions_clipped
            ),
            "monitor_window_size": int(self.violation_window_size),
            "monitor_max_violation_occurrence": int(
                self.max_violation_occurrence
            ),
            "warehouse_capacity_ratio": WarehouseConfig.CAPACITY_RATIO.tolist(),
            "warehouse_bandwidth_ratio": WarehouseConfig.BANDWIDTH_RATIO.tolist(),
        }

    def evaluate_imbalance_in_one_day(
        self, utilization: np.ndarray
    ) -> dict[str, dict[str, list[float] | float]]:
        time_index = pd.date_range(
            start="2025-01-01 00:00:00",
            periods=len(utilization),
            freq="5min",
        )
        bandwidth = pd.DataFrame(
            utilization[:, :, 1],
            index=time_index,
            columns=[f"warehouse_{i}" for i in range(self.warehouse_number)],
        )
        result: dict[str, dict[str, list[float] | float]] = {}
        for window in DataConfig.WINDOWS_LENGTH_IN_ONE_DAY:
            window_means = bandwidth.resample(window).mean()
            daily = window_means.resample("1D")
            daily_mean = daily.mean()
            daily_std = daily.std()
            daily_cv = daily_std.divide(daily_mean.where(daily_mean != 0))
            mean_cv = daily_cv.mean(axis=0).fillna(0.0).to_numpy()
            mean_std = daily_std.mean(axis=0).fillna(0.0).to_numpy()
            mean_var = daily.var().mean(axis=0).fillna(0.0).to_numpy()
            result[window] = {
                "cv": mean_cv.tolist(),
                "mean_cv": float(mean_cv.mean()),
                "std": mean_std.tolist(),
                "var": mean_var.tolist(),
            }
        return result

    def _plot_warehouse_trace(self, bandwidth_utilization: np.ndarray) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(14, 5))
        for warehouse in range(self.warehouse_number):
            ax.plot(
                bandwidth_utilization[:, warehouse],
                linewidth=0.8,
                label=f"warehouse {warehouse}",
            )
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlabel("5-minute time slot")
        ax.set_ylabel("bandwidth utilization")
        ax.set_title(f"{self.algorithm_name} warehouse bandwidth utilization")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(
            self.output_dir / f"{self.algorithm_name}_warehouse_trace.png",
            dpi=180,
        )
        plt.close(fig)

    def write_result(self, metrics: dict[str, Any]) -> None:
        result_path = self.output_dir / f"{self.algorithm_name}_metrics.json"
        with result_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, ensure_ascii=False, indent=2)
        with (self.output_dir / f"{self.algorithm_name}_result.txt").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        LOGGER.info("metrics written to %s", result_path)

    def write_placements(self) -> None:
        if self.last_available_items.empty:
            return
        columns = [
            column
            for column in ("cluster_index", "disk_ID", "disk_capacity")
            if column in self.last_available_items.columns
        ]
        result = self.last_available_items[columns].copy()
        result["selected_warehouse"] = self.last_placements
        result.to_csv(
            self.output_dir / f"{self.algorithm_name}_placements.csv", index=False
        )

    def encode_item(self, items: pd.DataFrame) -> pd.DataFrame:
        if "disk_type" not in items:
            raise ValueError("items miss required column: disk_type")
        encoded = items.copy()
        encoded["disk_type"] = encoded["disk_type"].map(
            {"root": 0, "data": 1}
        )
        if encoded["disk_type"].isna().any():
            unknown = sorted(
                items.loc[encoded["disk_type"].isna(), "disk_type"]
                .astype(str)
                .unique()
                .tolist()
            )
            raise ValueError(f"unsupported disk_type values: {unknown}")
        encoded["disk_type"] = encoded["disk_type"].astype(np.int64)
        return encoded

    @staticmethod
    def validated_numeric_features(
        items: pd.DataFrame,
        columns: list[str],
        *,
        context: str,
    ) -> pd.DataFrame:
        """Select a finite numeric model matrix with a contextual error."""
        missing = [column for column in columns if column not in items.columns]
        if missing:
            raise ValueError(f"{context} misses feature columns: {missing}")
        try:
            features = items.loc[:, columns].apply(pd.to_numeric, errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context} contains non-numeric features") from exc
        values = features.to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            bad_rows = np.flatnonzero(~np.isfinite(values).all(axis=1))[:10]
            raise ValueError(
                f"{context} contains NaN/inf in rows {bad_rows.tolist()}"
            )
        return features
