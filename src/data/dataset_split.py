from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import DirConfig, WarehouseConfig


RANDOM_30_70 = "random_30_70"
FLAT_22023 = "flat_22023"
DATASET_MODES = (RANDOM_30_70, FLAT_22023)
TRAIN_RATIO = 0.30
DEFAULT_FLAT_SELECTION_PATH = (
    Path(DirConfig.MOTIVATION_DIR)
    / "flat_bandwidth_subset_22023_refined"
    / "selected_items.csv"
)


def entity_keys(items: pd.DataFrame) -> np.ndarray:
    required = ["cluster_index", "disk_ID"]
    missing = [column for column in required if column not in items]
    if missing:
        raise ValueError(f"dataset items miss identity columns: {missing}")
    return (
        items["cluster_index"].astype(str)
        + ":"
        + items["disk_ID"].astype(str)
    ).to_numpy(dtype=object)


def _dataset_fingerprint(
    mode: str,
    random_state: int,
    train_items: pd.DataFrame,
    placement_items: pd.DataFrame,
) -> str:
    digest = hashlib.sha256()
    digest.update(f"{mode}\n{random_state}\n".encode())
    for partition, items in (
        ("train", train_items),
        ("placement", placement_items),
    ):
        digest.update(f"{partition}\n".encode())
        for key in entity_keys(items):
            digest.update(str(key).encode())
            digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class AlgorithmDataset:
    mode: str
    random_state: int
    dataset_id: str
    all_items: pd.DataFrame
    train_items: pd.DataFrame
    placement_items: pd.DataFrame
    train_indices: np.ndarray
    placement_indices: np.ndarray
    partition_labels: np.ndarray
    flat_selection_path: Path | None

    @property
    def unused_count(self) -> int:
        return int(np.sum(self.partition_labels == "unused"))

    def write_manifest(self) -> Path:
        output_dir = Path(DirConfig.OUTPUT_DIR) / "datasets" / self.dataset_id
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = pd.DataFrame(
            {
                "source_row_index": np.arange(len(self.all_items)),
                "entity_key": entity_keys(self.all_items),
                "partition": self.partition_labels,
            }
        )
        manifest.to_csv(output_dir / "data_split.csv", index=False)
        capacity_mean, bandwidth_mean = WarehouseConfig.resource_means(self.mode)
        summary: dict[str, Any] = {
            "dataset_id": self.dataset_id,
            "mode": self.mode,
            "random_state": self.random_state,
            "all_items": len(self.all_items),
            "training_items": len(self.train_items),
            "placement_items": len(self.placement_items),
            "unused_items": self.unused_count,
            "placement_capacity_sum": float(
                pd.to_numeric(self.placement_items["disk_capacity"]).sum()
            ),
            "placement_average_bandwidth_sum": float(
                pd.to_numeric(self.placement_items["avg_bandwidth"]).sum()
            ),
            "capacity_mean_per_warehouse": capacity_mean,
            "bandwidth_mean_per_warehouse": bandwidth_mean,
            "warehouse_count": WarehouseConfig.WAREHOUSE_NUMBER,
            "flat_selection_path": (
                str(self.flat_selection_path)
                if self.flat_selection_path is not None
                else None
            ),
        }
        with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
        return output_dir


def dataset_id_for_explicit_items(
    mode: str,
    random_state: int,
    train_items: pd.DataFrame,
    placement_items: pd.DataFrame,
) -> str:
    fingerprint = _dataset_fingerprint(
        mode, random_state, train_items, placement_items
    )
    return f"{mode}_seed{random_state}_{fingerprint[:12]}"


def build_algorithm_dataset(
    loader: Any,
    *,
    mode: str,
    random_state: int,
    flat_selection_path: Path = DEFAULT_FLAT_SELECTION_PATH,
) -> AlgorithmDataset:
    if mode not in DATASET_MODES:
        raise ValueError(
            f"unsupported dataset mode {mode!r}; expected one of {DATASET_MODES}"
        )

    from config.settings import DataConfig

    all_items = loader.load_items(DataConfig.CLUSTER_DIR_LIST).reset_index(drop=True)
    if all_items.empty:
        raise ValueError("the configured all-disk dataset is empty")
    all_keys = pd.Index(entity_keys(all_items))
    if all_keys.has_duplicates:
        duplicates = all_keys[all_keys.duplicated()].unique()[:10]
        raise ValueError(
            "all-disk dataset contains duplicate composite identities: "
            f"{duplicates.tolist()}"
        )

    item_count = len(all_items)
    training_count = int(np.floor(TRAIN_RATIO * item_count))
    rng = np.random.default_rng(random_state)
    selected_path: Path | None = None

    if mode == RANDOM_30_70:
        train_indices = np.sort(
            rng.choice(item_count, size=training_count, replace=False)
        )
        train_mask = np.zeros(item_count, dtype=bool)
        train_mask[train_indices] = True
        placement_indices = np.flatnonzero(~train_mask)
    else:
        selected_path = Path(flat_selection_path)
        if not selected_path.exists():
            raise FileNotFoundError(
                "flat-subset selection does not exist: "
                f"{selected_path}; run select_flat_bandwidth_subset.py with "
                "--subset-size 22023 first"
            )
        selected_items = pd.read_csv(selected_path)
        selected_keys = pd.Index(entity_keys(selected_items))
        if selected_keys.has_duplicates:
            duplicates = selected_keys[selected_keys.duplicated()].unique()[:10]
            raise ValueError(
                "flat-subset selection contains duplicate composite identities: "
                f"{duplicates.tolist()}"
            )
        placement_indices = all_keys.get_indexer(selected_keys)
        if np.any(placement_indices < 0):
            missing = selected_keys[placement_indices < 0][:10]
            raise KeyError(
                "flat-subset disks are absent from the all-disk dataset: "
                f"{missing.tolist()}"
            )
        placement_mask = np.zeros(item_count, dtype=bool)
        placement_mask[placement_indices] = True
        remaining_indices = np.flatnonzero(~placement_mask)
        if training_count > len(remaining_indices):
            raise ValueError(
                f"requested {training_count} training disks but the flat-subset "
                f"complement contains only {len(remaining_indices)}"
            )
        train_indices = np.sort(
            rng.choice(remaining_indices, size=training_count, replace=False)
        )

    partition_labels = np.full(item_count, "unused", dtype=object)
    partition_labels[train_indices] = "training"
    partition_labels[placement_indices] = "placement"
    if np.intersect1d(train_indices, placement_indices).size:
        raise RuntimeError("training and placement partitions overlap")

    train_items = all_items.iloc[train_indices].reset_index(drop=True)
    placement_items = all_items.iloc[placement_indices].reset_index(drop=True)
    dataset_id = dataset_id_for_explicit_items(
        mode,
        random_state,
        train_items,
        placement_items,
    )
    return AlgorithmDataset(
        mode=mode,
        random_state=random_state,
        dataset_id=dataset_id,
        all_items=all_items,
        train_items=train_items,
        placement_items=placement_items,
        train_indices=np.asarray(train_indices, dtype=np.int64),
        placement_indices=np.asarray(placement_indices, dtype=np.int64),
        partition_labels=partition_labels,
        flat_selection_path=selected_path,
    )
