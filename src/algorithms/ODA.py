from __future__ import annotations

import numpy as np
import pandas as pd

from .base_algorithm import BaseAlgorithm


class ODA(BaseAlgorithm):
    """Online disk allocation: balance provisioned capacity utilization."""

    def __init__(self, **kwargs) -> None:
        super().__init__("ODA", **kwargs)

    def load_and_preprocess_items(self) -> pd.DataFrame:
        return self.test_items.copy()

    def select_warehouse(self, item: pd.Series) -> int:
        disk_capacity = float(item["disk_capacity"])
        capacity_mask = (
            self.warehouses_resource_allocated[:, 0] + disk_capacity
            <= self.warehouses_max[:, 0]
        )
        # Preserve the original simulation policy: if every capacity constraint
        # is exceeded, still choose the least-utilized warehouse.
        if not capacity_mask.any():
            self.record_constraint_fallback("capacity")
            capacity_mask = np.ones_like(capacity_mask, dtype=bool)
        eligible = np.flatnonzero(capacity_mask)
        utilization = (
            self.warehouses_resource_allocated[eligible, 0]
            / self.warehouses_max[eligible, 0]
        )
        return int(eligible[np.argmin(utilization)])
