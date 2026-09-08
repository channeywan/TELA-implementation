"""
Original-policy equal-overload-budget utilization experiment for SCDA vs. TELA.

Core semantics
--------------
For each method and each target overload budget:
  1. Keep the method's original online placement policy: select_warehouse().
  2. Preserve TELA's online monitor stop-loss mechanism only for TELA/TIDAL:
     if one warehouse has N overload observations within the past M placement
     steps, mark that warehouse unavailable for future TELA/TIDAL placement.
     SCDA does not use this monitor mechanism in this experiment.
  3. Add an extra oracle admission-control mask shared by both methods:
     each warehouse has the same future evaluation-window overload budget.
     A candidate disk is committed only if placing it on the selected warehouse
     keeps that warehouse's future overload count <= TARGET_VIOLATIONS.
     If the selected warehouse cannot admit the candidate, the wrapper asks the
     original policy to reselect under a temporary per-item ban. A warehouse is
     globally oracle-full once its current overload count reaches the target.
  4. The experiment stops only when all warehouses are oracle-full, all sampled
     requests are consumed, or no feasible placement is found for the remaining
     request stream under the original policy and the oracle mask.
  5. Report average bandwidth utilization under the same per-warehouse overload
     budget.

This version fixes three issues in earlier scripts:
  - monitor_warning_violation() is only applied to TELA/TIDAL, not SCDA.
  - the equal-overload budget is enforced per warehouse, not cluster-total.
  - one warehouse hitting the budget no longer stops the whole experiment; that
    warehouse is masked out while placement continues on the others.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import logging
import os
from collections import deque
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config.settings import DataConfig, DirConfig, ModelConfig, WarehouseConfig


LOGGER = logging.getLogger("equal_violation_utilization")

# Convenient knobs for TELA/TIDAL's online monitor.
# Semantics: if a warehouse observes at least N overload events within the past
# M placement steps, TELA/TIDAL marks it unavailable for future placements.
DEFAULT_MONITOR_WINDOW_SIZE_M = 1600
DEFAULT_MONITOR_OVERLOAD_THRESHOLD_N = 650

# Equal-overload budgets. Each value means:
#   every warehouse has at most target final evaluation-window overload occurrences.
# A warehouse that reaches target is marked oracle-full; placement continues until
# all warehouses are oracle-full or the sampled request stream is exhausted.
DEFAULT_TARGET_VIOLATIONS_LIST = [1, 15, 30, 50]


@dataclass
class EpisodeResult:
    target_violations: int
    episode: int
    method: str
    items_placed: int
    # The stopping metric: max per-warehouse overload occurrences.
    final_max_violations_per_warehouse: int
    # Sanity check only: cluster-wide total overload occurrences.
    final_total_violations: int
    avg_bandwidth_utilization: float
    skipped_no_warehouse: int
    skipped_bad_trace: int
    skipped_budget_infeasible: int
    oracle_full_warehouses: int
    monitor_disabled_warehouses: int


# -----------------------------------------------------------------------------
# Imports and data loading
# -----------------------------------------------------------------------------


def import_algorithm_classes(algorithm_package: str | None):
    """
    Import SCDA and TELA classes from the project package.

    The uploaded implementation uses relative imports inside SCDA.py/TELA.py,
    so these modules should normally be imported as package modules, e.g.:
        from algorithms.SCDA import SCDA
        from algorithms.TELA import TELA

    If your package directory is not `algorithms`, pass it via
    --algorithm-package.
    """
    candidates: List[str] = []
    if algorithm_package:
        candidates.append(algorithm_package)
    candidates.extend(["algorithms", "algorithm", "placement", "scheduler"])

    errors = []
    for package in candidates:
        try:
            scda_module = importlib.import_module(f"{package}.SCDA")
            tela_module = importlib.import_module(f"{package}.TELA")
            return scda_module.SCDA, tela_module.TELA
        except Exception as exc:
            errors.append(f"{package}: {repr(exc)}")

    raise ImportError(
        "Cannot import SCDA/TELA. Put this script at the project root or pass "
        "--algorithm-package <your_algorithm_package>. Tried:\n" + "\n".join(errors)
    )


def load_train_test_items(loader, *, test_size: float, use_all_as_test: bool) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the same item DataFrame used by the original project.

    The uploaded BaseAlgorithm shows two historical choices:
      - loader.load_selected_items(), then train_test_split(...)
      - loader.load_items(DataConfig.CLUSTER_DIR_LIST), then test=train

    This function tries load_selected_items() first. If unavailable, it falls
    back to load_items(DataConfig.CLUSTER_DIR_LIST).
    """
    try:
        items = loader.load_selected_items()
        LOGGER.info("Loaded items using loader.load_selected_items(): %d", len(items))
    except Exception as exc_selected:
        LOGGER.warning("loader.load_selected_items() failed: %s", repr(exc_selected))
        try:
            items = loader.load_items(DataConfig.CLUSTER_DIR_LIST)
            LOGGER.info("Loaded items using loader.load_items(DataConfig.CLUSTER_DIR_LIST): %d", len(items))
        except Exception as exc_cluster:
            raise RuntimeError(
                "Failed to load items from both load_selected_items() and "
                "load_items(DataConfig.CLUSTER_DIR_LIST)."
            ) from exc_cluster

    if not isinstance(items, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(items)}")

    items = items.copy()

    if use_all_as_test:
        train_items = items.copy()
        test_items = items.copy()
    else:
        train_items, test_items = train_test_split(items, test_size=test_size, random_state=42)

    LOGGER.info("train_items=%d, test_items=%d", len(train_items), len(test_items))
    return train_items.copy(), test_items.copy()


# -----------------------------------------------------------------------------
# Runtime state management
# -----------------------------------------------------------------------------


def configure_monitor(alg, monitor_window_size_m: int, monitor_overload_threshold_n: int) -> None:
    """Configure the algorithm's online monitor parameters.

    The monitor is only invoked for TELA/TIDAL in commit_item_with_original_update(),
    but the fields are set on both algorithm objects so reset_runtime_state() can
    recreate queues consistently.
    """
    alg.violation_window_size = int(monitor_window_size_m)
    alg.max_violation_occurrence = int(monitor_overload_threshold_n)


def reset_runtime_state(alg) -> None:
    """Reset only runtime placement/evaluation state; keep loaded models/traces."""
    alg.current_time = -1
    alg.warehouses_trace = np.zeros(
        (
            DataConfig.EVALUATE_TIME_NUMBER + DataConfig.DISK_NUMBER,
            alg.warehouse_number,
            alg.resource_dimension_number,
        ),
        dtype=float,
    )
    alg.warehouses_resource_allocated = np.zeros(
        (alg.warehouse_number, alg.resource_dimension_number), dtype=float
    )
    alg.warehouses_cannot_use_by_monitor = np.zeros(alg.warehouse_number, dtype=float)
    alg.violation_time_queues = [
        deque(maxlen=alg.max_violation_occurrence) for _ in range(alg.warehouse_number)
    ]

    # TELA-specific runtime state.
    if hasattr(alg, "warehouse_burst_type_counts"):
        alg.warehouse_burst_type_counts = np.zeros(
            (WarehouseConfig.WAREHOUSE_NUMBER, ModelConfig.TELA_CLUSTER_K), dtype=int
        )
    if hasattr(alg, "overload_duration"):
        alg.overload_duration = None
    if hasattr(alg, "violation_count"):
        alg.violation_count = []


def get_item_circular_trace(alg, item: pd.Series) -> np.ndarray | None:
    """
    Build the same circular trace used by BaseAlgorithm.update_warehouse_state().

    Return shape:
      [DataConfig.EVALUATE_TIME_NUMBER + DataConfig.DISK_NUMBER, 2]
    Columns:
      [capacity, bandwidth]
    """
    cluster_index = item["cluster_index"]
    disk_id = item["disk_ID"]
    disk_capacity = item["disk_capacity"]

    try:
        disk_trace_bandwidth = alg.disks_trace[cluster_index][disk_id]
        first_day_line = alg._iterate_first_day(disk_trace_bandwidth["timestamp"])
        circular_trace = alg._get_circular_trace(
            disk_trace_bandwidth,
            disk_capacity,
            first_day_line,
            DataConfig.EVALUATE_TIME_NUMBER + DataConfig.DISK_NUMBER,
        )
        return circular_trace
    except Exception as exc:
        LOGGER.warning(
            "Failed to build circular trace: alg=%s cluster=%s disk=%s err=%s",
            alg.algorithm_name,
            cluster_index,
            disk_id,
            repr(exc),
        )
        return None


def commit_item_with_original_update(
    alg,
    selected_warehouse: int,
    item: pd.Series,
    circular_trace: np.ndarray,
) -> None:
    """
    Commit one item using the original algorithm semantics.

    This is equivalent to BaseAlgorithm.update_warehouse_state() followed by
    BaseAlgorithm.monitor_warning_violation(), but it reuses the already-built
    circular_trace so that the target-budget precheck and the committed update
    operate on the same trace.
    """
    alg.warehouses_resource_allocated[selected_warehouse][0] += item["disk_capacity"]
    alg.warehouses_trace[:, selected_warehouse, :] += circular_trace

    # Preserve the subclass-specific state update.
    alg.additional_state_update(selected_warehouse, item)

    # Preserve TELA/TIDAL's original online stop-loss mechanism only for TELA/TIDAL.
    # SCDA is intentionally not given the monitor full-warehouse mechanism here.
    if getattr(alg, "algorithm_name", "") in {"TELA", "TIDAL"}:
        alg.monitor_warning_violation()


# -----------------------------------------------------------------------------
# Metrics and candidate target-budget check
# -----------------------------------------------------------------------------


def evaluation_trace_from_full_trace(full_trace: np.ndarray) -> np.ndarray:
    """Trace segment used for final evaluation, matching BaseAlgorithm.evaluate_warehouses()."""
    return full_trace[DataConfig.DISK_NUMBER:]


def evaluation_trace(alg) -> np.ndarray:
    return evaluation_trace_from_full_trace(alg.warehouses_trace)


def overload_counts_per_warehouse_from_trace(
    full_trace: np.ndarray,
    warehouses_max: np.ndarray,
    violation_resource: str = "bandwidth",
) -> np.ndarray:
    """
    Return per-warehouse overload occurrence counts in the evaluation trace.

    This is the basis of the equal-overload budget:
      max(overload_counts_per_warehouse) <= target_violations

    violation_resource:
      - "bandwidth": bandwidth utilization >= 1.0 counts as overload.
      - "any": capacity or bandwidth utilization >= 1.0 counts as overload.
    """
    eval_trace = evaluation_trace_from_full_trace(full_trace)
    util_trace = eval_trace / warehouses_max

    if violation_resource == "bandwidth":
        violated = util_trace[:, :, 1] >= 1.0
    elif violation_resource == "any":
        violated = np.any(util_trace >= 1.0, axis=2)
    else:
        raise ValueError("violation_resource must be 'bandwidth' or 'any'")

    return violated.sum(axis=0).astype(int)


def max_overload_occurrences_from_trace(
    full_trace: np.ndarray,
    warehouses_max: np.ndarray,
    violation_resource: str = "bandwidth",
) -> int:
    counts = overload_counts_per_warehouse_from_trace(
        full_trace,
        warehouses_max,
        violation_resource=violation_resource,
    )
    return int(np.max(counts)) if len(counts) else 0


def total_overload_occurrences_from_trace(
    full_trace: np.ndarray,
    warehouses_max: np.ndarray,
    violation_resource: str = "bandwidth",
) -> int:
    counts = overload_counts_per_warehouse_from_trace(
        full_trace,
        warehouses_max,
        violation_resource=violation_resource,
    )
    return int(np.sum(counts))


def overload_counts_per_warehouse(alg, violation_resource: str = "bandwidth") -> np.ndarray:
    return overload_counts_per_warehouse_from_trace(
        alg.warehouses_trace,
        alg.warehouses_max,
        violation_resource=violation_resource,
    )


def max_overload_occurrences(alg, violation_resource: str = "bandwidth") -> int:
    return max_overload_occurrences_from_trace(
        alg.warehouses_trace,
        alg.warehouses_max,
        violation_resource=violation_resource,
    )


def total_overload_occurrences(alg, violation_resource: str = "bandwidth") -> int:
    return total_overload_occurrences_from_trace(
        alg.warehouses_trace,
        alg.warehouses_max,
        violation_resource=violation_resource,
    )


def candidate_overload_occurrences_for_warehouse(
    alg,
    selected_warehouse: int,
    circular_trace: np.ndarray,
    violation_resource: str = "bandwidth",
) -> int:
    """
    Compute overload occurrences of selected_warehouse if the candidate item
    were committed there.

    This function does not mutate algorithm state and does not change monitor
    queues. Only the selected warehouse can change, so this avoids copying the
    full cluster trace.
    """
    candidate_full_trace = alg.warehouses_trace[:, selected_warehouse, :] + circular_trace
    candidate_eval_trace = evaluation_trace_from_full_trace(candidate_full_trace)
    util_trace = candidate_eval_trace / alg.warehouses_max[selected_warehouse]

    if violation_resource == "bandwidth":
        violated = util_trace[:, 1] >= 1.0
    elif violation_resource == "any":
        violated = np.any(util_trace >= 1.0, axis=1)
    else:
        raise ValueError("violation_resource must be 'bandwidth' or 'any'")

    return int(np.sum(violated))


def select_warehouse_with_oracle_mask(
    alg,
    item: pd.Series,
    oracle_full_mask: np.ndarray,
    per_item_forbidden_mask: np.ndarray,
) -> int:
    """
    Call the algorithm's original select_warehouse(), but make warehouses in
    oracle_full_mask or per_item_forbidden_mask ineligible for this selection.

    SCDA's current implementation ignores monitor_mask, so masking must be
    enforced outside the algorithm. We do this by temporarily making masked
    warehouses fail the original capacity_mask test. The algorithm state is
    restored immediately after selection.
    """
    forbidden_mask = np.asarray(oracle_full_mask, dtype=bool) | np.asarray(per_item_forbidden_mask, dtype=bool)
    if np.all(forbidden_mask):
        return -1

    old_capacity_alloc = alg.warehouses_resource_allocated[:, 0].copy()
    try:
        # Make forbidden warehouses fail:
        # warehouses_resource_allocated[w,0] + item.disk_capacity <= warehouses_max[w,0]
        alg.warehouses_resource_allocated[forbidden_mask, 0] = (
            alg.warehouses_max[forbidden_mask, 0] + float(item["disk_capacity"]) + 1.0
        )
        selected_warehouse = alg.select_warehouse(item)
    finally:
        alg.warehouses_resource_allocated[:, 0] = old_capacity_alloc

    if selected_warehouse != -1 and forbidden_mask[selected_warehouse]:
        # This should not happen, but keep the wrapper fail-safe.
        return -1
    return int(selected_warehouse)


def average_utilization(alg) -> float:
    """
    Final single metric in this backup version: mean bandwidth utilization.

    Average over:
      - timestamps
      - warehouses
      - bandwidth dimension only

    Values are not clipped at 1.0.
    The trace/resource dimension convention follows BaseAlgorithm:
      dim 0 = capacity, dim 1 = bandwidth.
    """
    eval_trace = evaluation_trace(alg)
    util_trace = eval_trace / alg.warehouses_max
    bandwidth_util_trace = util_trace[:, :, 1]
    return float(np.mean(bandwidth_util_trace))


# -----------------------------------------------------------------------------
# Experiment loop
# -----------------------------------------------------------------------------


def make_available_items(preprocessed_items: pd.DataFrame, *, seed: int) -> pd.DataFrame:
    """
    Match BaseAlgorithm.place_item() as closely as possible:
      available_items = items.sample(n=disk_number, replace=False, random_state=42)

    The only extension is that seed can vary by episode when requested.
    """
    disk_number = min(DataConfig.DISK_NUMBER, len(preprocessed_items))
    return preprocessed_items.sample(n=disk_number, replace=False, random_state=seed)


def run_one_episode(
    alg,
    preprocessed_items: pd.DataFrame,
    *,
    target_violations: int,
    episode: int,
    base_seed: int,
    violation_resource: str,
) -> EpisodeResult:
    reset_runtime_state(alg)

    seed = base_seed + episode
    available_items = make_available_items(preprocessed_items, seed=seed)

    items_placed = 0
    skipped_no_warehouse = 0
    skipped_bad_trace = 0
    skipped_budget_infeasible = 0

    # Oracle per-warehouse admission-control mask shared by SCDA and TELA.
    # A warehouse becomes oracle-full once its current final evaluation-window
    # overload count reaches target_violations. Unlike earlier scripts, this
    # does not stop the whole experiment until all warehouses are full.
    oracle_full_mask = np.zeros(alg.warehouse_number, dtype=bool)

    final_max_violations_per_warehouse = 0
    final_total_violations = 0

    for _, item in tqdm(
        available_items.iterrows(),
        total=len(available_items),
        desc=f"{alg.algorithm_name} target={target_violations} episode={episode}",
    ):
        if np.all(oracle_full_mask):
            LOGGER.info(
                "%s stopped: all warehouses are oracle-full under target=%d after placing %d items",
                alg.algorithm_name,
                target_violations,
                items_placed,
            )
            break

        # Preserve the original placement-time semantics: BaseAlgorithm increments
        # current_time once per request considered, not once per successful commit.
        alg.current_time += 1

        circular_trace = get_item_circular_trace(alg, item)
        if circular_trace is None:
            skipped_bad_trace += 1
            continue

        # Per-item temporary ban. If the original policy first selects a warehouse
        # where this specific disk would exceed the per-warehouse budget, do not
        # globally declare that warehouse full unless it has already reached the
        # target. Instead, ask the original policy to reselect another warehouse
        # for this same item.
        per_item_forbidden_mask = np.zeros(alg.warehouse_number, dtype=bool)
        placed_this_item = False

        while not np.all(oracle_full_mask | per_item_forbidden_mask):
            selected_warehouse = select_warehouse_with_oracle_mask(
                alg,
                item,
                oracle_full_mask=oracle_full_mask,
                per_item_forbidden_mask=per_item_forbidden_mask,
            )

            if selected_warehouse == -1:
                # The original policy cannot find a warehouse under the current
                # oracle/per-item mask. This request is skipped, matching the
                # original BaseAlgorithm behavior for failed placements.
                skipped_no_warehouse += 1
                break

            candidate_count = candidate_overload_occurrences_for_warehouse(
                alg,
                selected_warehouse,
                circular_trace,
                violation_resource=violation_resource,
            )

            if candidate_count > target_violations:
                # This warehouse cannot admit this item under the equal budget.
                # Temporarily forbid it for this item and try another warehouse.
                per_item_forbidden_mask[selected_warehouse] = True

                # If the warehouse has already reached the budget before this
                # item, mark it globally oracle-full as well.
                current_counts = overload_counts_per_warehouse(
                    alg,
                    violation_resource=violation_resource,
                )
                if current_counts[selected_warehouse] >= target_violations:
                    oracle_full_mask[selected_warehouse] = True

                continue

            # The candidate respects the per-warehouse budget. Commit it using
            # the original update semantics and TELA-only monitor behavior.
            commit_item_with_original_update(alg, selected_warehouse, item, circular_trace)
            items_placed += 1
            placed_this_item = True

            # If the accepted placement saturates this warehouse's oracle budget,
            # mask it for future placements but continue using other warehouses.
            if candidate_count >= target_violations:
                oracle_full_mask[selected_warehouse] = True

            final_max_violations_per_warehouse = max_overload_occurrences(
                alg,
                violation_resource=violation_resource,
            )
            final_total_violations = total_overload_occurrences(
                alg,
                violation_resource=violation_resource,
            )
            break

        if not placed_this_item and np.all(oracle_full_mask):
            LOGGER.info(
                "%s stopped: all warehouses became oracle-full while trying one request, target=%d items=%d",
                alg.algorithm_name,
                target_violations,
                items_placed,
            )
            break

        if not placed_this_item and np.all(oracle_full_mask | per_item_forbidden_mask):
            # This specific request cannot fit in any currently admissible warehouse
            # without exceeding that warehouse's oracle budget. Some warehouses may
            # still be below target and could admit later, smaller requests.
            skipped_budget_infeasible += 1

    final_counts = overload_counts_per_warehouse(alg, violation_resource=violation_resource)
    final_max_violations_per_warehouse = int(np.max(final_counts)) if len(final_counts) else 0
    final_total_violations = int(np.sum(final_counts)) if len(final_counts) else 0
    util = average_utilization(alg)

    return EpisodeResult(
        target_violations=target_violations,
        episode=episode,
        method=alg.algorithm_name,
        items_placed=items_placed,
        final_max_violations_per_warehouse=final_max_violations_per_warehouse,
        final_total_violations=final_total_violations,
        avg_bandwidth_utilization=util,
        skipped_no_warehouse=skipped_no_warehouse,
        skipped_bad_trace=skipped_bad_trace,
        skipped_budget_infeasible=skipped_budget_infeasible,
        oracle_full_warehouses=int(np.sum(oracle_full_mask)),
        monitor_disabled_warehouses=int(np.sum(alg.warehouses_cannot_use_by_monitor)),
    )

def summarize(results: List[EpisodeResult]) -> dict:
    utils = np.array([r.avg_bandwidth_utilization for r in results], dtype=float)
    items = np.array([r.items_placed for r in results], dtype=float)
    max_violations = np.array([r.final_max_violations_per_warehouse for r in results], dtype=float)
    total_violations = np.array([r.final_total_violations for r in results], dtype=float)
    skipped_no_warehouse = np.array([r.skipped_no_warehouse for r in results], dtype=float)
    skipped_bad_trace = np.array([r.skipped_bad_trace for r in results], dtype=float)
    skipped_budget_infeasible = np.array([r.skipped_budget_infeasible for r in results], dtype=float)
    oracle_full = np.array([r.oracle_full_warehouses for r in results], dtype=float)
    disabled = np.array([r.monitor_disabled_warehouses for r in results], dtype=float)

    return {
        "avg_items_placed": float(items.mean()) if len(items) else float("nan"),
        "avg_final_max_violations_per_warehouse": float(max_violations.mean()) if len(max_violations) else float("nan"),
        "avg_final_total_violations": float(total_violations.mean()) if len(total_violations) else float("nan"),
        "avg_bandwidth_utilization": float(utils.mean()) if len(utils) else float("nan"),
        "std_bandwidth_utilization": float(utils.std()) if len(utils) else float("nan"),
        "avg_skipped_no_warehouse": float(skipped_no_warehouse.mean()) if len(skipped_no_warehouse) else float("nan"),
        "avg_skipped_bad_trace": float(skipped_bad_trace.mean()) if len(skipped_bad_trace) else float("nan"),
        "avg_skipped_budget_infeasible": float(skipped_budget_infeasible.mean()) if len(skipped_budget_infeasible) else float("nan"),
        "avg_oracle_full_warehouses": float(oracle_full.mean()) if len(oracle_full) else float("nan"),
        "avg_monitor_disabled_warehouses": float(disabled.mean()) if len(disabled) else float("nan"),
    }


def write_csv(path: str, episode_results: List[EpisodeResult], summary_rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    episode_path = path
    summary_path = os.path.splitext(path)[0] + "_summary.csv"

    with open(episode_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target_violations",
                "episode",
                "method",
                "items_placed",
                "final_max_violations_per_warehouse",
                "final_total_violations",
                "avg_bandwidth_utilization",
                "skipped_no_warehouse",
                "skipped_bad_trace",
                "skipped_budget_infeasible",
                "oracle_full_warehouses",
                "monitor_disabled_warehouses",
            ],
        )
        writer.writeheader()
        for r in episode_results:
            writer.writerow(r.__dict__)

    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target_violations",
                "SCDA_avg_bandwidth_utilization",
                "TELA_avg_bandwidth_utilization",
                "bandwidth_utilization_improvement_percent",
                "SCDA_avg_items_placed",
                "TELA_avg_items_placed",
                "SCDA_avg_final_max_violations_per_warehouse",
                "TELA_avg_final_max_violations_per_warehouse",
                "SCDA_avg_final_total_violations",
                "TELA_avg_final_total_violations",
                "SCDA_std_bandwidth_utilization",
                "TELA_std_bandwidth_utilization",
                "SCDA_avg_skipped_no_warehouse",
                "TELA_avg_skipped_no_warehouse",
                "SCDA_avg_skipped_bad_trace",
                "TELA_avg_skipped_bad_trace",
                "SCDA_avg_skipped_budget_infeasible",
                "TELA_avg_skipped_budget_infeasible",
                "SCDA_avg_oracle_full_warehouses",
                "TELA_avg_oracle_full_warehouses",
                "SCDA_avg_monitor_disabled_warehouses",
                "TELA_avg_monitor_disabled_warehouses",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    LOGGER.info("Wrote episode results to %s", episode_path)
    LOGGER.info("Wrote summary results to %s", summary_path)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm-package",
        type=str,
        default=None,
        help="Package containing SCDA.py and TELA.py, e.g., algorithms. Auto-tried if omitted.",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=DEFAULT_TARGET_VIOLATIONS_LIST,
        help="Equal per-warehouse overload budgets to test. Each warehouse is masked when its own violations reach target; placement stops when all are masked or requests end.",
    )
    parser.add_argument(
        "--monitor-window-size-m",
        type=int,
        default=DEFAULT_MONITOR_WINDOW_SIZE_M,
        help="TELA/TIDAL monitor window M: past M placement steps.",
    )
    parser.add_argument(
        "--monitor-overload-threshold-n",
        type=int,
        default=DEFAULT_MONITOR_OVERLOAD_THRESHOLD_N,
        help="TELA/TIDAL monitor threshold N: mark a warehouse unavailable after N overload observations within M steps.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=getattr(ModelConfig, "EPISODES", 1),
        help="Number of repeated episodes. Uses seed base + episode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=32,
        help="Base random seed for request-order sampling. Episode 0 matches BaseAlgorithm's default sample seed 42.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Test split ratio when using load_selected_items().",
    )
    parser.add_argument(
        "--use-all-as-test",
        action="store_true",
        help="Use all loaded items for both train and test. Useful if your reproduction already expects train=test.",
    )
    parser.add_argument(
        "--violation-resource",
        choices=["bandwidth", "any"],
        default="bandwidth",
        help="Resource used to count final overload. Default follows BaseAlgorithm: bandwidth only.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            getattr(DirConfig, "RESULT_DIR", getattr(DirConfig, "TEMP_DIR", ".")),
            "equal_violation_bandwidth_utilization_oracle_full_monitor_tela_only.csv",
        ),
        help="CSV path for episode-level results. A *_summary.csv file is also created.",
    )
    parser.add_argument("--log-level", type=str, default="INFO")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    SCDA, TELA = import_algorithm_classes(args.algorithm_package)

    # Instantiate once to avoid repeatedly loading all traces.
    scda = SCDA()
    tela = TELA()

    # Expose TELA/TIDAL monitor parameters in one place. The monitor is only
    # invoked for TELA/TIDAL in commit_item_with_original_update().
    configure_monitor(scda, args.monitor_window_size_m, args.monitor_overload_threshold_n)
    configure_monitor(tela, args.monitor_window_size_m, args.monitor_overload_threshold_n)

    LOGGER.info(
        "TELA/TIDAL monitor config: M(window)=%d, N(threshold)=%d",
        args.monitor_window_size_m,
        args.monitor_overload_threshold_n,
    )

    train_items, test_items = load_train_test_items(
        scda.loader, test_size=args.test_size, use_all_as_test=args.use_all_as_test
    )

    # Set train/test items for both algorithms. If models are absent, their own
    # load_model() methods can train from train_items.
    scda.train_items = train_items.copy()
    scda.test_items = test_items.copy()
    tela.train_items = train_items.copy()
    tela.test_items = test_items.copy()

    LOGGER.info("Preprocessing SCDA items")
    scda_items = scda.load_and_preprocess_items()
    LOGGER.info("Preprocessing TELA items")
    tela_items = tela.load_and_preprocess_items()

    if len(scda_items) != len(tela_items):
        LOGGER.warning(
            "SCDA and TELA preprocessed item counts differ: SCDA=%d TELA=%d. "
            "They will still use identical random seeds but may not sample identical disks.",
            len(scda_items),
            len(tela_items),
        )

    episode_results: List[EpisodeResult] = []
    summary_rows: List[dict] = []

    for target in args.targets:
        LOGGER.info("Running target_violations=%d", target)
        scda_target_results: List[EpisodeResult] = []
        tela_target_results: List[EpisodeResult] = []

        for episode in range(args.episodes):
            LOGGER.info("Episode %d/%d for target %d", episode + 1, args.episodes, target)

            scda_result = run_one_episode(
                scda,
                scda_items,
                target_violations=target,
                episode=episode,
                base_seed=args.seed,
                violation_resource=args.violation_resource,
            )
            tela_result = run_one_episode(
                tela,
                tela_items,
                target_violations=target,
                episode=episode,
                base_seed=args.seed,
                violation_resource=args.violation_resource,
            )

            episode_results.extend([scda_result, tela_result])
            scda_target_results.append(scda_result)
            tela_target_results.append(tela_result)

            LOGGER.info("SCDA result: %s", scda_result)
            LOGGER.info("TELA result: %s", tela_result)

        scda_summary = summarize(scda_target_results)
        tela_summary = summarize(tela_target_results)
        u_scda = scda_summary["avg_bandwidth_utilization"]
        u_tela = tela_summary["avg_bandwidth_utilization"]
        improvement = (u_tela - u_scda) / u_scda * 100.0 if u_scda > 0 else float("nan")

        summary_row = {
            "target_violations": target,
            "SCDA_avg_bandwidth_utilization": u_scda,
            "TELA_avg_bandwidth_utilization": u_tela,
            "bandwidth_utilization_improvement_percent": improvement,
            "SCDA_avg_items_placed": scda_summary["avg_items_placed"],
            "TELA_avg_items_placed": tela_summary["avg_items_placed"],
            "SCDA_avg_final_max_violations_per_warehouse": scda_summary["avg_final_max_violations_per_warehouse"],
            "TELA_avg_final_max_violations_per_warehouse": tela_summary["avg_final_max_violations_per_warehouse"],
            "SCDA_avg_final_total_violations": scda_summary["avg_final_total_violations"],
            "TELA_avg_final_total_violations": tela_summary["avg_final_total_violations"],
            "SCDA_std_bandwidth_utilization": scda_summary["std_bandwidth_utilization"],
            "TELA_std_bandwidth_utilization": tela_summary["std_bandwidth_utilization"],
            "SCDA_avg_skipped_no_warehouse": scda_summary["avg_skipped_no_warehouse"],
            "TELA_avg_skipped_no_warehouse": tela_summary["avg_skipped_no_warehouse"],
            "SCDA_avg_skipped_bad_trace": scda_summary["avg_skipped_bad_trace"],
            "TELA_avg_skipped_bad_trace": tela_summary["avg_skipped_bad_trace"],
            "SCDA_avg_skipped_budget_infeasible": scda_summary["avg_skipped_budget_infeasible"],
            "TELA_avg_skipped_budget_infeasible": tela_summary["avg_skipped_budget_infeasible"],
            "SCDA_avg_oracle_full_warehouses": scda_summary["avg_oracle_full_warehouses"],
            "TELA_avg_oracle_full_warehouses": tela_summary["avg_oracle_full_warehouses"],
            "SCDA_avg_monitor_disabled_warehouses": scda_summary["avg_monitor_disabled_warehouses"],
            "TELA_avg_monitor_disabled_warehouses": tela_summary["avg_monitor_disabled_warehouses"],
        }
        summary_rows.append(summary_row)
        LOGGER.info("SUMMARY target=%d: %s", target, summary_row)

        # Write incrementally so partial results survive long runs.
        write_csv(args.output, episode_results, summary_rows)

    LOGGER.info("Done.")


if __name__ == "__main__":
    main()
