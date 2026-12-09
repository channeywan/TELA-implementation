"""Diagnose V2 mismatch using saved vectors, without another trace simulation."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import SCHEDULING_METHODS, TIDAL, TRACE_SLOTS_PER_DAY
from config.settings import DirConfig
from data.dataset_split import entity_keys
from experiments.common import OUTPUT_ROOT, SEED, configure_logging, cosine_rows, load_context, parser_for, selected_modes, write_json


def replay_choices(ctx, frame: pd.DataFrame, policy: str):
    state = object.__new__(TIDAL)
    state.scheduling_method = policy
    state.warehouse_number = ctx.algorithm.warehouse_number
    state.warehouses_max = ctx.algorithm.warehouses_max
    state.warehouses_resource_allocated = np.zeros((state.warehouse_number, 2), dtype=np.float64)
    state.predicted_warehouse_trace = np.zeros((state.warehouse_number, TRACE_SLOTS_PER_DAY), dtype=np.float64)
    state.rejected_by_capacity = 0
    prepared = frame.copy()
    prepared["pre_trace_vector"] = list(prepared[[f"predicted_trace_slot_{slot}" for slot in range(TRACE_SLOTS_PER_DAY)]].to_numpy(float))
    sampled = prepared.sample(n=len(prepared), random_state=SEED).reset_index(drop=True)
    choices = []
    for _, item in sampled.iterrows():
        warehouse = state.select_warehouse(item)
        choices.append(warehouse)
        if warehouse >= 0:
            state.warehouses_resource_allocated[warehouse, 0] += float(item.disk_capacity)
            state.additional_state_update(warehouse, item)
    return entity_keys(sampled), np.asarray(choices)


def diagnose(ctx):
    result = {}
    root = Path(DirConfig.TIDAL_DIR) / ctx.algorithm.experiment_id
    repeated, _ = ctx.algorithm._predict_from_bundle(ctx.test_items, ctx.test_emb, ctx.bundle)
    repeat_check = {
        "top1_entity_changed_count": int((repeated.nearest_train_entity.to_numpy() != ctx.tidal_pred.nearest_train_entity.to_numpy()).sum()),
        "cluster_changed_count": int((repeated.predicted_cluster.to_numpy() != ctx.tidal_pred.predicted_cluster.to_numpy()).sum()),
        "inputs": "identical in-memory items, embeddings and trained bundle; a fresh inherited ANN is constructed",
    }
    for policy in SCHEDULING_METHODS:
        predictions_path = root / policy / "items_predict.csv"
        placements_path = root / policy / "TIDAL_placements.csv"
        if not predictions_path.exists() or not placements_path.exists():
            continue
        stored = pd.read_csv(predictions_path, float_precision="round_trip")
        assert np.array_equal(entity_keys(stored), entity_keys(ctx.tidal_pred))
        archived = pd.read_csv(placements_path)
        keys, choices = replay_choices(ctx, stored, policy)
        np.testing.assert_array_equal(keys, entity_keys(archived))
        data = {
            "repeated_prediction_with_identical_inputs": repeat_check,
            "stored_vectors_replay_matches_archived_placements": bool(np.array_equal(choices, archived.selected_warehouse.to_numpy())),
            "stored_vectors_replay_mismatch_count": int((choices != archived.selected_warehouse.to_numpy()).sum()),
            "current_vs_stored_cluster_mismatch_count": int((stored.predicted_cluster.to_numpy() != ctx.tidal_pred.predicted_cluster.to_numpy()).sum()),
            "current_vs_stored_top1_entity_mismatch_count": int((stored.nearest_train_entity.to_numpy() != ctx.tidal_pred.nearest_train_entity.to_numpy()).sum()),
            "current_over_stored_total_predicted_mean": float(ctx.tidal_pred.predicted_mean.sum() / stored.predicted_mean.sum()),
            "predicted_mean_changed_count_rtol_1e_10": int((~np.isclose(stored.predicted_mean, ctx.tidal_pred.predicted_mean, rtol=1e-10, atol=1e-10)).sum()),
            "predicted_cv_changed_count_rtol_1e_10": int((~np.isclose(stored.predicted_cv, ctx.tidal_pred.predicted_cv, rtol=1e-10, atol=1e-10)).sum()),
        }
        changed = stored.nearest_train_entity.to_numpy() != ctx.tidal_pred.nearest_train_entity.to_numpy()
        if changed.any():
            reference_keys = pd.Index(ctx.bundle["reference_entity_keys"])
            before = reference_keys.get_indexer(stored.nearest_train_entity.to_numpy()[changed])
            after = reference_keys.get_indexer(ctx.tidal_pred.nearest_train_entity.to_numpy()[changed])
            assert np.all(before >= 0) and np.all(after >= 0)
            before_cos = np.einsum("ij,ij->i", ctx.test_emb[changed], ctx.train_emb[before])
            after_cos = np.einsum("ij,ij->i", ctx.test_emb[changed], ctx.train_emb[after])
            text = ctx.train_items.description.fillna("").to_numpy(str)
            data["changed_top1_same_description_fraction"] = float((text[before] == text[after]).mean())
            data["changed_top1_cosine_tied_within_1e_6_fraction"] = float((np.abs(before_cos - after_cos) <= 1e-6).mean())
            data["changed_top1_reference_shape_cosine_mean"] = float(cosine_rows(ctx.train_shape[before], ctx.train_shape[after]).mean())
        fresh_path = OUTPUT_ROOT / "exp1" / ctx.algorithm.experiment_id / "V2_predcluster_predamp" / policy / "TIDAL_placements.csv"
        if fresh_path.exists():
            new_keys, new_choices = replay_choices(ctx, ctx.tidal_pred, policy)
            actual = pd.read_csv(fresh_path)
            np.testing.assert_array_equal(new_keys, entity_keys(actual))
            data["current_vectors_replay_matches_new_simulation"] = bool(np.array_equal(new_choices, actual.selected_warehouse.to_numpy()))
        result[policy] = data
    write_json(OUTPUT_ROOT / f"reproducibility_{ctx.mode}.json", result)
    return result


if __name__ == "__main__":
    args = parser_for("Replay archived scheduler choices to locate V2 reproduction mismatch").parse_args()
    configure_logging()
    with threadpool_limits(limits=args.threads):
        for mode in selected_modes(args.dataset_mode):
            diagnose(load_context(mode))
    from experiments.report import build_report
    build_report()
