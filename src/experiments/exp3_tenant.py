from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import fold_and_resample_traces, trace_statistics
from experiments.common import (
    OUTPUT_ROOT, SEED, Context, audit_context, configure_logging, filtered_neighbors,
    load_context, make_strata, metric_rows, parser_for, selected_modes,
    string_values, weighted_neighbors, write_json,
)
from experiments.exp2_text_ceiling import fit_probes

LOGGER = logging.getLogger(__name__)


def lookup_predictions(
    train_keys: list, query_keys: list, train_ids: np.ndarray, query_ids: np.ndarray,
    train_shape: np.ndarray, train_logmean: np.ndarray,
    fallback_shape: np.ndarray, fallback_logmean: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups: dict = {}
    for index, key in enumerate(train_keys):
        groups.setdefault(key, []).append(index)
    statistics = {}
    for key, indices in groups.items():
        indices = np.asarray(indices)
        statistics[key] = (indices, train_shape[indices].mean(axis=0), np.median(train_logmean[indices]))
    shape, logmean = fallback_shape.copy(), fallback_logmean.copy()
    hit = np.zeros(len(query_ids), dtype=bool)
    for row, key in enumerate(query_keys):
        if key not in statistics:
            continue
        indices, mean_shape, median_logmean = statistics[key]
        keep = train_ids[indices] != query_ids[row]
        if not keep.any():
            continue
        hit[row] = True
        if keep.all():
            shape[row], logmean[row] = mean_shape, median_logmean
        else:
            shape[row] = train_shape[indices[keep]].mean(axis=0)
            logmean[row] = np.median(train_logmean[indices[keep]])
    return shape, logmean, hit


def restricted_knn(ctx: Context, global_shape: np.ndarray, global_logmean: np.ndarray, block_size=256):
    """Exact restricted cosine search avoids rebuilding hundreds of ANN graphs."""
    train_app, query_app = string_values(ctx.train_items, "appid"), string_values(ctx.test_items, "appid")
    train_ids, query_ids = string_values(ctx.train_items, "disk_ID"), string_values(ctx.test_items, "disk_ID")
    app_codes, _ = pd.factorize(np.concatenate((train_app, query_app)))
    id_codes, _ = pd.factorize(np.concatenate((train_ids, query_ids)))
    train_count = len(train_ids)
    same_shape, same_logmean = global_shape.copy(), global_logmean.copy()
    other_shape, other_logmean = global_shape.copy(), global_logmean.copy()
    same_hit = np.zeros(len(query_ids), bool)
    for start in range(0, len(query_ids), block_size):
        stop = min(start + block_size, len(query_ids))
        similarities = ctx.test_emb[start:stop] @ ctx.train_emb.T
        same_app = app_codes[train_count + start:train_count + stop, None] == app_codes[:train_count][None, :]
        different_disk = id_codes[train_count + start:train_count + stop, None] != id_codes[:train_count][None, :]
        for mask, output_shape, output_mean, is_same in (
            (same_app & different_disk, same_shape, same_logmean, True),
            (~same_app & different_disk, other_shape, other_logmean, False),
        ):
            scores = np.where(mask, similarities, -np.inf)
            k = min(10, train_count)
            indices = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
            top_scores = np.take_along_axis(scores, indices, axis=1)
            order = np.argsort(-top_scores, axis=1, kind="stable")
            indices = np.take_along_axis(indices, order, axis=1)
            top_scores = np.take_along_axis(top_scores, order, axis=1)
            valid = np.isfinite(top_scores[:, 0])
            if is_same:
                same_hit[start:stop] = valid
            if valid.any():
                shape, logmean = weighted_neighbors(ctx.train_shape, np.log1p(ctx.train_mean), indices[valid], top_scores[valid])
                positions = np.arange(start, stop)[valid]
                output_shape[positions], output_mean[positions] = shape, logmean
        if stop % (block_size * 20) == 0 or stop == len(query_ids):
            LOGGER.info("Restricted tenant kNN: %d/%d queries", stop, len(query_ids))
    return same_shape, same_logmean, same_hit, other_shape, other_logmean


def run_part1(ctx: Context) -> pd.DataFrame:
    LOGGER.info("Experiment 3 part 1: %s", ctx.mode)
    train_ids, query_ids = string_values(ctx.train_items, "disk_ID"), string_values(ctx.test_items, "disk_ID")
    train_app, query_app = string_values(ctx.train_items, "appid"), string_values(ctx.test_items, "appid")
    train_vm, query_vm = string_values(ctx.train_items, "vm_name"), string_values(ctx.test_items, "vm_name")
    shape = np.broadcast_to(ctx.train_shape.mean(axis=0), ctx.test_shape.shape).copy()
    logmean = np.full(len(query_ids), np.median(np.log1p(ctx.train_mean)))
    global_shape, global_logmean, _ = lookup_predictions(
        [0] * len(train_ids), [0] * len(query_ids), train_ids, query_ids,
        ctx.train_shape, np.log1p(ctx.train_mean), shape, logmean,
    )
    app_shape, app_logmean, app_hit = lookup_predictions(
        train_app.tolist(), query_app.tolist(), train_ids, query_ids,
        ctx.train_shape, np.log1p(ctx.train_mean), global_shape, global_logmean,
    )
    vm_shape, vm_logmean, vm_hit = lookup_predictions(
        list(zip(train_app, train_vm)), list(zip(query_app, query_vm)), train_ids, query_ids,
        ctx.train_shape, np.log1p(ctx.train_mean), app_shape, app_logmean,
    )
    indices, similarities = filtered_neighbors(ctx.train_emb, ctx.test_emb, train_ids, query_ids, cache_tag=ctx.mode)
    knn_shape, knn_logmean = weighted_neighbors(ctx.train_shape, np.log1p(ctx.train_mean), indices, similarities)
    same_shape, same_logmean, same_hit, other_shape, other_logmean = restricted_knn(ctx, knn_shape, knn_logmean)
    methods = {
        "P0_global": (global_shape, global_logmean, None),
        "P1_appid": (app_shape, app_logmean, app_hit),
        "P2_appid_vm": (vm_shape, vm_logmean, vm_hit),
        "P3_global_knn": (knn_shape, knn_logmean, None),
        "P4_same_appid_knn": (same_shape, same_logmean, same_hit),
        "P5_other_appid_knn": (other_shape, other_logmean, None),
    }
    rows = []
    for name, (pred_shape, pred_logmean, hit) in methods.items():
        rows.extend(metric_rows(
            name, ctx.test_shape, ctx.test_mean, ctx.strata,
            predicted_shape=pred_shape, predicted_logmean=pred_logmean,
            true_cluster=ctx.test_cluster, predicted_cluster=ctx.bundle["clusterer"].predict(pred_shape),
            appids=query_app, hit=hit,
        ))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_ROOT / f"exp3_part1_{ctx.mode}.csv", index=False)
    path = OUTPUT_ROOT / f"exp2_{ctx.mode}.csv"
    if path.exists():
        exp2 = pd.read_csv(path)
        r4 = exp2[exp2.method == "R4_knn"]
        p3 = frame[frame.method == "P3_global_knn"]
        merged = r4.merge(p3, on=["scope", "metric"], suffixes=("_r4", "_p3"), validate="one_to_one")
        np.testing.assert_allclose(merged.value_r4, merged.value_p3, rtol=1e-14, atol=1e-14, equal_nan=True)
        write_json(OUTPUT_ROOT / f"exp3_checks_{ctx.mode}.json", {"P3_matches_R4": True, "checked_metrics": len(merged)})
    return frame


def run_part2(ctx: Context, *, n_splits: int = 5) -> pd.DataFrame:
    LOGGER.info("Experiment 3 part 2: full-data disk-ID deduplication")
    algorithm = ctx.algorithm
    all_items = algorithm.dataset_all_items
    all_embeddings = algorithm._load_or_compute_all_embeddings()
    positions = all_items.sort_values("cluster_index", kind="stable").drop_duplicates("disk_ID").index.to_numpy()
    items = all_items.loc[positions].reset_index(drop=True)
    embeddings = all_embeddings[positions]
    means, _, shapes = trace_statistics(fold_and_resample_traces(algorithm._cached_traces_for_items(items)))
    ids, apps = string_values(items, "disk_ID"), string_values(items, "appid")
    texts = items.description.fillna("").to_numpy(str)
    write_json(OUTPUT_ROOT / "exp3_part2_data.json", {"deduplicated_count": len(items), "appid_count": len(np.unique(apps)), "folds": n_splits, "deduplication": "lowest cluster_index entity per disk_ID"})
    fold_root = OUTPUT_ROOT / "exp3_folds"
    fold_root.mkdir(parents=True, exist_ok=True)
    collected = []
    splitters = {"GroupKFold": GroupKFold(n_splits=n_splits), "KFold": KFold(n_splits=n_splits, shuffle=True, random_state=SEED)}
    for split_name, splitter in splitters.items():
        for fold, (reference, query) in enumerate(splitter.split(embeddings, groups=apps if split_name == "GroupKFold" else None), 1):
            LOGGER.info("%s fold %d/%d: reference=%d query=%d", split_name, fold, n_splits, len(reference), len(query))
            assert not np.intersect1d(ids[reference], ids[query]).size
            if split_name == "GroupKFold":
                assert not np.intersect1d(apps[reference], apps[query]).size
            fingerprint = hashlib.sha256(np.concatenate((positions[reference], [-1], positions[query])).tobytes()).hexdigest()
            path = fold_root / f"{split_name}_{fold}.csv"
            metadata_path = path.with_suffix(".json")
            if path.exists():
                metadata = json.loads(metadata_path.read_text())
                if metadata["split_fingerprint"] != fingerprint:
                    raise RuntimeError(f"Stale fold output: {path}")
                collected.append(pd.read_csv(path))
                continue
            strata = make_strata(items.iloc[reference], items.iloc[query])
            rows = []
            def record(name, shape, logmean):
                rows.extend(dict(row, split=split_name, fold=fold) for row in metric_rows(
                    name, shapes[query], means[query], strata,
                    predicted_shape=shape, predicted_logmean=logmean, appids=apps[query],
                ))
            record("P0_global", np.broadcast_to(shapes[reference].mean(axis=0), shapes[query].shape), np.full(len(query), np.median(np.log1p(means[reference]))))
            indices, similarities = filtered_neighbors(embeddings[reference], embeddings[query], ids[reference], ids[query], cache_tag=f"{split_name}_{fold}")
            record("R3_top1", shapes[reference[indices[:, 0]]], np.log1p(means[reference[indices[:, 0]]]))
            shape, logmean = weighted_neighbors(shapes[reference], np.log1p(means[reference]), indices, similarities)
            record("R4_knn", shape, logmean)
            probes = fit_probes(embeddings[reference], embeddings[query], shapes[reference], means[reference], texts[reference], texts[query], include_mlp=False)
            for name, (shape, logmean) in probes.items():
                record(name, shape, logmean)
            result = pd.DataFrame(rows)
            result.to_csv(path, index=False)
            write_json(metadata_path, {"split_fingerprint": fingerprint, "reference_count": len(reference), "query_count": len(query), "disk_overlap": 0, "appid_overlap": int(len(np.intersect1d(apps[reference], apps[query])))})
            collected.append(result)
            pd.concat(collected, ignore_index=True).to_csv(OUTPUT_ROOT / "exp3_part2.csv", index=False)
    result = pd.concat(collected, ignore_index=True)
    result.to_csv(OUTPUT_ROOT / "exp3_part2.csv", index=False)
    return result


def main() -> None:
    parser = parser_for("Tenant lookup baselines and unseen-tenant generalization")
    parser.add_argument("--part", choices=["all", "1", "2"], default="all")
    args = parser.parse_args()
    configure_logging()
    with threadpool_limits(limits=args.threads):
        contexts = [load_context(mode) for mode in selected_modes(args.dataset_mode)]
        for ctx in contexts:
            audit_context(ctx)
            if args.part in ("all", "1"):
                run_part1(ctx)
        if args.part in ("all", "2"):
            run_part2(contexts[0])
    from experiments.report import build_report
    build_report()


if __name__ == "__main__":
    main()
