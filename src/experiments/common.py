from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import (
    EMBEDDING_CACHE, N_NEIGHBORS, SOFTMAX_TEMPERATURE, TIDAL,
    description_fingerprint, fold_and_resample_traces, query_neighbors,
    row_l2_normalize, row_zscore, trace_statistics,
)
from config.settings import DirConfig
from data.dataset_split import DATASET_MODES, DEFAULT_FLAT_SELECTION_PATH, entity_keys

LOGGER = logging.getLogger(__name__)
OUTPUT_ROOT = Path(DirConfig.OUTPUT_DIR) / "experiments"
STRATA = ("D_same_disk", "T_same_text", "A_same_appid", "U_unseen_appid")
SEED = 42
_CONTEXTS: dict[str, "Context"] = {}


def write_json(path: Path, value: Any) -> None:
    def convert(item: Any) -> Any:
        if isinstance(item, dict):
            return {str(k): convert(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(v) for v in item]
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, np.generic):
            return convert(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        if isinstance(item, Path):
            return str(item)
        return item
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(convert(value), handle, ensure_ascii=False, indent=2, allow_nan=False)
    temporary.replace(path)


def add_deviation(message: str) -> None:
    path = OUTPUT_ROOT / "deviations.json"
    messages = json.loads(path.read_text()) if path.exists() else []
    if message not in messages:
        messages.append(message)
        write_json(path, messages)
    LOGGER.warning("Deviation: %s", message)


class ReadOnlyTIDAL(TIDAL):
    """Never let a verification run silently retrain or rebuild embeddings."""

    def train_models(self) -> None:
        raise RuntimeError(
            "Verification refuses automatic model training. Inspect the bundle; "
            "if missing, prepare it separately with main.py train --algorithm tidal."
        )

    def _load_or_compute_all_embeddings(self) -> np.ndarray:
        if not EMBEDDING_CACHE.exists() or self._all_items is None:
            raise RuntimeError("Missing embedding cache/all-items metadata; stopping without rebuilding")
        cached = joblib.load(EMBEDDING_CACHE, mmap_mode="r")
        if not (
            isinstance(cached, dict)
            and cached.get("model_name") == self.embedding_model
            and cached.get("description_fingerprint") == description_fingerprint(self._all_items)
            and len(cached.get("embeddings", [])) == len(self._all_items)
        ):
            raise RuntimeError("TIDAL embedding cache metadata do not match; STOPPED without rebuilding")
        return np.asarray(cached["embeddings"], dtype=np.float32)


@dataclass
class Context:
    mode: str
    train_items: pd.DataFrame
    test_items: pd.DataFrame
    train_emb: np.ndarray
    test_emb: np.ndarray
    train_mean: np.ndarray
    train_cv: np.ndarray
    train_shape: np.ndarray
    test_mean: np.ndarray
    test_cv: np.ndarray
    test_shape: np.ndarray
    train_cluster: np.ndarray
    test_cluster: np.ndarray
    centers: np.ndarray
    tidal_pred: pd.DataFrame
    strata: np.ndarray
    bundle: dict
    algorithm: ReadOnlyTIDAL
    prediction_diagnostic: dict

    @property
    def whale(self) -> np.ndarray:
        return whale_mask(self.test_mean)


def whale_mask(means: np.ndarray) -> np.ndarray:
    mask = np.zeros(len(means), dtype=bool)
    if len(mask):
        mask[np.argsort(-np.asarray(means), kind="stable")[:int(np.ceil(0.05 * len(means)))]] = True
    return mask


def string_values(items: pd.DataFrame, column: str) -> np.ndarray:
    return items[column].fillna("<missing>").astype(str).to_numpy()


def make_strata(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    labels = np.full(len(test), STRATA[3], dtype=object)
    for column, label in (("appid", STRATA[2]), ("description", STRATA[1]), ("disk_ID", STRATA[0])):
        labels[np.isin(string_values(test, column), string_values(train, column))] = label
    return labels


def load_context(mode: str) -> Context:
    if mode in _CONTEXTS:
        return _CONTEXTS[mode]
    LOGGER.info("Loading read-only context: %s", mode)
    algorithm = ReadOnlyTIDAL(
        scheduling_method="min_peak_utilization", dataset_mode=mode,
        disk_limit=None, random_state=SEED, flat_selection_path=DEFAULT_FLAT_SELECTION_PATH,
    )
    train_emb, test_emb = algorithm._training_and_pending_embeddings()
    bundle = algorithm.load_models()
    train_raw = algorithm._load_cached_training_traces()
    test_raw = algorithm._cached_traces_for_items(algorithm.test_items)
    train_mean, train_cv, train_shape = trace_statistics(fold_and_resample_traces(train_raw))
    test_mean, test_cv, test_shape = trace_statistics(fold_and_resample_traces(test_raw))
    # Reuse a snapshot only if this exact bundle and embedding cache are unchanged.
    signature = {
        "experiment_id": algorithm.experiment_id,
        "bundle_mtime_ns": algorithm.bundle_path.stat().st_mtime_ns,
        "embedding_mtime_ns": EMBEDDING_CACHE.stat().st_mtime_ns,
    }
    snapshot = OUTPUT_ROOT / "contexts" / f"{mode}_prediction.joblib"
    if snapshot.exists():
        saved = joblib.load(snapshot)
        if saved["signature"] != signature:
            raise RuntimeError(f"Stale verification prediction snapshot: {snapshot}; use a fresh output directory")
        predictions, diagnostic = saved["predictions"], saved["diagnostic"]
    else:
        predictions, diagnostic = algorithm._predict_from_bundle(algorithm.test_items, test_emb, bundle)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(signature=signature, predictions=predictions, diagnostic=diagnostic), snapshot)
    if not np.array_equal(entity_keys(predictions), entity_keys(algorithm.test_items)):
        raise AssertionError("Prediction snapshot entity order mismatch")
    ctx = Context(
        mode, algorithm.train_items, algorithm.test_items, train_emb, test_emb,
        train_mean, train_cv, train_shape, test_mean, test_cv, test_shape,
        bundle["clusterer"].predict(train_shape), bundle["clusterer"].predict(test_shape),
        np.asarray(bundle["prototype_centers"]), predictions,
        make_strata(algorithm.train_items, algorithm.test_items), bundle, algorithm, diagnostic,
    )
    _CONTEXTS[mode] = ctx
    LOGGER.info("Context ready: %s train=%d test=%d", mode, len(ctx.train_items), len(ctx.test_items))
    return ctx


def cosine_rows(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", row_l2_normalize(true), row_l2_normalize(row_zscore(pred)))


def scopes(strata: np.ndarray, means: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "all": np.ones(len(means), dtype=bool),
        "exclude_D": strata != STRATA[0],
        "whale_top5": whale_mask(means),
        **{label: strata == label for label in STRATA},
    }


def metric_rows(
    method: str, true_shape: np.ndarray, means: np.ndarray, strata: np.ndarray,
    *, predicted_shape: np.ndarray | None = None, predicted_logmean: np.ndarray | None = None,
    true_cluster: np.ndarray | None = None, predicted_cluster: np.ndarray | None = None,
    available: np.ndarray | None = None, appids: np.ndarray | None = None,
    hit: np.ndarray | None = None,
) -> list[dict]:
    rows = []
    available = np.ones(len(means), bool) if available is None else available
    cosines = cosine_rows(true_shape, predicted_shape) if predicted_shape is not None else None
    nonconstant = np.linalg.norm(true_shape, axis=1) > 1e-8
    whale = whale_mask(means)
    for scope, requested in scopes(strata, means).items():
        selected = requested & available
        valid = selected & nonconstant
        values: dict[str, float | int] = {
            "count": int(selected.sum()), "constant_target_count": int((selected & ~nonconstant).sum()),
            "bandwidth_share": float(means[selected].sum() / max(means.sum(), 1e-12)),
        }
        if cosines is not None:
            values.update({
                "cos_mean": float(cosines[valid].mean()) if valid.any() else np.nan,
                "cos_median": float(np.median(cosines[valid])) if valid.any() else np.nan,
                "cos_weighted": float(np.average(cosines[valid], weights=means[valid])) if valid.any() else np.nan,
                "cos_whale": float(cosines[valid & whale].mean()) if (valid & whale).any() else np.nan,
            })
            if appids is not None and valid.any():
                values["cos_tenant_macro"] = float(pd.DataFrame({"appid": appids[valid], "cos": cosines[valid]}).groupby("appid")["cos"].mean().mean())
        if predicted_cluster is not None and true_cluster is not None and selected.any():
            correct = predicted_cluster[selected] == true_cluster[selected]
            values["cluster_accuracy"] = float(correct.mean())
            values["cluster_accuracy_weighted"] = float(np.average(correct, weights=means[selected]))
        if predicted_logmean is not None and selected.any():
            actual = np.log1p(means[selected])
            predicted = np.asarray(predicted_logmean)[selected]
            values["logmean_r2"] = float(r2_score(actual, predicted)) if len(actual) > 1 else np.nan
            values["logmean_spearman"] = float(spearmanr(actual, predicted).statistic) if len(actual) > 1 and np.ptp(predicted) > 0 else np.nan
            count = int(np.ceil(0.05 * len(actual)))
            subset_means = means[selected]
            ranked = np.argsort(-predicted, kind="stable")[:count]
            optimal = np.sort(subset_means)[-count:].sum()
            values["whale_capture"] = float(subset_means[ranked].sum() / max(optimal, 1e-12))
        if hit is not None and selected.any():
            values["hit_rate"] = float(hit[selected].mean())
            values["hit_rate_weighted"] = float(np.average(hit[selected], weights=means[selected]))
        rows.extend(dict(method=method, scope=scope, metric=name, value=value) for name, value in values.items())
    return rows


def filtered_neighbors(
    reference_emb: np.ndarray, query_emb: np.ndarray,
    reference_ids: np.ndarray, query_ids: np.ndarray, k: int = N_NEIGHBORS,
    *, cache_tag: str | None = None,
    return_unfiltered_top1: bool = False,
) -> tuple:
    path = OUTPUT_ROOT / "contexts" / f"{cache_tag}_neighbors.npz" if cache_tag else None
    fingerprint = hashlib.sha256()
    for values in (reference_emb, query_emb):
        fingerprint.update(np.ascontiguousarray(values).tobytes())
    for values in (reference_ids, query_ids):
        fingerprint.update(pd.util.hash_array(np.asarray(values, dtype=object)).tobytes())
    signature = f"{fingerprint.hexdigest()}:{k}"
    if path and path.exists():
        with np.load(path) as saved:
            if str(saved["signature"]) != signature:
                raise RuntimeError(f"Stale nearest-neighbor cache: {path}")
            if not return_unfiltered_top1:
                return saved["indices"], saved["similarities"]
            if "unfiltered_top1" in saved:
                return saved["indices"], saved["similarities"], saved["unfiltered_top1"]
    neighbors, similarities = query_neighbors(reference_emb, query_emb, min(k + 5, len(reference_emb)))
    output_indices = np.full((len(query_emb), k), -1, dtype=np.int64)
    output_similarities = np.full((len(query_emb), k), -np.inf, dtype=np.float32)
    for row in range(len(query_emb)):
        good = reference_ids[neighbors[row]] != query_ids[row]
        indices, scores = neighbors[row][good][:k], similarities[row][good][:k]
        if len(indices) < k:
            # Rare duplicate groups can exceed the initial five extra candidates.
            candidates = np.flatnonzero(reference_ids != query_ids[row])
            scores_all = reference_emb[candidates] @ query_emb[row]
            order = np.argsort(-scores_all, kind="stable")[:k]
            indices, scores = candidates[order], scores_all[order]
        if len(indices) != k:
            raise RuntimeError("Not enough non-duplicate references")
        output_indices[row], output_similarities[row] = indices, scores
    assert not np.any(reference_ids[output_indices] == query_ids[:, None])
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, signature=signature, indices=output_indices, similarities=output_similarities, unfiltered_top1=neighbors[:, 0])
    result = (output_indices, output_similarities)
    return (*result, neighbors[:, 0]) if return_unfiltered_top1 else result


def weighted_neighbors(shapes: np.ndarray, logmeans: np.ndarray, indices: np.ndarray, similarities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logits = (similarities - similarities.max(axis=1, keepdims=True)) / SOFTMAX_TEMPERATURE
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return (
        np.einsum("nk,nkt->nt", weights, shapes[indices]),
        np.einsum("nk,nk->n", weights, logmeans[indices]),
    )


def audit_context(ctx: Context) -> dict:
    train, test = ctx.train_items, ctx.test_items
    all_items = ctx.algorithm.dataset_all_items
    means = all_items["avg_bandwidth"].to_numpy(float)
    descending = np.sort(means)[::-1]
    reference_position = {value: i for i, value in enumerate(string_values(train, "disk_ID"))}
    duplicate = np.flatnonzero(ctx.strata == STRATA[0])
    reference = np.array([reference_position[str(test.iloc[i]["disk_ID"])] for i in duplicate], dtype=int)
    duplicate_cos = cosine_rows(ctx.test_shape[duplicate], ctx.train_shape[reference])
    nonconstant = np.linalg.norm(ctx.test_shape[duplicate], axis=1) > 1e-8
    duplicate_cos_mean = float(duplicate_cos[nonconstant].mean()) if nonconstant.any() else None
    audit = {
        "all_entities": len(all_items), "unique_disk_ID": int(all_items.disk_ID.nunique()),
        "unique_appid": int(all_items.appid.nunique()),
        "training_count": len(train), "placement_count": len(test),
        "same_disk_count": len(duplicate),
        "same_text_inclusive_count": int(np.isin(string_values(test, "description"), string_values(train, "description")).sum()),
        "seen_appid_inclusive_count": int(np.isin(string_values(test, "appid"), string_values(train, "appid")).sum()),
        "unseen_stratum_count": int((ctx.strata == STRATA[3]).sum()),
        "predicted_mean_over_metadata_mean": float(ctx.tidal_pred.predicted_mean.sum() / test.avg_bandwidth.sum()),
        "trace_metadata_mean_correlation": float(np.corrcoef(ctx.test_mean, test.avg_bandwidth)[0, 1]),
        "train_cluster_bundle_agreement": float(np.mean(ctx.train_cluster == ctx.bundle["reference_cluster_labels"])),
        "train_embedding_bundle_max_absolute_difference": float(np.max(np.abs(ctx.train_emb - ctx.bundle["reference_embeddings"]))),
        "duplicate_shape_cosine_mean_nonconstant": duplicate_cos_mean,
        "duplicate_constant_target_count": int((~nonconstant).sum()),
        "duplicate_shapes_allclose": bool(np.allclose(ctx.test_shape[duplicate], ctx.train_shape[reference], atol=1e-5)),
        "strata": {label: {"count": int((ctx.strata == label).sum()), "bandwidth_share": float(ctx.test_mean[ctx.strata == label].sum() / ctx.test_mean.sum())} for label in STRATA},
        "bandwidth_tail": {f"top_{int(fraction * 100)}pct_share": float(descending[:int(np.ceil(fraction * len(means)))].sum() / means.sum()) for fraction in (0.01, 0.05, 0.20)},
        "all_bandwidth_median": float(np.median(means)), "all_bandwidth_mean": float(means.mean()),
        "prediction_mean_by_size": {},
    }
    duplicate_train_raw = ctx.algorithm._cached_traces_for_items(train.iloc[reference])
    duplicate_test_raw = ctx.algorithm._cached_traces_for_items(test.iloc[duplicate])
    audit["duplicate_raw_week_exact_fraction"] = float(np.all(duplicate_train_raw == duplicate_test_raw, axis=1).mean()) if len(duplicate) else None
    groups = all_items.groupby("disk_ID").agg(
        entities=("cluster_index", "size"), clusters=("cluster_index", "nunique"),
        mean_values=("avg_bandwidth", "nunique"), peak_values=("peak_bandwidth", "nunique"),
    )
    repeated = groups[groups.entities > 1]
    audit["repeated_disk_ID_groups"] = int(len(repeated))
    audit["repeated_disk_ID_entities"] = int(repeated.entities.sum())
    audit["repeated_disk_ID_identical_mean_and_peak_groups"] = int(((repeated.mean_values == 1) & (repeated.peak_values == 1)).sum())
    audit["top50_appid_disk_share"] = float(all_items.appid.value_counts().head(50).sum() / len(all_items))
    pair_root = Path(DirConfig.MOTIVATION_DIR) / "topk_trace_similarity" / "dtw-window24"
    pair_path = pair_root / "topk_pairs.csv"
    if pair_path.exists():
        pairs = pd.read_csv(pair_path)
        same_id = pairs.source_disk_ID == pairs.neighbor_disk_ID
        descriptions = all_items.description.fillna("").to_numpy(str)
        left = pairs.source_idx.to_numpy(int)
        right = pairs.neighbor_idx.to_numpy(int)
        # Verify source indices before interpreting descriptions from an old CSV.
        if (np.array_equal(string_values(all_items, "disk_ID")[left], pairs.source_disk_ID.to_numpy())
                and np.array_equal(string_values(all_items, "disk_ID")[right], pairs.neighbor_disk_ID.to_numpy())):
            same_text = (descriptions[left] == descriptions[right]) & ~same_id.to_numpy()
            audit["historical_DTW_pairs"] = {
                "count": len(pairs), "same_disk_fraction": float(same_id.mean()),
                "overall_similarity_mean": float(pairs.trace_similarity.mean()),
                "non_duplicate_similarity_mean": float(pairs.loc[~same_id, "trace_similarity"].mean()),
                "same_text_non_duplicate_count": int(same_text.sum()),
                "same_text_non_duplicate_similarity_mean": float(pairs.loc[same_text, "trace_similarity"].mean()),
            }
            random_path = pair_root / "random_pairs.csv"
            if random_path.exists():
                audit["historical_DTW_pairs"]["random_similarity_mean"] = float(pd.read_csv(random_path).trace_similarity.mean())
        else:
            add_deviation(f"{ctx.mode}: historical DTW CSV row identities do not match current all-items order; text-pair audit omitted")
    for label, mask in (("top1", whale_mask_percent(ctx.test_mean, 0.01)), ("top5", ctx.whale), ("bottom80", ~whale_mask_percent(ctx.test_mean, 0.20))):
        audit["prediction_mean_by_size"][label] = float(ctx.tidal_pred.predicted_mean.to_numpy()[mask].sum() / ctx.test_mean[mask].sum())
    expected = dict(all_entities=33079, unique_disk_ID=30052, unique_appid=555, training_count=9923)
    expected.update(
        dict(placement_count=23156, same_disk_count=1317, same_text_inclusive_count=4447, seen_appid_inclusive_count=22866, unseen_stratum_count=284, predicted_mean_over_metadata_mean=0.541)
        if ctx.mode == "random_30_70" else
        dict(placement_count=22023, same_disk_count=164, same_text_inclusive_count=1858, unseen_stratum_count=719, predicted_mean_over_metadata_mean=0.734)
    )
    audit["reference_comparisons"] = {
        name: {"actual": audit[name], "expected": target, "relative_difference": abs(audit[name] - target) / target}
        for name, target in expected.items()
    }
    for name, comparison in audit["reference_comparisons"].items():
        if comparison["relative_difference"] > 0.01:
            add_deviation(f"Audit {ctx.mode}: {name}={comparison['actual']} differs >1% from reference {comparison['expected']}")
    if duplicate_cos_mean is not None and duplicate_cos_mean < 0.99:
        add_deviation(f"{ctx.mode}: same-disk-ID shape cosine={duplicate_cos_mean:.6f}; D is NOT established as duplicate traces and must be retained in the primary interpretation")
    path = OUTPUT_ROOT / "audit.json"
    audits = json.loads(path.read_text()) if path.exists() else {}
    audits[ctx.mode] = audit
    write_json(path, audits)
    return audit


def whale_mask_percent(means: np.ndarray, fraction: float) -> np.ndarray:
    mask = np.zeros(len(means), bool)
    mask[np.argsort(-means, kind="stable")[:int(np.ceil(fraction * len(means)))]] = True
    return mask


def parser_for(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset-mode", choices=[*DATASET_MODES, "all"], default="all")
    parser.add_argument("--threads", type=int, default=8, help="BLAS threads; avoid oversubscription on small 8-D problems")
    return parser


def configure_logging() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=[logging.StreamHandler(), logging.FileHandler(OUTPUT_ROOT / "experiments.log")])


def selected_modes(mode: str) -> tuple[str, ...]:
    return DATASET_MODES if mode == "all" else (mode,)


if __name__ == "__main__":
    args = parser_for("Audit the existing TIDAL data, caches and model artifacts").parse_args()
    configure_logging()
    with threadpool_limits(limits=args.threads):
        for mode in selected_modes(args.dataset_mode):
            audit_context(load_context(mode))
