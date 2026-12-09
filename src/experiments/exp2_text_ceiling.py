from __future__ import annotations

import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import row_l2_normalize
from experiments.common import (
    OUTPUT_ROOT, SEED, STRATA, Context, add_deviation, audit_context,
    configure_logging, filtered_neighbors, load_context, metric_rows,
    parser_for, selected_modes, string_values, weighted_neighbors, write_json,
)

LOGGER = logging.getLogger(__name__)


def fit_probes(
    train_emb: np.ndarray, test_emb: np.ndarray,
    train_shape: np.ndarray, train_mean: np.ndarray,
    train_text: np.ndarray, test_text: np.ndarray,
    *, include_mlp: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:
    LOGGER.info("Fitting RidgeCV embedding probes: train=%d query=%d", len(train_emb), len(test_emb))
    alphas = np.logspace(-2, 3, 12)
    shape_ridge = RidgeCV(alphas=alphas).fit(train_emb, train_shape)
    mean_ridge = RidgeCV(alphas=alphas).fit(train_emb, np.log1p(train_mean))
    predictions = {"R5_ridge": (shape_ridge.predict(test_emb), mean_ridge.predict(test_emb))}
    LOGGER.info("RidgeCV selected shape alpha=%s amplitude alpha=%s", shape_ridge.alpha_, mean_ridge.alpha_)
    if include_mlp:
        LOGGER.info("Fitting small MLP shape probe (frozen embedding inputs)")
        mlp = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(256,), early_stopping=True,
            random_state=SEED, max_iter=300,
        ))
        mlp.fit(train_emb, train_shape)
        predictions["R6_mlp"] = (mlp.predict(test_emb), None)
        LOGGER.info("MLP stopped after %d iterations", mlp[-1].n_iter_)
    LOGGER.info("Fitting character n-gram probes")
    vectorizer = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(train_text)
    test_features = vectorizer.transform(test_text)
    shape_char = Ridge(alpha=1.0, solver="lsqr").fit(train_features, train_shape)
    mean_char = Ridge(alpha=1.0, solver="lsqr").fit(train_features, np.log1p(train_mean))
    predictions["R7_char_ngram"] = (shape_char.predict(test_features), mean_char.predict(test_features))
    return predictions


def oracle_shape_neighbors(ctx: Context, block_size: int = 512) -> np.ndarray:
    reference = row_l2_normalize(ctx.train_shape)
    query = row_l2_normalize(ctx.test_shape)
    reference_ids = string_values(ctx.train_items, "disk_ID")
    query_ids = string_values(ctx.test_items, "disk_ID")
    codes, _ = pd.factorize(np.concatenate((reference_ids, query_ids)))
    reference_codes, query_codes = codes[:len(reference)], codes[len(reference):]
    nearest = np.empty(len(query), np.int64)
    for start in range(0, len(query), block_size):
        stop = min(start + block_size, len(query))
        similarities = query[start:stop] @ reference.T
        similarities[query_codes[start:stop, None] == reference_codes[None, :]] = -np.inf
        nearest[start:stop] = np.argmax(similarities, axis=1)
    return nearest


def run_experiment(ctx: Context) -> pd.DataFrame:
    LOGGER.info("Experiment 2: %s", ctx.mode)
    rows: list[dict] = []

    def record(name: str, shape: np.ndarray, logmean: np.ndarray | None = None,
               *, cluster: np.ndarray | None = None, available: np.ndarray | None = None) -> None:
        if cluster is None:
            cluster = ctx.bundle["clusterer"].predict(shape)
        rows.extend(metric_rows(
            name, ctx.test_shape, ctx.test_mean, ctx.strata,
            predicted_shape=shape, predicted_logmean=logmean,
            true_cluster=ctx.test_cluster, predicted_cluster=cluster,
            available=available, appids=string_values(ctx.test_items, "appid"),
        ))

    record("R0_global", np.broadcast_to(ctx.train_shape.mean(axis=0), ctx.test_shape.shape))
    random_rows = []
    rng = np.random.default_rng(SEED)
    for repeat in range(5):
        sampled = rng.integers(len(ctx.train_shape), size=len(ctx.test_shape))
        values = metric_rows(
            "R1_random", ctx.test_shape, ctx.test_mean, ctx.strata,
            predicted_shape=ctx.train_shape[sampled],
            true_cluster=ctx.test_cluster, predicted_cluster=ctx.train_cluster[sampled],
        )
        random_rows.extend(dict(row, repeat=repeat) for row in values)
    random_frame = pd.DataFrame(random_rows)
    random_frame.to_csv(OUTPUT_ROOT / f"exp2_random_repeats_{ctx.mode}.csv", index=False)
    rows.extend(random_frame.groupby(["method", "scope", "metric"], as_index=False)["value"].mean().to_dict("records"))
    predicted_cluster = ctx.tidal_pred.predicted_cluster.to_numpy(int)
    record("R2_tidal", ctx.centers[predicted_cluster], np.log1p(ctx.tidal_pred.predicted_mean), cluster=predicted_cluster)
    reference_ids = string_values(ctx.train_items, "disk_ID")
    query_ids = string_values(ctx.test_items, "disk_ID")
    indices, similarities, unfiltered = filtered_neighbors(
        ctx.train_emb, ctx.test_emb, reference_ids, query_ids,
        cache_tag=ctx.mode, return_unfiltered_top1=True,
    )
    logmeans = np.log1p(ctx.train_mean)
    np.testing.assert_array_equal(indices[ctx.strata != STRATA[0], 0], unfiltered[ctx.strata != STRATA[0]])
    record("R3_top1", ctx.train_shape[indices[:, 0]], logmeans[indices[:, 0]], cluster=ctx.train_cluster[indices[:, 0]])
    # Use the SAME ANN result before/after filtering. Rebuilding a second ANN
    # would confound duplicate leakage with parallel insertion/tie variation.
    record("R3_top1_with_same_disk", ctx.train_shape[unfiltered], logmeans[unfiltered], cluster=ctx.train_cluster[unfiltered])
    knn_shape, knn_logmean = weighted_neighbors(ctx.train_shape, logmeans, indices, similarities)
    record("R4_knn", knn_shape, knn_logmean)
    probes = fit_probes(
        ctx.train_emb, ctx.test_emb, ctx.train_shape, ctx.train_mean,
        ctx.train_items.description.fillna("").to_numpy(str),
        ctx.test_items.description.fillna("").to_numpy(str),
    )
    for name, (shape, logmean) in probes.items():
        record(name, shape, logmean)
    text_groups = pd.DataFrame(ctx.train_shape).assign(
        description=ctx.train_items.description.fillna("").to_numpy(str)
    ).groupby("description").mean()
    text_shape = text_groups.reindex(ctx.test_items.description.fillna("")).fillna(0).to_numpy()
    record("R8_same_text_mean", text_shape, available=ctx.strata == STRATA[1])
    nearest = oracle_shape_neighbors(ctx)
    record("R9_shape_oracle", ctx.train_shape[nearest], cluster=ctx.train_cluster[nearest])
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT_ROOT / f"exp2_{ctx.mode}.csv", index=False)
    all_metrics = frame[frame.scope == "all"].pivot(index="method", columns="metric", values="value")
    checks = {
        "R2_cluster_accuracy": float(all_metrics.loc["R2_tidal", "cluster_accuracy"]),
        "R9_cos_mean": float(all_metrics.loc["R9_shape_oracle", "cos_mean"]),
        "R1_cos_mean": float(all_metrics.loc["R1_random", "cos_mean"]),
        "R3_duplicate_effect": float(all_metrics.loc["R3_top1_with_same_disk", "cos_mean"] - all_metrics.loc["R3_top1", "cos_mean"]),
    }
    write_json(OUTPUT_ROOT / f"exp2_checks_{ctx.mode}.json", checks)
    if not 0.5 <= checks["R2_cluster_accuracy"] <= 0.6:
        add_deviation(f"{ctx.mode}: current TIDAL accuracy={checks['R2_cluster_accuracy']:.4f}, outside the document's 0.5–0.6 estimate (different split/model)")
    if checks["R9_cos_mean"] < 0.9:
        add_deviation(f"{ctx.mode}: R9 cosine={checks['R9_cos_mean']:.4f}, below expected 0.9")
    LOGGER.info("Experiment 2 completed: %s checks=%s", ctx.mode, checks)
    return frame


def main() -> None:
    args = parser_for("Frozen-text shape and amplitude ceiling probes").parse_args()
    configure_logging()
    with threadpool_limits(limits=args.threads):
        for mode in selected_modes(args.dataset_mode):
            ctx = load_context(mode)
            audit_context(ctx)
            run_experiment(ctx)
    from experiments.report import build_report
    build_report()


if __name__ == "__main__":
    main()
