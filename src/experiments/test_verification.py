"""Synthetic checks for metrics, exclusion rules, and oracle scheduler parity."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from algorithms.TIDAL import SCHEDULING_METHODS, TIDAL, reconstruct_trace_vectors, trace_statistics
from experiments.common import OUTPUT_ROOT, ReadOnlyTIDAL, filtered_neighbors, make_strata, metric_rows, write_json
from experiments.exp1_oracle_ladder import OracleLadderTIDAL
from experiments.exp3_tenant import lookup_predictions


class VerificationTests(unittest.TestCase):
    def test_arbitrary_shape_reconstruction_identity(self):
        raw = np.random.default_rng(42).uniform(0, 10000, size=(30, 8))
        mean, cv, shape = trace_statistics(raw)
        reconstructed = reconstruct_trace_vectors(shape, np.arange(len(raw)), mean, cv)
        np.testing.assert_allclose(raw, reconstructed, rtol=1e-6, atol=1e-3)

    def test_stratum_priority(self):
        train = pd.DataFrame(dict(disk_ID=["disk"], description=["text"], appid=["app"]))
        test = pd.DataFrame(dict(disk_ID=["disk", "b", "c", "d"], description=["text", "text", "c", "d"], appid=["app", "app", "app", "new"]))
        self.assertEqual(make_strata(train, test).tolist(), ["D_same_disk", "T_same_text", "A_same_appid", "U_unseen_appid"])

    def test_cosine_metrics_exclude_constant_targets(self):
        shape = np.array([[1, -1], [1, -1], [0, 0]], dtype=float)
        predicted = np.array([[1, -1], [-1, 1], [0, 0]], dtype=float)
        frame = pd.DataFrame(metric_rows("test", shape, np.array([1., 3., 2.]), np.array(["A_same_appid"] * 3), predicted_shape=predicted))
        values = frame[frame.scope == "all"].set_index("metric").value
        self.assertEqual(values.constant_target_count, 1)
        self.assertAlmostEqual(values.cos_mean, 0., places=6)
        self.assertAlmostEqual(values.cos_weighted, -0.5, places=6)

    def test_whale_capture_is_within_evaluation_scope(self):
        means = np.arange(1., 101.)
        frame = pd.DataFrame(metric_rows("oracle", np.tile([1., -1.], (100, 1)), means, np.array(["A_same_appid"] * 100), predicted_logmean=np.log1p(means)))
        values = frame[(frame.scope == "all") & (frame.metric == "whale_capture")].value
        self.assertEqual(float(values.iloc[0]), 1.)

    def test_duplicate_filter_falls_back_beyond_k_plus_five(self):
        reference = np.eye(8, dtype=np.float32)
        labels = np.arange(6)[None, :]
        with patch("experiments.common.query_neighbors", return_value=(labels, np.ones((1, 6)))):
            indices, _ = filtered_neighbors(reference, reference[6:7], np.array(["dup"] * 6 + ["ok", "other"]), np.array(["dup"]), k=1)
        self.assertEqual(int(indices[0, 0]), 6)

    def test_leakage_comparison_uses_same_unfiltered_graph(self):
        reference = np.eye(8, dtype=np.float32)
        labels = np.tile(np.arange(6), (2, 1))
        with patch("experiments.common.query_neighbors", return_value=(labels, np.ones((2, 6)))):
            filtered, _, unfiltered = filtered_neighbors(
                reference, reference[:2], np.array(["self"] + [str(i) for i in range(7)]),
                np.array(["self", "unknown"]), k=1, return_unfiltered_top1=True,
            )
        np.testing.assert_array_equal(unfiltered, [0, 0])
        np.testing.assert_array_equal(filtered[:, 0], [1, 0])

    def test_tenant_lookup_excludes_same_disk_and_falls_back(self):
        shape, mean, hit = lookup_predictions(
            ["a", "a", "b"], ["a", "b", "missing"],
            np.array(["self", "other", "only"]), np.array(["self", "only", "query"]),
            np.array([[1., 0.], [0., 1.], [2., 2.]]), np.array([1., 2., 3.]),
            np.full((3, 2), -1.), np.full(3, -1.),
        )
        np.testing.assert_array_equal(shape[0], [0, 1])
        np.testing.assert_array_equal(mean, [2, -1, -1])
        np.testing.assert_array_equal(hit, [True, False, False])

    def test_embedding_mismatch_never_rebuilds(self):
        algorithm = object.__new__(ReadOnlyTIDAL)
        algorithm._all_items = pd.DataFrame({"description": ["text"]})
        algorithm.embedding_model = "expected"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.joblib"
            joblib.dump({"model_name": "wrong"}, path)
            with patch("experiments.common.EMBEDDING_CACHE", path):
                with self.assertRaisesRegex(RuntimeError, "STOPPED without rebuilding"):
                    algorithm._load_or_compute_all_embeddings()

    def test_full_trace_scheduler_preserves_parent_policy(self):
        rng = np.random.default_rng(42)
        for policy in SCHEDULING_METHODS:
            parent = object.__new__(TIDAL)
            oracle = object.__new__(OracleLadderTIDAL)
            for algorithm in (parent, oracle):
                algorithm.warehouses_resource_allocated = np.array([[90., 0.], [30., 0.], [20., 0.]])
                algorithm.warehouses_max = np.array([[100., 100.]] * 3)
                algorithm.scheduling_method = policy
                algorithm.rejected_by_capacity = 0
            parent.predicted_warehouse_trace = rng.uniform(0, 80, (3, 8))
            vector = rng.uniform(0, 20, 8)
            oracle.variant = "V8_full_trace"
            oracle.predicted_warehouse_trace = np.tile(parent.predicted_warehouse_trace, (1, 252))
            oracle._evaluation_window_trace = lambda item: np.tile(vector, 252)
            item = pd.Series({"disk_capacity": 20., "pre_trace_vector": vector})
            self.assertEqual(parent.select_warehouse(item), oracle.select_warehouse(item))


if __name__ == "__main__":
    result = unittest.main(exit=False).result
    write_json(OUTPUT_ROOT / "test_results.json", {
        "tests_run": result.testsRun, "failures": len(result.failures),
        "errors": len(result.errors), "successful": result.wasSuccessful(),
    })
    sys.exit(0 if result.wasSuccessful() else 1)
