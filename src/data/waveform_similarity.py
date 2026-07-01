from __future__ import annotations
from tslearn.metrics import cdist_dtw, dtw
import numpy as np


def normalize_traces(traces: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalize traces independently along the time axis."""
    traces = np.asarray(traces, dtype=np.float32)
    if traces.ndim == 1:
        traces = traces.reshape(1, -1)
    mean = traces.mean(axis=1, keepdims=True)
    std = traces.std(axis=1, keepdims=True)
    return (traces - mean) / np.maximum(std, eps)


def as_tslearn_traces(traces: np.ndarray) -> np.ndarray:
    """Convert traces to tslearn shape: (n_samples, n_timestamps, 1)."""
    traces = np.asarray(traces, dtype=np.float32)
    if traces.ndim == 1:
        traces = traces.reshape(1, -1)
    if traces.ndim == 2:
        return traces[:, :, None]
    if traces.ndim == 3:
        return traces
    raise ValueError(f"traces must be 1-D, 2-D, or 3-D, got shape={traces.shape}")


def calc_constrained_dtw_distance(ts1, ts2, window_size: int = 24) -> float:
    """Calculate hard DTW distance with a Sakoe-Chiba constraint."""
    return float(
        dtw(
            ts1,
            ts2,
            global_constraint="sakoe_chiba",
            sakoe_chiba_radius=window_size,
        )
    )


def calc_constrained_dtw_matrix(
    traces: np.ndarray,
    window_size: int = 24,
    normalize: bool = True,
    n_jobs: int = -1,
) -> np.ndarray:
    """Calculate a constrained DTW distance matrix for aligned traces."""
    traces = normalize_traces(traces) if normalize else np.asarray(traces, dtype=np.float32)
    return cdist_dtw(
        as_tslearn_traces(traces),
        global_constraint="sakoe_chiba",
        sakoe_chiba_radius=window_size,
        n_jobs=n_jobs,
    )


def matrix_upper_values(matrix: np.ndarray) -> np.ndarray:
    """Return upper-triangle values excluding the diagonal."""
    matrix = np.asarray(matrix)
    if matrix.shape[0] < 2:
        return np.array([], dtype=matrix.dtype)
    rows, cols = np.triu_indices(matrix.shape[0], k=1)
    return matrix[rows, cols]
