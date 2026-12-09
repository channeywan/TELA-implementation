from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import fcntl
import importlib
import importlib.util
import logging
import subprocess
import sys
import threading

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from config.settings import DirConfig


LOGGER = logging.getLogger(__name__)
PYEARTH_SOURCE_ROOT = Path("/data/tidal_info/py-earth")
_EARTH_CLASS = None
_NUMPY_PATCH_LOCK = threading.Lock()
_IMPORT_LOCK = threading.Lock()
_EXTENSION_MODULES = (
    "_basis",
    "_forward",
    "_knot_search",
    "_pruning",
    "_qr",
    "_record",
    "_types",
    "_util",
)


def _clear_partial_pyearth_imports() -> None:
    for name in list(sys.modules):
        if name == "pyearth" or name.startswith("pyearth."):
            del sys.modules[name]


def _compiled_cache_root() -> Path:
    numpy_version = ".".join(np.__version__.split(".")[:2])
    return (
        Path(DirConfig.CLUSTER_INFO_ROOT)
        / ".pyearth_build"
        / f"{sys.implementation.cache_tag}-numpy-{numpy_version}"
    )


def _has_all_extensions(extension_dir: Path) -> bool:
    return all(
        any(
            path.name.startswith(f"{module}.{sys.implementation.cache_tag}")
            for path in extension_dir.glob(f"{module}*.so")
        )
        for module in _EXTENSION_MODULES
    )


def _build_extensions(build_root: Path) -> Path:
    build_lib = build_root / "lib"
    extension_dir = build_lib / "pyearth"
    if _has_all_extensions(extension_dir):
        return extension_dir

    if not (PYEARTH_SOURCE_ROOT / "setup.py").exists():
        raise FileNotFoundError(
            f"py-earth source not found at {PYEARTH_SOURCE_ROOT}"
        )
    build_root.mkdir(parents=True, exist_ok=True)
    lock_path = build_root / ".build.lock"
    with lock_path.open("a+b") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if _has_all_extensions(extension_dir):
            return extension_dir
        build_lib.mkdir(parents=True, exist_ok=True)
        build_temp = build_root / "temp"
        LOGGER.info(
            "building %s native extensions for %s into %s",
            PYEARTH_SOURCE_ROOT,
            sys.implementation.cache_tag,
            build_root,
        )
        completed = subprocess.run(
            [
                sys.executable,
                "setup.py",
                "build_ext",
                "--build-lib",
                str(build_lib),
                "--build-temp",
                str(build_temp),
            ],
            cwd=PYEARTH_SOURCE_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "failed to build /data/tidal_info/py-earth for the current Python "
                f"environment:\n{completed.stdout}\n{completed.stderr}"
            )
        if not _has_all_extensions(extension_dir):
            raise RuntimeError(
                "py-earth build completed without producing every required "
                f"{sys.implementation.cache_tag} extension"
            )
    return extension_dir


def _load_source_with_compiled_extensions(extension_dir: Path):
    package_dir = PYEARTH_SOURCE_ROOT / "pyearth"
    spec = importlib.util.spec_from_file_location(
        "pyearth",
        package_dir / "__init__.py",
        submodule_search_locations=[str(package_dir), str(extension_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create a pyearth spec from {package_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["pyearth"] = module
    spec.loader.exec_module(module)
    return module


def ensure_pyearth_available():
    """Load the repository's py-earth under the active Python ABI.

    The checked-in binaries in /data/tidal_info/py-earth target Python 3.10.
    tidal2 currently uses Python 3.11, so the C extensions are compiled once
    into an ignored cache below cluster_info and combined with the original
    Python sources at import time.
    """
    global _EARTH_CLASS
    if _EARTH_CLASS is not None:
        return _EARTH_CLASS
    with _IMPORT_LOCK:
        if _EARTH_CLASS is not None:
            return _EARTH_CLASS
        source_root = str(PYEARTH_SOURCE_ROOT)
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        try:
            module = importlib.import_module("pyearth")
            module_path = Path(module.__file__).resolve()
            if not module_path.is_relative_to(PYEARTH_SOURCE_ROOT.resolve()):
                raise ImportError(
                    f"loaded pyearth from unexpected location: {module_path}"
                )
        except (ImportError, ModuleNotFoundError, OSError):
            _clear_partial_pyearth_imports()
            extension_dir = _build_extensions(_compiled_cache_root())
            module = _load_source_with_compiled_extensions(extension_dir)

        # py-earth uses the pre-scikit-learn-1.8 keyword force_all_finite.
        earth_module = importlib.import_module("pyearth.earth")
        from sklearn.utils.validation import check_X_y as sklearn_check_x_y

        def compatible_check_x_y(*args, force_all_finite=None, **kwargs):
            if force_all_finite is not None:
                kwargs["ensure_all_finite"] = force_all_finite
            return sklearn_check_x_y(*args, **kwargs)

        earth_module.check_X_y = compatible_check_x_y
        _EARTH_CLASS = module.Earth
        return _EARTH_CLASS


@contextmanager
def _numpy_lstsq_scalar_residual_compatibility():
    """Adapt NumPy 2.4's one-element residual array for old py-earth code."""
    with _NUMPY_PATCH_LOCK:
        original = np.linalg.lstsq

        class ResidualScalar(float):
            def __new__(cls, value: float, size: int):
                instance = super().__new__(cls, value)
                instance.size = size
                return instance

        def compatible_lstsq(*args, **kwargs):
            coefficients, residuals, rank, singular_values = original(
                *args, **kwargs
            )
            residual_array = np.asarray(residuals)
            if residual_array.size == 0:
                residuals = ResidualScalar(0.0, 0)
            elif residual_array.size == 1:
                residuals = ResidualScalar(
                    float(residual_array.reshape(-1)[0]), 1
                )
            return coefficients, residuals, rank, singular_values

        np.linalg.lstsq = compatible_lstsq
        try:
            yield
        finally:
            np.linalg.lstsq = original


class FirstDegreeEarthRegressor(RegressorMixin, BaseEstimator):
    """Pickle-stable adapter around the original Earth(max_degree=1)."""

    def __init__(self, max_degree: int = 1) -> None:
        self.max_degree = max_degree

    def fit(self, x, y):
        x_array = np.asarray(x, dtype=np.float64)
        y_array = np.asarray(y, dtype=np.float64).reshape(-1)
        if x_array.ndim != 2:
            raise ValueError(f"Earth features must be 2-D, got {x_array.shape}")
        if len(x_array) != len(y_array):
            raise ValueError("Earth features and targets have different lengths")
        if len(x_array) == 0:
            raise ValueError("Earth training data is empty")
        if not np.isfinite(x_array).all() or not np.isfinite(y_array).all():
            raise ValueError("Earth training data contain NaN/inf")
        earth_class = ensure_pyearth_available()
        self.model_ = earth_class(max_degree=self.max_degree)
        with _numpy_lstsq_scalar_residual_compatibility():
            self.model_.fit(x_array, y_array)
        fitted = np.asarray(self.model_.predict(x_array), dtype=np.float64)
        if not np.isfinite(fitted).all():
            raise FloatingPointError(
                "Earth fitted successfully but produced NaN/inf on training data"
            )
        return self

    def predict(self, x):
        if not hasattr(self, "model_"):
            raise RuntimeError("Earth regressor must be fitted before predict()")
        x_array = np.asarray(x, dtype=np.float64)
        if x_array.ndim != 2:
            raise ValueError(f"Earth features must be 2-D, got {x_array.shape}")
        if not np.isfinite(x_array).all():
            raise ValueError("Earth prediction features contain NaN/inf")
        prediction = np.asarray(self.model_.predict(x_array), dtype=np.float64)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Earth produced NaN/inf predictions")
        return prediction.reshape(-1)


def make_first_degree_mars() -> FirstDegreeEarthRegressor:
    return FirstDegreeEarthRegressor(max_degree=1)
