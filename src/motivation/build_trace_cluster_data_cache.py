from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config.settings import DataConfig, DirConfig
from data.loader import DiskDataLoader


LOGGER = logging.getLogger(__name__)
TRACE_CHANNEL = "bandwidth"
DEFAULT_OUTPUT_PATH = (
    Path(DirConfig.CLUSTER_INFO_ROOT)
    / "disk_items_and_aligned_bandwidth_traces.joblib"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack all selected disk items and aligned bandwidth traces into one cache."
    )
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    return parser


def build_cache(output_path: Path) -> tuple[int, tuple[int, ...]]:
    LOGGER.info("loading items and aligned traces from the source database")
    items, trace_db = DiskDataLoader().load_items_and_aligned_trace(
        DataConfig.CLUSTER_DIR_LIST
    )
    items = items.reset_index(drop=True)

    LOGGER.info("stacking %d bandwidth traces", len(items))
    traces = np.stack(
        [
            trace_db[int(row["cluster_index"])][row["disk_ID"]][TRACE_CHANNEL]
            .iloc[: DataConfig.TRACE_LEN]
            .to_numpy(dtype=np.float32)
            for _, row in items.iterrows()
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("writing uncompressed cache to %s", output_path)
    joblib.dump((items, traces), output_path, compress=0)
    LOGGER.info(
        "cache completed: items=%d traces_shape=%s dtype=%s",
        len(items),
        traces.shape,
        traces.dtype,
    )
    return len(items), traces.shape


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    build_cache(args.output_path)


if __name__ == "__main__":
    main()
