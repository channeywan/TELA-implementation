from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cluster_info_init.cluster_info_initializer import ClusterInfoInitializer
from cluster_info_init.dump_trace import DumpTrace
from config.settings import DataConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tidal2",
        description="Run tidal2 tasks.",
    )
    parser.add_argument(
        "task",
        nargs="?",
        choices=["init", "dump_trace"],
        default=None,
        help="Task to run. Only init and dump_trace are implemented for now.",
    )
    parser.add_argument(
        "--clusters",
        default=None,
        help="Comma-separated cluster indexes. Defaults to DataConfig.CLUSTER_DIR_LIST.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )
    return parser




def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    _configure_logging(args.log_level)

    if args.task == "init":
        initializer = ClusterInfoInitializer()
        initializer.init_cluster_info()
        return
    if args.task == "dump_trace":
        dump_trace = DumpTrace()
        dump_trace.dump_aligned_trace()
        return



if __name__ == "__main__":
    main()
