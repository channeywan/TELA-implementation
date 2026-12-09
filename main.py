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
from data.dataset_split import (
    DATASET_MODES,
    DEFAULT_FLAT_SELECTION_PATH,
    RANDOM_30_70,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tidal2",
        description="Run tidal2 tasks.",
    )
    parser.add_argument(
        "task",
        nargs="?",
        choices=["init", "dump_trace", "train", "placement"],
        default=None,
        help="Task to run.",
    )
    parser.add_argument(
        "--clusters",
        default=None,
        help=(
            "Comma-separated cluster indexes for init/dump_trace. "
            "Algorithm dataset splits always use DataConfig.CLUSTER_DIR_LIST."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging verbosity.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["oda", "scda", "tela", "tidal"],
        default=None,
        help="Algorithm used by the train or placement task.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help=(
            "Retrain reusable SCDA/TELA/TIDAL artifacts before placement; "
            "TELA Earth models always retrain."
        ),
    )
    parser.add_argument(
        "--scheduling-method",
        choices=[
            "all",
            "min_peak_utilization",
            "min_delta_utilization_variance",
        ],
        default="all",
        help=(
            "TIDAL online placement objective. The default 'all' runs both "
            "policies independently from empty warehouse state."
        ),
    )
    parser.add_argument(
        "--disk-limit",
        type=int,
        default=None,
        help="Optional smoke-test limit within the selected placement pool.",
    )
    parser.add_argument(
        "--dataset-mode",
        choices=DATASET_MODES,
        default=RANDOM_30_70,
        help=(
            "Dataset construction: random_30_70 uses 30%% of all disks for "
            "training and 70%% for placement; flat_22023 uses the selected "
            "flat subset for placement and the same 9,923-disk training size "
            "sampled from its complement."
        ),
    )
    parser.add_argument(
        "--flat-selection-path",
        type=Path,
        default=DEFAULT_FLAT_SELECTION_PATH,
        help="selected_items.csv used by --dataset-mode flat_22023.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help=(
            "Estimator and placement-order seed; dataset membership uses the "
            "fixed seed in DataConfig.DATASET_SPLIT_RANDOM_STATE."
        ),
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

    if args.clusters:
        if args.task in {"train", "placement"}:
            parser.error(
                "--clusters applies only to init/dump_trace; model runs use "
                "--dataset-mode over DataConfig.CLUSTER_DIR_LIST"
            )
        try:
            DataConfig.CLUSTER_DIR_LIST = [
                int(value.strip())
                for value in args.clusters.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            parser.error(f"invalid --clusters value: {exc}")

    if args.task == "init":
        initializer = ClusterInfoInitializer()
        initializer.init_cluster_info()
        return
    if args.task == "dump_trace":
        dump_trace = DumpTrace()
        dump_trace.dump_aligned_trace()
        return

    if args.task in {"train", "placement"}:
        if args.algorithm is None:
            parser.error(f"{args.task} requires --algorithm")
        if args.task == "train" and args.algorithm == "oda":
            parser.error("ODA has no trainable model")
        from algorithms import ODA, SCDA, TELA, TIDAL

        classes = {"oda": ODA, "scda": SCDA, "tela": TELA, "tidal": TIDAL}
        common_arguments = {
            "disk_limit": args.disk_limit,
            "random_state": args.random_state,
            "dataset_mode": args.dataset_mode,
            "flat_selection_path": args.flat_selection_path,
        }
        if args.algorithm == "tidal":
            selected_method = (
                "min_peak_utilization"
                if args.scheduling_method == "all"
                else args.scheduling_method
            )
            algorithm = TIDAL(
                scheduling_method=selected_method,
                **common_arguments,
            )
        else:
            algorithm = classes[args.algorithm](**common_arguments)
        if args.task == "train":
            if args.algorithm == "scda":
                algorithm.train_model()
            else:
                algorithm.train_models()
            return
        if args.retrain:
            if args.algorithm == "scda":
                algorithm.train_model()
            elif args.algorithm == "tela":
                algorithm.train_models()
            elif args.algorithm == "tidal":
                algorithm.train_models()
        if args.algorithm == "tidal" and args.scheduling_method == "all":
            # Run each policy in a fresh object so no predicted/actual warehouse
            # state leaks from the first scheduling episode into the second.
            # Static predictions and the read-only trace database are shared to
            # avoid repeating the two most expensive placement preparations.
            algorithm.run()
            variance_algorithm = TIDAL(
                scheduling_method="min_delta_utilization_variance",
                disks_trace=algorithm.disks_trace,
                loader=algorithm.loader,
                **common_arguments,
            )
            variance_algorithm.reuse_predictions_from(algorithm)
            variance_algorithm.run()
            return
        algorithm.run()
        return

    parser.print_help()



if __name__ == "__main__":
    main()
