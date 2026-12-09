"""Run the verification suite without editing existing algorithms/artifacts."""
from __future__ import annotations

from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from experiments.common import audit_context, configure_logging, load_context, parser_for, selected_modes
from experiments.exp1_oracle_ladder import run_experiment as run_ladder
from experiments.exp2_text_ceiling import run_experiment as run_text
from experiments.exp3_tenant import run_part1, run_part2
from experiments.report import build_report


def main():
    parser = parser_for("Full TIDAL verification suite: audit, text, tenant, oracle ladder")
    parser.add_argument("--steps", nargs="+", choices=["audit", "text", "tenant", "ladder"], default=["audit", "text", "tenant", "ladder"])
    args = parser.parse_args()
    configure_logging()
    try:
        with threadpool_limits(limits=args.threads):
            contexts = [load_context(mode) for mode in selected_modes(args.dataset_mode)]
            for ctx in contexts:
                audit_context(ctx)
            if "text" in args.steps:
                for ctx in contexts:
                    run_text(ctx)
            if "tenant" in args.steps:
                for ctx in contexts:
                    run_part1(ctx)
                run_part2(contexts[0])
            if "ladder" in args.steps:
                for ctx in sorted(contexts, key=lambda value: value.mode != "flat_22023"):
                    run_ladder(ctx)
    finally:
        build_report()


if __name__ == "__main__":
    main()
