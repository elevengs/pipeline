"""Interactive web explorer for finalized cell populations."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

from src.quant.focus_detection.config import DEFAULT_DETECTION_CONFIG

from .web import create_app


def main() -> None:
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(prog="explore", description=__doc__)
    parser.add_argument(
        "--final-dir",
        type=Path,
        required=True,
        help="Directory containing finalized group CSVs.",
    )
    parser.add_argument(
        "out",
        type=Path,
        help="Directory for existing and newly generated stepwise figures. The source directory structure relative to --root is preserved.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Original data/metadata root, used for pixel calibration; default: '.'.",
    )
    parser.add_argument(
        "--n-strata",
        type=int,
        help="Override bin count; use the value passed to finalize if it differed from metadata/defaults (normally 4).",
    )
    for name in ("bg_sub_radius", "denoise_radius", "denoise_amount", "gaussian_sigma"):
        parser.add_argument(
            "--" + name.replace("_", "-"),
            type=float,
            default=getattr(DEFAULT_DETECTION_CONFIG, name),
            help=f"Preprocessing for generated figures; match the quant run (default: {getattr(DEFAULT_DETECTION_CONFIG, name)}; channel metadata takes precedence).",
        )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()
    if args.n_strata is not None and args.n_strata < 1:
        parser.error("--n-strata must be at least 1")
    try:
        config = replace(
            DEFAULT_DETECTION_CONFIG,
            **{
                name: getattr(args, name)
                for name in (
                    "bg_sub_radius",
                    "denoise_radius",
                    "denoise_amount",
                    "gaussian_sigma",
                )
            },
        )
        app = create_app(
            args.final_dir.resolve(),
            args.root.resolve(),
            args.out.resolve(),
            config,
            args.n_strata,
        )
        app.run(host=args.host, port=args.port, debug=False)
    except (EOFError, KeyboardInterrupt):
        print("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
