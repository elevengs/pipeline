"""Interactive terminal browser for saved stepwise cell figures."""

import argparse
from collections.abc import Callable
from dataclasses import replace
import os
from pathlib import Path
import random
import subprocess
import sys

from src.quant.focus_detection.config import DEFAULT_DETECTION_CONFIG

from .data import (
    CHANNEL,
    CellRecord,
    figure_paths,
    index_figures,
    load_bins,
    read_population,
)
from .figures import FigureGenerator


def prompt(message: str) -> str:
    answer = input(message).strip()
    if answer.lower() in {"q", "quit"}:
        raise EOFError
    return answer


def choose(title: str, options: list[str]) -> int | None:
    print(f"\n{title}")
    for index, label in enumerate(options, 1):
        print(f"  {index}. {label}")
    while True:
        answer = prompt("Choose number or name [b: back, q: quit]: ")
        if answer.lower() in {"b", "back"}:
            return None
        if answer in options:
            return options.index(answer)
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return int(answer) - 1
        print("Please choose one of the listed options.")


def open_figure(path: Path) -> None:
    """Ask the OS to open the PNG in the user's default image viewer."""
    path = path.resolve()
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        command = "open" if sys.platform == "darwin" else "xdg-open"
        subprocess.run([command, str(path)], check=True)


def browse_cells(
    cells: list[CellRecord],
    channel: str,
    figures: dict[str, list[Path]],
    page_size: int = 25,
    generate: Callable[[CellRecord, str], Path] | None = None,
) -> None:
    if not cells:
        print("No cells in this bin have the selected channel.")
        return
    paths = {cell.id: figure_paths(figures, cell.id, channel) for cell in cells}
    available = [cell for cell in cells if len(paths[cell.id]) == 1]
    print(
        f"\n{len(cells)} cells; {len(available)} have a unique saved stepwise figure."
    )
    page = 0
    previous_id = None

    def show_page():
        start = page * page_size
        end = min(start + page_size, len(cells))
        print(f"\nCells {start + 1}–{end} of {len(cells)} (midline length in µm)")
        for index in range(start, end):
            cell = cells[index]
            count = len(paths[cell.id])
            if count == 1:
                status = ""
            elif count == 0:
                status = " [generate on selection]" if generate else " [figure missing]"
            else:
                status = " [multiple figures]"
            print(f"  {index + 1:4}. {cell.id}  {cell.length_um:.4f}{status}")

    show_page()
    while True:
        answer = prompt(
            "\nCell number/ID, r: random, n/p: next/previous page, "
            "l: list, b: bins, q: quit: "
        )
        command = answer.lower()
        if command in {"b", "back"}:
            return
        if command in {"n", "p", "l"}:
            page = max(
                0,
                min(
                    (len(cells) - 1) // page_size,
                    page + {"n": 1, "p": -1, "l": 0}[command],
                ),
            )
            show_page()
            continue
        if command in {"r", "random"}:
            pool = cells if generate else available
            if not pool:
                print(
                    "No saved figures in this bin. Generate them with quant --save-stepwise-figures."
                )
                continue
            candidates = [cell for cell in pool if cell.id != previous_id]
            cell = random.choice(candidates or pool)
        elif answer.isdigit() and 1 <= int(answer) <= len(cells):
            cell = cells[int(answer) - 1]
        else:
            cell = next((cell for cell in cells if cell.id == answer), None)
            if cell is None:
                print("Choose a listed cell number/ID or one of the commands.")
                continue
        matches = paths[cell.id]
        if not matches and generate is not None:
            print(f"Generating stepwise figure for {cell.id} / {channel}...")
            try:
                generated = generate(cell, channel)
            except Exception as exc:
                print(f"Could not generate figure: {exc}")
                continue
            matches = paths[cell.id] = [generated]
            figures[generated.name] = matches
        if not matches:
            print(
                f"No saved figure for {cell.id} / {channel}. Check the output directory or generate it with quant --save-stepwise-figures."
            )
            continue
        if len(matches) > 1:
            print(
                "Multiple matching figures; choose an output directory containing one run:"
            )
            for path in matches:
                print(f"  {path}")
            continue
        print(f"Opening {cell.id} ({cell.length_um:.4f} µm): {matches[0]}")
        try:
            open_figure(matches[0])
        except (OSError, subprocess.CalledProcessError) as exc:
            print(
                f"Could not open the image viewer: {exc}. Open the path above manually."
            )
        else:
            previous_id = cell.id


def explore(args: argparse.Namespace) -> None:
    groups = sorted(
        path.parent
        for path in args.final_dir.rglob("cells.csv")
        if (path.parent / "cell_layers.csv").is_file()
    )
    if not groups:
        raise ValueError(
            f"No finalized cells.csv / cell_layers.csv pairs found in {args.final_dir}."
        )
    print(
        "Cell explorer — representative-cell length bins. Enter q at any prompt to quit."
    )
    print("Indexing saved stepwise figures...")
    figures = index_figures(args.out)
    if not figures:
        print(
            "No saved stepwise PNGs found; figures will be generated when you select a cell."
        )
    while True:
        group_index = choose(
            "Group", [str(path.relative_to(args.final_dir)) for path in groups]
        )
        if group_index is None:
            return
        try:
            cells, layers = read_population(groups[group_index])
        except (OSError, ValueError) as exc:
            print(f"Could not load group: {exc}")
            continue
        channels = sorted(layers[CHANNEL].dropna().unique().tolist())
        if not channels:
            print("No fluorescence channels found in the cell-layer table.")
            continue
        bins_by_channel = {}
        generator = FigureGenerator(
            cells,
            layers,
            groups[group_index],
            args.root,
            replace(
                DEFAULT_DETECTION_CONFIG,
                **{
                    key: getattr(args, key)
                    for key in (
                        "bg_sub_radius",
                        "denoise_radius",
                        "denoise_amount",
                        "gaussian_sigma",
                    )
                },
            ),
            stepwise_figures_dir=args.out,
        )
        while True:
            channel_index = choose("Fluorescence channel", channels)
            if channel_index is None:
                break
            channel = channels[channel_index]
            try:
                if channel not in bins_by_channel:
                    print(
                        "Reading source calibration and reconstructing length bins..."
                    )
                    bins_by_channel[channel] = load_bins(
                        cells, layers, args.root, channel, args.plot, args.n_strata
                    )
                bins = bins_by_channel[channel]
            except (OSError, ValueError) as exc:
                print(f"Could not load bins: {exc}")
                continue
            print(
                f"Using {len(bins)} rank-based bins for rep_{args.plot}; shortest cells first."
            )
            while True:
                labels = [
                    f"Bin {i}: {len(items)} cells, {items[0].length_um:.4f}–{items[-1].length_um:.4f} µm"
                    if items
                    else f"Bin {i}: no cells with this channel"
                    for i, items in enumerate(bins, 1)
                ]
                bin_index = choose("Length bin", labels)
                if bin_index is None:
                    break
                browse_cells(bins[bin_index], channel, figures, generate=generator)


def main() -> None:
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
        "--plot",
        choices=("foci", "intensity"),
        default="foci",
        help="Representative plot whose bin count to use (default: foci).",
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
    args = parser.parse_args()
    if args.n_strata is not None and args.n_strata < 1:
        parser.error("--n-strata must be at least 1")
    try:
        explore(args)
    except (EOFError, KeyboardInterrupt):
        print("\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
