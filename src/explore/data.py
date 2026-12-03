"""Load the finalized population and locate its saved diagnostic figures."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.defs import load
from src.plot.config import DEFAULT_PLOT_CONFIG

CELL_ID = "CELL::ID"
CHANNEL = "LAYER::CHANNEL_NAME"


@dataclass(frozen=True)
class CellRecord:
    id: str
    length_um: float
    source_path: Path | None = None


def read_population(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    cells = pd.read_csv(directory / "cells.csv", float_precision="round_trip")
    layers = pd.read_csv(directory / "cell_layers.csv")
    for frame, required in (
        (cells, {CELL_ID, "FOV::DIR", "CELL::PROPS::MIDLINE_LENGTH"}),
        (layers, {CELL_ID, CHANNEL}),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{directory}: missing columns: {', '.join(sorted(missing))}"
            )
    if cells.empty or cells[CELL_ID].isna().any() or cells[CELL_ID].duplicated().any():
        raise ValueError(
            f"{directory}: expected a nonempty population with unique cell IDs"
        )
    return cells, layers


def load_fovs(cells: pd.DataFrame, root: Path) -> dict:
    fov_ids = cells[CELL_ID].str.rsplit("_", n=1).str[0]
    required_ids = set(fov_ids)
    fovs = {}
    for relative_dir in cells["FOV::DIR"].fillna("").unique():
        directory = root / relative_dir
        if not directory.is_dir():
            raise ValueError(f"Source directory not found: {directory}. Check --root.")
        for source in sorted(directory.iterdir()):
            if source.suffix.lower() not in {".nd2", ".tif", ".tiff"}:
                continue
            if source.stem.endswith("_labels") or not source.is_file():
                continue
            # Ignore unrelated images without segmentation labels.
            if not any(
                source.with_name(f"{source.stem}_labels{suffix}").is_file()
                for suffix in (".png", ".tif", ".tiff")
            ):
                continue
            fov = load(source, root)
            if fov.id in required_ids:
                fovs[fov.id] = fov
    missing = required_ids - fovs.keys()
    if missing:
        raise ValueError(
            f"Could not match {len(missing)} FOV(s) to the finalized cells. "
            "Check --root and that source images and labels have not changed."
        )

    return fovs


def load_bins(
    cells: pd.DataFrame,
    layers: pd.DataFrame,
    root: Path,
    channel: str,
    plot: str,
    n_strata: int | None,
    fovs: dict | None = None,
    filter_channel: bool = True,
) -> list[list[CellRecord]]:
    """Bin the entire group before selecting cells with the requested channel.

    Saved midline lengths are in pixels. Read source calibration and channel
    plot settings without loading image arrays or repeating focus detection.
    The final CSV's row order preserves the plotting order for tied lengths.
    """
    fovs = load_fovs(cells, root) if fovs is None else fovs
    fov_ids = cells[CELL_ID].str.rsplit("_", n=1).str[0]

    if n_strata is None:
        counts = {
            getattr(
                DEFAULT_PLOT_CONFIG.with_additional_config(
                    layer.additional_plot_config
                ),
                f"rep_{plot}_n_strata",
            )
            for fov in fovs.values()
            for layer in fov.layers
            if layer.is_fluor and layer.name == channel
        }
        if len(counts) != 1:
            raise ValueError("Missing or conflicting bin settings; specify --n-strata.")
        n_strata = counts.pop()

    lengths = pd.to_numeric(cells["CELL::PROPS::MIDLINE_LENGTH"], errors="raise")
    lengths = lengths.to_numpy() * np.array(
        [fovs[fov_id].image_dimensions.microns_per_pixel for fov_id in fov_ids]
    )
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError(
            "Population contains invalid midline lengths; rerun quantification."
        )
    records = [
        CellRecord(str(cell_id), float(length), fovs[fov_id].source_path)
        for cell_id, length, fov_id in zip(cells[CELL_ID], lengths, fov_ids)
    ]
    if n_strata < 1:
        raise ValueError("n_strata must be at least 1")
    # Match plot.rep.main.plot_rep without changing the plotting implementation.
    records.sort(key=lambda cell: cell.length_um)
    bins = np.array_split(np.arange(len(records)), min(n_strata, len(records)))
    channel_ids = set(layers.loc[layers[CHANNEL] == channel, CELL_ID])
    return [
        [
            records[index]
            for index in indices
            if not filter_channel or records[index].id in channel_ids
        ]
        for indices in bins
    ]


def index_figures(directory: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in directory.rglob("*.png"):
        if path.name.endswith(".partial.png"):
            continue
        index.setdefault(path.name, []).append(path)
    return index


def figure_paths(
    index: dict[str, list[Path]], cell_id: str, channel: str
) -> list[Path]:
    # Match the save_fig filename convention, including channel names with dots.
    name = Path(f"id_{cell_id}_{channel}.png").with_suffix(".png").name
    return index.get(name, [])
