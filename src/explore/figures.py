"""Rebuild a selected cell's diagnostic using its saved foci and threshold."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.defs import (
    load,
    cells_from_dataframe,
    cell_layers_from_dataframe,
    foci_from_dataframe,
)
from src.quant.focus_detection.config import FocusDetectionConfig
from src.quant.focus_detection.fluor_layer import process_fluor_layer
from src.quant.focus_detection.stepwise_plot import plot_detected_foci
from src.util.misc import replace_root_with

from .data import CELL_ID, CHANNEL, CellRecord


class FigureGenerator:
    def __init__(
        self,
        cells: pd.DataFrame,
        layers: pd.DataFrame,
        group_dir: Path,
        root: Path,
        config: FocusDetectionConfig,
        stepwise_figures_dir: Path,
    ):
        self.cells = cells
        self.layers = layers
        self.group_dir = group_dir
        self.root = root
        self.config = config
        self.stepwise_figures_dir = stepwise_figures_dir
        self.foci = None
        # Retain only the most recent source/channel to bound image memory.
        self.fov = None
        self.processed_key = None
        self.processed = None

    def __call__(self, record: CellRecord, channel: str) -> Path:
        if record.source_path is None:
            raise ValueError(f"Source image is unavailable for {record.id}")
        destination = (
            replace_root_with(record.source_path, self.root, self.stepwise_figures_dir)
            / f"id_{record.id}_{channel}.png"
        )
        if destination.is_file():
            return destination
        if self.fov is None or self.fov.source_path != record.source_path:
            self.fov = load(record.source_path, self.root)
            self.processed_key = None
            self.processed = None
        fov = self.fov
        cell_rows = self.cells.loc[self.cells[CELL_ID] == record.id]
        cells = cells_from_dataframe(fov, cell_rows)
        layer_rows = self.layers.loc[
            (self.layers[CELL_ID] == record.id) & (self.layers[CHANNEL] == channel)
        ]
        if len(layer_rows) != 1:
            raise ValueError(
                f"Expected one saved cell-layer record for {record.id} / {channel}"
            )
        cell_layers = cell_layers_from_dataframe(cells, layer_rows)
        cell_layer = next(iter(cell_layers.values()))
        if self.foci is None:
            self.foci = pd.read_csv(
                self.group_dir / "foci.csv",
                dtype={"FOCUS::PROPS::RLE": str},
                float_precision="round_trip",
            )
        focus_rows = self.foci.loc[
            (self.foci[CELL_ID] == record.id) & (self.foci[CHANNEL] == channel)
        ]
        foci = list(foci_from_dataframe(cell_layers, focus_rows).values())
        if len(foci) != cell_layer.props.num_foci:
            raise ValueError("Saved focus count does not match foci.csv")
        threshold = float(cell_layer.props.detection_threshold)
        if not np.isfinite(threshold):
            raise ValueError("Saved detection threshold is not finite")
        for focus in foci:
            if not all(
                hasattr(focus.props, name)
                for name in ("rle", "rle_height", "rle_width")
            ):
                raise ValueError(
                    "Saved foci lack the masks required for a stepwise figure"
                )

        config = self.config.with_additional_config(
            cell_layer.layer.additional_focus_detection_config
        )
        # The plot must describe the saved detection, including its threshold.
        config = replace(
            config,
            detection_threshold_method=cell_layer.props.detection_threshold_method,
            detection_threshold_scope=cell_layer.props.detection_threshold_scope,
        )
        key = (fov.id, channel, config)
        if self.processed_key != key:
            print("Processing fluorescence for this field of view...")
            # No threshold calculation is needed: use the recorded threshold.
            self.processed = process_fluor_layer(
                fov,
                (fov.labels > 0).astype(np.float32),
                cell_layer.layer,
                replace(config, detection_threshold_scope="cell"),
            )
            self.processed_key = key
        if self.processed is None:
            raise ValueError(f"{channel} is not a fluorescence channel")
        # Write via a temporary PNG so an interrupted save is never reused.
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.stem + ".partial.png")
        try:
            plot_detected_foci(
                cells[record.id],
                cell_layer.layer,
                self.processed,
                foci,
                temporary,
                detection_threshold=threshold,
                config=config,
            )
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination
