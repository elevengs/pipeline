from functools import lru_cache
from pathlib import Path
from threading import RLock

import pandas as pd

from src.defs import cells_from_dataframe
from src.plot.config import DEFAULT_PLOT_CONFIG
from src.quant.ezmaps.rep_map import maps_to_rep_map

from .data import CELL_ID, CHANNEL, load_bins, load_fovs, read_population
from .figures import FigureGenerator


class Population:
    def __init__(self, directory, root, out, config, n_strata=None):
        self.lock = RLock()
        self.cells_df, self.layers_df = read_population(directory)
        self.foci = pd.read_csv(
            directory / "foci.csv",
            dtype={"FOCUS::PROPS::RLE": str},
            float_precision="round_trip",
        )
        self.fovs = load_fovs(self.cells_df, root)
        self.cells = {}
        fov_ids = self.cells_df[CELL_ID].str.rsplit("_", n=1).str[0]
        for fov_id, fov in self.fovs.items():
            self.cells.update(
                cells_from_dataframe(fov, self.cells_df.loc[fov_ids == fov_id])
            )
        self.root = root
        self.n_strata = n_strata
        self.generator = FigureGenerator(
            self.cells_df, self.layers_df, directory, root, config, out
        )
        self.generator.foci = self.foci
        self.all_bins = lru_cache(maxsize=None)(self._all_bins)
        self.bins = lru_cache(maxsize=None)(self._bins)
        self.representative = lru_cache(maxsize=2)(self._representative)

    @property
    def channels(self):
        return sorted(self.layers_df[CHANNEL].dropna().unique().tolist())

    def _all_bins(self, channel):
        return load_bins(
            self.cells_df,
            self.layers_df,
            self.root,
            channel,
            "foci",
            self.n_strata,
            self.fovs,
            filter_channel=False,
        )

    def _bins(self, channel):
        channel_ids = set(
            self.layers_df.loc[self.layers_df[CHANNEL] == channel, CELL_ID]
        )
        return [
            [record for record in records if record.id in channel_ids]
            for records in self.all_bins(channel)
        ]

    def plot_config(self, channel):
        configs = {
            DEFAULT_PLOT_CONFIG.with_additional_config(layer.additional_plot_config)
            for fov in self.fovs.values()
            for layer in fov.layers
            if layer.is_fluor and layer.name == channel
        }
        if len(configs) != 1:
            raise ValueError(f"Conflicting plot settings for {channel}")
        return configs.pop()

    def _representative(self, channel, bin_index):
        records = self.all_bins(channel)[bin_index]
        if not records:
            raise ValueError("No cells in this bin have the selected channel")
        cells = [self.cells[record.id] for record in records]
        return maps_to_rep_map(
            cells, average_method=self.plot_config(channel).rep_foci_average_method
        )

    def cell_bin(self, channel, cell_id):
        for index, records in enumerate(self.bins(channel)):
            if any(record.id == cell_id for record in records):
                return index
        return None

    def stepwise(self, channel, cell_id):
        bin_index = self.cell_bin(channel, cell_id)
        if bin_index is None:
            raise ValueError(f"{cell_id} has no saved {channel} layer")
        record = next(r for r in self.bins(channel)[bin_index] if r.id == cell_id)
        return self.generator(record, channel)

    def fov_image(self, fov_id, layer_index):
        for other_id, fov in self.fovs.items():
            if other_id != fov_id:
                fov._data = None
        fov = self.fovs[fov_id]
        layer = next(layer for layer in fov.layers if layer.index == layer_index)
        return fov.layer_data(layer)


def find_groups(final_dir: Path):
    groups = {
        str(path.parent.relative_to(final_dir)): path.parent
        for path in sorted(final_dir.rglob("cells.csv"))
        if (path.parent / "cell_layers.csv").is_file()
        and (path.parent / "foci.csv").is_file()
    }
    if not groups:
        raise ValueError(
            f"No finalized cells, cell_layers, and foci CSVs in {final_dir}"
        )
    return groups
