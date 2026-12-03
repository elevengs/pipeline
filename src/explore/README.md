# Cell explorer

## Goals

Display a plot (such as the rep_foci plot) and allow clicking on individual foci to determine what cell they came from, show the cell's stepwise plot, etc.

For a given cell, you should be able to see its map transformed to the same coordinates as the rep cell.

## Views

### Plot View

Shows the representative foci plot for a selected group, fluorescence channel, and length bin.
Hover a point for its focus and cell IDs; click it to open Cell View. You can also
choose a cell by ID or use **Random cell**, including cells with no foci.

### Cell View

Shows the selected cell's measurements, source image, stepwise figure, and map
transformed onto its bin's representative cell. The overlay includes the cell's
outline, midline, poles, and foci. Selecting a mirrored focus applies the same
mirroring to the cell overlay.

Missing stepwise figures are generated on selection and saved in the supplied
output directory. Existing figures are reused. The full-size image opens from
the link above the figure.

### FOV View

Shows the original field of view with selectable image layers, contrast controls,
and cell outlines. Drag to pan, scroll to zoom, and double-click to reset. Zoom
is preserved when changing layers or contrast. Click within a cell to open its
Cell View; cells outside the finalized population cannot be selected. The
selected cell is outlined in yellow.

## Running

From the repository directory:

```bash
nix develop
python -m src.explore.main out/stepwise --final-dir out/final --root ../../data
```

Open **http://127.0.0.1:8050**. Use `--port` to change the port and `--host` to
change the bind address. Dash and Plotly are supplied by the project's Nix
environment through `pyproject.toml` and `uv.lock`.

`--final-dir` contains finalized group directories with `cells.csv`,
`cell_layers.csv`, and `foci.csv`. `--root` is the original data/metadata root.
The positional output directory holds stepwise figures, following the quant
convention: `OUT/<source path relative to root>/id_<cell ID>_<channel>.png`.

The explorer uses the plotting code's stable length sort, equal-count bins,
representative map calculation, and source calibration. Plot settings come from
channel metadata and defaults. If finalize used a different bin count, pass
`--n-strata`. Other plot overrides must match the channel metadata. Initial bin
loading reconstructs cell maps from the original segmentation masks and can take
a while; maps and the two most recently used representative bins are kept in memory.

Stepwise generation uses saved foci and thresholds, and recomputes fluorescence
preprocessing. If quant used custom preprocessing, supply the matching
`--bg-sub-radius`, `--denoise-radius`, `--denoise-amount`, and `--gaussian-sigma`.
Channel metadata takes precedence. Existing PNGs are reused regardless of these
settings. Quantification CSVs are read only.
