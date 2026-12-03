# Command-line cell explorer

From the repository directory, run:

```bash
python -m src.explore.main out/stepwise --final-dir out/final --root ../../data
```

Choose a group, fluorescence channel, and representative-cell length bin.
Enter a cell's number or ID to open its stepwise PNG in your default image
viewer, or enter `r` for a random cell in the bin. Missing figures are generated
only when you select a cell, then reused on subsequent selections. The list is paged:
`n`/`p` change pages, `l` redisplays the page, `b` goes back, and `q` quits.
Random selection avoids the last opened cell when another cell is available.

Like `finalize`, the output directory is positional and the input directory is
required. `--root` defaults to `.`; all paths are relative to the working directory.
For example:

```bash
python -m src.explore.main /path/to/out/stepwise --final-dir /path/to/out/final --root /path/to/data
```

The explorer uses the finalized population (including cells with zero foci),
converts saved midline lengths from pixels using the original source calibration,
and applies the same stable length sort and equal-count splitting as the plots.
It bins the whole group before selecting cells with the chosen channel. Bin counts
come from channel metadata/defaults for `rep_foci`; use `--plot intensity` for
`rep_intensity`. If you overrode the bin count when finalizing, supply the same
value with `--n-strata 4`. Finalized outputs do not currently save the run's plot
configuration, so retain the original metadata and source images/labels.

Existing figures are read from the output directory, and missing figures are saved
there when selected. Paths follow the same convention as `quant --save-stepwise-figures`:
`OUT/<source path relative to root>/id_<cell ID>_<channel>.png`.
Generation requires the original images/labels and the finalized `foci.csv`,
including saved focus masks. It uses the recorded foci and detection threshold,
and recomputes the fluorescence preprocessing panels; it does not rerun detection
or modify the quantification CSVs. The last processed FOV/channel is cached in
memory to speed up subsequent selections.

Preprocessing uses pipeline defaults plus channel metadata. If quantification
used custom preprocessing arguments, supply the matching `--bg-sub-radius`,
`--denoise-radius`, `--denoise-amount`, and `--gaussian-sigma` values. These settings
were not saved in the CSVs, so exact preprocessing reconstruction requires matching
the original settings. Already saved PNGs are reused; remove a generated
PNG from the output directory to regenerate it with different settings.
