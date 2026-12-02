from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection

from src.defs import Cell, Focus, Layer
from src.quant.focus_detection.fluor_layer import FluorLayerData
from src.util.misc import FIGURE_LOCK
from src.util.save import save_fig
from .config import FocusDetectionConfig
from .rle import decode_rle


def draw_pixel_boundary(axis, mask, color, zorder=3):
    """Draw only exposed pixel edges, at half-integer image coordinates."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, 1, constant_values=False)
    segments = []
    for neighbor, start_offset, end_offset in (
        (padded[:-2, 1:-1], (-0.5, -0.5), (0.5, -0.5)),  # top
        (padded[2:, 1:-1], (-0.5, 0.5), (0.5, 0.5)),  # bottom
        (padded[1:-1, :-2], (-0.5, -0.5), (-0.5, 0.5)),  # left
        (padded[1:-1, 2:], (0.5, -0.5), (0.5, 0.5)),  # right
    ):
        rows, columns = np.nonzero(mask & ~neighbor)
        centers = np.column_stack((columns, rows))
        segments.extend(zip(centers + start_offset, centers + end_offset))

    if segments:
        axis.add_collection(
            LineCollection(
                segments, colors=color, linewidths=1, capstyle="butt", zorder=zorder
            ),
            autolim=False,
        )


def plot_detected_foci(
    cell: Cell,
    layer: Layer,
    fluor_layer_data: FluorLayerData,
    foci: list[Focus],
    dest: Path,
    *,
    detection_threshold: float,
    config: FocusDetectionConfig
):
    fov = cell.fov
    crop = cell.map.bounding_box.crop

    thresholded_fluor_final = fluor_layer_data.fluor_final * (
        fluor_layer_data.fluor_final > detection_threshold
    ).astype(np.float32)

    plot_titles_and_contents = [
        ("original", fov.layer_data(layer)),
        ("background corrected", fluor_layer_data.fluor_minus_bg),
        ("denoised", fluor_layer_data.fluor_minus_bg_sharp),
        ("final", fluor_layer_data.fluor_final),
        (f"thresholded \n >{round(detection_threshold, 2)}, method = {config.detection_threshold_method}, per {config.detection_threshold_scope}", thresholded_fluor_final),
        ("map", cell.mask),
        ("phase", fov.phase_data()),
    ]

    # Show the measured focus masks on the final fluorescence image.
    SHOW_FOCI_ON_IDX = 3

    # Show the mapped foci on the "map" layer
    SHOW_MAP_ON_IDX = 5

    with FIGURE_LOCK:
        fig, unraveled_axes = plt.subplots(
            2, 4, figsize=(15, 10), sharex=False, sharey=False
        )

        axes = unraveled_axes.ravel()
        for axis in axes[len(plot_titles_and_contents) :]:
            axis.set_visible(False)

        def draw_cell_boundary(i):
            draw_pixel_boundary(axes[i], crop(cell.mask), color="white")

        def show(i, x):
            pixels = crop(x)
            axes[i].imshow(pixels, interpolation="nearest", origin="upper")
            height, width = pixels.shape
            axes[i].set_xlim(-0.5, width - 0.5)
            axes[i].set_ylim(height - 0.5, -0.5)

        for focus in foci:
            focus_mask = decode_rle(
                focus.props.rle,
                focus.props.rle_height,
                focus.props.rle_width,
            )
            draw_pixel_boundary(
                axes[SHOW_FOCI_ON_IDX], focus_mask, color="red", zorder=4
            )
            axes[SHOW_FOCI_ON_IDX].add_patch(
                plt.Circle(
                    (focus.props.dim_1_coordinate, focus.props.dim_0_coordinate),
                    radius=2 * focus.props.radius,  # Match the circle mask.
                    fill=False,
                    edgecolor="lightcoral",
                    linestyle="--",
                    linewidth=1,
                    zorder=5,
                )
            )

        cell.map.show(
            ax=axes[SHOW_MAP_ON_IDX],
            render=False,
            cell_points=[focus.cell_point for focus in foci],
        )

        for i, (axis, (plot_title, plot_contents)) in enumerate(
            zip(axes, plot_titles_and_contents)
        ):
            axis.set_title(plot_title)
            show(i, plot_contents)
            if i == SHOW_MAP_ON_IDX:
                continue
            draw_cell_boundary(i)

        plt.tight_layout()

        save_fig(fig, path_basename=dest, save_svg=False)
        plt.close(fig)
