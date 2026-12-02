from collections.abc import Sequence
import numpy as np
from skimage import feature
from types import SimpleNamespace

from .fluor_layer import FluorLayerData
from src.defs import Cell, CellLayer, Focus, Layer
from src.quant.ezmaps import locate
from .stepwise_plot import plot_detected_foci
from .config import FocusDetectionConfig
from .threshold import get_detection_threshold
from .masks import create_circle_mask, create_intensity_island_mask
from .rle import encode_rle


def detect_foci(
    cell: Cell,
    layer: Layer,
    fluor_layers_data: Sequence[FluorLayerData | None],
    dilated_labels: np.ndarray,
    config: FocusDetectionConfig,
    stepwise_figure_dest=None,
) -> tuple[CellLayer, list[Focus]]:
    """Returns ``(cell_layer, foci)``.

    ``cell_layer`` is a ``CellLayer`` derived from this cell and this layer (obviously).
    ``foci`` is a list of each focus in the cell on this layer.

    Arguments:
    ``fluor_layers_data`` -- list of each ``layer``'s data in order by index, except ``None`` if the layer is not fluorescence.
    ``cell`` -- the cell in which the foci we are detecting reside.
    ``layer`` -- the layer of fluorescence to detect foci in
    ``dilated_labels`` -- ``fov.labels`` expanded to capture additional foci potentially just outside a given cell.
    """

    fluor_layer_data = fluor_layers_data[layer.index]

    if fluor_layer_data is None:
        raise Exception("attempting to detect foci in cell on a non-fluorescence layer")

    if config.detection_threshold_scope == "cell":
        detection_threshold = get_detection_threshold(
            cell.fov,
            fluor_layer_data.fluor_final,
            cell.fov.labels,
            config,
            cell=cell,
        )
    else:
        detection_threshold = fluor_layer_data.fov_detection_threshold
        if detection_threshold is None:
            raise ValueError("FOV detection threshold was not computed for this layer")

    crop = cell.map.bounding_box.crop

    cell_mask = crop(dilated_labels) == cell.label
    fluor_crop = crop(fluor_layer_data.fluor_final)
    masked_fluor = fluor_crop * cell_mask.astype(np.float32)

    blobs = feature.blob_log(
        masked_fluor,
        min_sigma=config.min_sigma,
        max_sigma=config.max_sigma,
        num_sigma=config.num_sigma,
        threshold=detection_threshold,
        overlap=config.overlap,
    )

    num_foci = len(blobs)

    cell_layer = CellLayer(
        cell,
        layer,
        SimpleNamespace(
            num_foci=num_foci,
            detection_threshold=detection_threshold,
            detection_threshold_method=config.detection_threshold_method,
            detection_threshold_scope=config.detection_threshold_scope,
            detection_threshold_formula=f"{str(config.absolute_detection_threshold)}"
            if config.detection_threshold_method == "absolute"
            else "Yen"
            if config.detection_threshold_method == "yen"
            else f"median + {str(config.IQR_multiple)} · IQR",
        ),
    )

    foci = []

    for i, blob in enumerate(blobs):
        coordinates = blob[:2]
        radius = blob[2]  # foci coordinate and radius

        circle_mask = create_circle_mask(
            masked_fluor.shape,
            center=coordinates,
            radius=2 * radius,
        )
        if config.focus_shape_type == "intensity_island":
            focus_mask = create_intensity_island_mask(
                fluor_crop,
                circle_mask,
                config.intensity_island_min_intensity_quantile,
            )
        else:
            focus_mask = circle_mask & (masked_fluor != 0)

        masked_focus = np.where(focus_mask, fluor_crop, 0)
        focus_area = np.count_nonzero(focus_mask)
        focus_tot_intensity = np.sum(masked_focus)
        focus_max_intensity = np.max(masked_focus)

        cell_point = locate(cell.map, coordinates)

        foci.append(
            Focus(
                cell_layer,
                i,
                cell_point,
                SimpleNamespace(
                    dim_0_coordinate=coordinates[0],
                    dim_1_coordinate=coordinates[1],
                    radius=radius,
                    area=focus_area,
                    tot_intensity=focus_tot_intensity,
                    max_intensity=focus_max_intensity,
                    rle_height=focus_mask.shape[0],
                    rle_width=focus_mask.shape[1],
                    rle="-".join(map(str, encode_rle(focus_mask))),
                ),
            )
        )

    if stepwise_figure_dest is not None:
        plot_detected_foci(
            cell,
            layer,
            fluor_layer_data,
            foci,
            stepwise_figure_dest,
            detection_threshold=detection_threshold,
            config=config,
        )

    return cell_layer, foci
