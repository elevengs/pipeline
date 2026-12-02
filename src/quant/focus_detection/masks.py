import numpy as np
from skimage import measure


def create_circle_mask(shape, center, radius):

    grids = np.ogrid[: shape[0], : shape[1]]
    dist_from_center = np.sqrt(
        (grids[0] - center[0]) ** 2 + (grids[1] - center[1]) ** 2
    )
    mask = dist_from_center <= radius
    return mask


def create_intensity_island_mask(
    fluor: np.ndarray,
    circle_mask: np.ndarray,
    min_intensity_quantile: float,
) -> np.ndarray:
    """Select the 8-connected island with greatest overlap with the circle.
    """
    valid_pixels = np.isfinite(fluor)
    circle_pixels = circle_mask & valid_pixels
    if not np.any(circle_pixels):
        return np.zeros(fluor.shape, dtype=bool)

    min_intensity = np.quantile(fluor[circle_pixels], min_intensity_quantile)
    labels = measure.label(valid_pixels & (fluor >= min_intensity), connectivity=2)
    overlaps = np.bincount(labels[circle_pixels])
    overlaps[0] = 0  # background label
    if not np.any(overlaps):
        return np.zeros(fluor.shape, dtype=bool)
    return labels == np.argmax(overlaps)
