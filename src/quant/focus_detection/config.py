from argparse import Namespace, ArgumentParser
from dataclasses import dataclass, fields, replace


@dataclass(frozen=True, slots=True)
class FocusDetectionConfig:
    """Parameters controlling fluorescence preprocessing and focus detection."""

    detection_threshold_method: str
    absolute_detection_threshold: float
    IQR_multiple: float
    min_sigma: float
    max_sigma: float
    num_sigma: float
    overlap: float
    expand_by: int
    bg_sub_radius: float
    denoise_radius: float
    denoise_amount: float
    gaussian_sigma: float
    plot_crop_margin: int
    detection_threshold_scope: str
    focus_shape_type: str
    intensity_island_min_intensity_quantile: float

    def __post_init__(self):
        if self.detection_threshold_scope not in ("cell", "fov"):
            raise ValueError(
                f"unsupported detection threshold scope {self.detection_threshold_scope}"
            )
        if self.focus_shape_type not in ("circle", "intensity_island"):
            raise ValueError(f"unsupported focus shape type {self.focus_shape_type}")
        if not 0.0 <= self.intensity_island_min_intensity_quantile <= 1.0:
            raise ValueError(
                "intensity_island_min_intensity_quantile must be between 0 and 1"
            )

    def with_additional_config(
        self, additional_config: Namespace | None
    ) -> "FocusDetectionConfig":
        if additional_config is None:
            return self

        overrides = vars(additional_config)
        valid_fields = {field.name for field in fields(self)}
        unknown_fields = set(overrides) - valid_fields
        if unknown_fields:
            raise ValueError(
                "unsupported focus detection config option(s): "
                + ", ".join(sorted(unknown_fields))
            )
        return replace(self, **overrides)

    @classmethod
    def from_args(cls, args: Namespace) -> "FocusDetectionConfig":
        threshold_method = args.detection_threshold_method
        if threshold_method not in ("absolute", "IQR_multiple", "yen"):
            raise ValueError(
                f"unsupported detection threshold method {threshold_method}"
            )

        return cls(
            detection_threshold_method=threshold_method,
            detection_threshold_scope=args.detection_threshold_scope,
            absolute_detection_threshold=args.absolute_detection_threshold,
            IQR_multiple=args.IQR_multiple,
            min_sigma=args.detect_min_sigma,
            max_sigma=args.detect_max_sigma,
            num_sigma=args.detect_num_sigma,
            overlap=args.overlap,
            expand_by=args.expand_by,
            bg_sub_radius=args.bg_sub_radius,
            denoise_radius=args.denoise_radius,
            denoise_amount=args.denoise_amount,
            gaussian_sigma=args.gaussian_sigma,
            plot_crop_margin=args.plot_crop_margin,
            focus_shape_type=args.focus_shape_type,
            intensity_island_min_intensity_quantile=args.intensity_island_min_intensity_quantile,
        )


DEFAULT_DETECTION_CONFIG = FocusDetectionConfig(
    detection_threshold_method="IQR_multiple",
    detection_threshold_scope="fov",
    absolute_detection_threshold=1.0,
    IQR_multiple=2.0,
    min_sigma=2.0,
    max_sigma=3.8,
    num_sigma=20,
    overlap=0.75,
    expand_by=2,
    bg_sub_radius=1.5,
    denoise_radius=2.0,
    denoise_amount=6.0,
    gaussian_sigma=1.2,
    plot_crop_margin=3,
    focus_shape_type="intensity_island",
    intensity_island_min_intensity_quantile=0.5,
)


def add_detection_config_args(parser: ArgumentParser):
    parser.add_argument(
        "--focus-shape-type",
        choices=("circle", "intensity_island"),
        default=DEFAULT_DETECTION_CONFIG.focus_shape_type,
        help=(
            "The shape of foci - either the circle "
            "returned by LoG detection, or the island of pixels "
            "with an intensity greater than or equal to the quantile specified "
            "by --intensity-island-min-intensity-quantile of pixels inside the "
            f"circle. default: {DEFAULT_DETECTION_CONFIG.focus_shape_type}."
        ),
    )
    parser.add_argument(
        "--intensity-island-min-intensity-quantile",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.intensity_island_min_intensity_quantile,
        help=(
            "Quantile of finite pixel intensities inside both the detected "
            "circle and the cell's analysis region used as "
            "the minimum intensity for an intensity island. Must be between "
            "0 and 1 inclusive (0.25 is the 25th percentile); "
            f"default: {DEFAULT_DETECTION_CONFIG.intensity_island_min_intensity_quantile}."
        ),
    )
    parser.add_argument(
        "--detection-threshold-method",
        type=str,
        default=DEFAULT_DETECTION_CONFIG.detection_threshold_method,
        help=f"Method for the focus detection intensity threshold: 'absolute' uses --absolute-detection-threshold, 'IQR_multiple' uses the median plus a multiple of the interquartile range, and 'yen' uses Yen's method. IQR and Yen use pixels selected by --detection-threshold-scope; default: {DEFAULT_DETECTION_CONFIG.detection_threshold_method}.",
    )
    parser.add_argument(
        "--detection-threshold-scope",
        choices=("cell", "fov"),
        default=DEFAULT_DETECTION_CONFIG.detection_threshold_scope,
        help=(
            "Pixels used for Yen and IQR thresholds: 'cell' uses only the current "
            "cell; 'fov' uses foreground pixels from all cells and computes the "
            "threshold once per fluorescence layer per FOV. Does not affect "
            f"absolute thresholds; default: {DEFAULT_DETECTION_CONFIG.detection_threshold_scope}."
        ),
    )
    parser.add_argument(
        "--absolute-detection-threshold",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.absolute_detection_threshold,
        help=f"What absolute intensity value a putative focus must surpass in order to be detected; default: {str(DEFAULT_DETECTION_CONFIG.absolute_detection_threshold)}.",
    )
    parser.add_argument(
        "--IQR-multiple",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.IQR_multiple,
        help=f"Multiple of the IQR above the median fluorescence intensity within the selected detection threshold scope which a focus must surpass to qualify for detection. Decrease this to detect dimmer foci; default: {str(DEFAULT_DETECTION_CONFIG.IQR_multiple)}.",
    )
    parser.add_argument(
        "--detect-min-sigma",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.min_sigma,
        help=f"Minimum Gaussian blur kernel standard deviation used for Laplacian of Gaussian foci detection. Decrease this to detect smaller foci; default: {str(DEFAULT_DETECTION_CONFIG.min_sigma)}",
    )
    parser.add_argument(
        "--detect-max-sigma",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.max_sigma,
        help=f"Maximum Gaussian blur kernel standard deviation used for Laplacian of Gaussian foci detection. Increase this to detect larger foci; default: {str(DEFAULT_DETECTION_CONFIG.max_sigma)}.",
    )

    parser.add_argument(
        "--detect-num-sigma",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.num_sigma,
        help=f"Number of Gaussian blur kernel standard deviations used for Laplacian of Gaussian foci detection. Increase this to differentiate foci more precisely as to their size; default: {str(DEFAULT_DETECTION_CONFIG.num_sigma)}.",
    )

    parser.add_argument(
        "--overlap",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.overlap,
        help=f"Maximum percent overlap between two foci before the smaller is discarded; default: {str(DEFAULT_DETECTION_CONFIG.overlap)}.",
    )
    parser.add_argument(
        "--expand-by",
        type=int,
        default=DEFAULT_DETECTION_CONFIG.expand_by,
        help=f"Distance (in pixels) to expand each cell label in every direction by for the purpose of assigning foci to it. Increase this to detect foci further outside the edge of a cell label; default: {str(DEFAULT_DETECTION_CONFIG.expand_by)}",
    )
    parser.add_argument(
        "--plot-crop-margin",
        type=int,
        help=f"Margin (in pixels) to show around the cell contour for the stepwise plots; default: {str(DEFAULT_DETECTION_CONFIG.plot_crop_margin)}.",
        default=DEFAULT_DETECTION_CONFIG.plot_crop_margin,
    )
    parser.add_argument(
        "--bg-sub-radius",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.bg_sub_radius,
        help=f"Width (in pixels) of the kernel for background subtraction. Increase this to take into account further out pixels in assigning the background intensity for a given pixel; default: {str(DEFAULT_DETECTION_CONFIG.bg_sub_radius)}",
    )
    parser.add_argument(
        "--denoise-radius",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.denoise_radius,
        help=f"Width (in pixels) of the kernel for denoising. Increase this to smooth features on a larger scale in the denoising stage; default: {str(DEFAULT_DETECTION_CONFIG.denoise_radius)}.",
    )
    parser.add_argument(
        "--denoise-amount",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.denoise_amount,
        help=f"Magnitude of the denoise operation. Increase this to smooth noise features to a greater extent; default: {str(DEFAULT_DETECTION_CONFIG.denoise_amount)}.",
    )
    parser.add_argument(
        "--gaussian-sigma",
        type=float,
        default=DEFAULT_DETECTION_CONFIG.gaussian_sigma,
        help=f"Standard deviation of the Gaussian blur kernel. Increase this to blur together features that are farther apart; default: {str(DEFAULT_DETECTION_CONFIG.gaussian_sigma)}.",
    )
