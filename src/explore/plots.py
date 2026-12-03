import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
from skimage.segmentation import find_boundaries

from .data import CELL_ID, CHANNEL


def empty_figure(message):
    figure = go.Figure()
    figure.add_annotation(text=message, showarrow=False)
    figure.update_layout(
        template="plotly_white", xaxis_visible=False, yaxis_visible=False
    )
    return figure


def map_points(cell_map):
    boundary = cell_map.boundary_by_arc_length(np.linspace(0, cell_map.perimeter, 300))
    midline = cell_map.midline_by_arc_length(
        np.linspace(-cell_map.midline_length / 2, cell_map.midline_length / 2, 200)
    )
    poles = cell_map.boundary_by_arc_length([p.arc_length for p in cell_map.true_poles])
    return boundary, midline, poles


def add_map(figure, cell_map, name, color, transform=None):
    for index, (points, part) in enumerate(
        zip(map_points(cell_map), ("outline", "midline", "poles"))
    ):
        if transform is not None:
            points = transform(points)
        figure.add_trace(
            go.Scatter(
                x=points[:, 1],
                y=points[:, 0],
                mode="markers" if part == "poles" else "lines",
                name=name,
                legendgroup=name,
                showlegend=index == 0,
                line={
                    "color": color,
                    "width": 2,
                    "dash": "dot" if part == "midline" else "solid",
                },
                marker={"color": color, "size": 7},
                hoverinfo="skip",
            )
        )


def focus_points(population, channel, transforms, symmetrize):
    rows = population.foci.loc[
        (population.foci[CHANNEL] == channel)
        & population.foci[CELL_ID].isin(transforms)
    ]
    vectors = rows[
        [f"FOCUS::VECTOR_FROM_CENTROID_COORD_{i}_UM" for i in (0, 1)]
    ].to_numpy()
    valid = np.isfinite(vectors).all(axis=1)
    rows, vectors = rows.loc[valid], vectors[valid]
    points = np.asarray(
        [
            transforms[cell_id] @ vector
            for cell_id, vector in zip(rows[CELL_ID], vectors)
        ]
    ).reshape(-1, 2)
    signs = [(1, 1)]
    for axis, sign in (("x", (-1, 1)), ("y", (1, -1))):
        if axis in symmetrize:
            signs += [(a * sign[0], b * sign[1]) for a, b in signs.copy()]
    custom = [
        [cell_id, str(focus_id), *sign]
        for sign in signs
        for cell_id, focus_id in zip(rows[CELL_ID], rows["FOCUS::ID"])
    ]
    return np.concatenate([points * sign for sign in signs]), custom


def representative_figure(population, channel, bin_index, selection=None):
    rep_map, transforms = population.representative(channel, bin_index)
    config = population.plot_config(channel)
    points, custom = focus_points(
        population, channel, transforms, config.rep_foci_symmetrize
    )
    figure = go.Figure()
    if len(points):
        try:
            density = gaussian_kde(points.T)(points.T)
        except (ValueError, np.linalg.LinAlgError):
            density = np.ones(len(points))
        order = np.argsort(density)
        figure.add_trace(
            go.Scattergl(
                x=points[order, 1],
                y=points[order, 0],
                mode="markers",
                customdata=[custom[i] for i in order],
                name="Foci",
                marker={
                    "size": 5,
                    "color": density[order],
                    "colorscale": "Plasma",
                    "cmin": config.rep_foci_colorbar_min,
                    "cmax": config.rep_foci_colorbar_max,
                    "showscale": True,
                    "colorbar": {"title": "Density"},
                },
                hovertemplate="Cell %{customdata[0]}<br>Focus %{customdata[1]}<extra></extra>",
            )
        )
    add_map(figure, rep_map, "Representative cell", "#333333")
    if selection and selection["id"] in transforms:
        cell = population.cells[selection["id"]]
        signs = np.asarray(selection.get("signs", [1, 1]))
        matrix = transforms[cell.id]

        def transform(points):
            vectors = (
                points - cell.map.centroid
            ) * cell.fov.image_dimensions.microns_per_pixel
            return (vectors @ matrix.T) * signs

        add_map(figure, cell.map, "Selected cell", "#009b83", transform)
        selected = [
            i
            for i, row in enumerate(custom)
            if row[0] == cell.id and row[2:] == signs.tolist()
        ]
        if selected:
            figure.add_trace(
                go.Scatter(
                    x=points[selected, 1],
                    y=points[selected, 0],
                    mode="markers",
                    customdata=[custom[i] for i in selected],
                    name="Selected cell foci",
                    marker={
                        "size": 10,
                        "color": "#009b83",
                        "symbol": "circle-open",
                        "line": {"width": 2},
                    },
                    hovertemplate="Cell %{customdata[0]}<br>Focus %{customdata[1]}<extra></extra>",
                )
            )
    records = population.all_bins(channel)[bin_index]
    figure.update_layout(
        template="plotly_white",
        title=f"Bin {bin_index + 1} · {len(records)} cells · "
        f"{records[0].length_um:.3f}–{records[-1].length_um:.3f} µm",
        xaxis_title="µm",
        yaxis_title="µm",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        uirevision=f"{channel}:{bin_index}",
        clickmode="event",
        legend={"orientation": "h", "y": -0.2},
        margin={"l": 45, "r": 25, "t": 60, "b": 60},
    )
    return figure


def fov_figure(population, fov_id, layer_index, contrast, outlines, selected_id=None):
    data = population.fov_image(fov_id, layer_index)
    low, high = np.percentile(data[np.isfinite(data)], contrast)
    gray = np.nan_to_num(
        np.clip((data.astype(float) - low) / max(high - low, 1e-12), 0, 1)
    )
    rgb = np.repeat((gray * 255).astype(np.uint8)[..., None], 3, axis=2)
    fov = population.fovs[fov_id]
    if outlines:
        labels = [
            cell.label for cell in population.cells.values() if cell.fov.id == fov_id
        ]
        visible = np.where(np.isin(fov.labels, labels), fov.labels, 0)
        rgb[find_boundaries(visible, mode="inner")] = [0, 210, 205]
    if (
        selected_id in population.cells
        and population.cells[selected_id].fov.id == fov_id
    ):
        mask = fov.labels == population.cells[selected_id].label
        rgb[find_boundaries(mask, mode="inner")] = [255, 210, 0]
    figure = px.imshow(rgb, binary_string=True)
    figure.update_layout(
        template="plotly_white",
        dragmode="pan",
        uirevision=fov_id,
        margin={"l": 40, "r": 15, "t": 30, "b": 40},
        xaxis_title="Column (px)",
        yaxis_title="Row (px)",
    )
    return figure
