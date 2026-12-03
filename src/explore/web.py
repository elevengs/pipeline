from functools import lru_cache
from threading import RLock
import random
from uuid import uuid4

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate
from flask import abort, send_file

from .data import CELL_ID, CHANNEL
from .plots import empty_figure, fov_figure, representative_figure
from .population import Population, find_groups


def create_app(final_dir, root, out, config, n_strata=None):
    groups = find_groups(final_dir)
    lock = RLock()
    images = {}

    @lru_cache(maxsize=2)
    def load_population(group):
        return Population(groups[group], root, out, config, n_strata)

    def population(group):
        if group not in groups:
            raise PreventUpdate
        with lock:
            return load_population(group)

    app = Dash(__name__, title="Cell explorer")
    blank = empty_figure("Choose a group, channel, and bin")

    def graph(name):
        return dcc.Loading(
            dcc.Graph(
                id=name,
                figure=blank,
                config={"scrollZoom": True, "displaylogo": False},
                style={"height": "65vh"},
            )
        )

    app.layout = html.Main(
        [
            html.H1("Cell explorer"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Group"),
                            dcc.Dropdown(
                                list(groups),
                                next(iter(groups)),
                                id="group",
                                clearable=False,
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Fluorescence channel"),
                            dcc.Dropdown(id="channel", clearable=False),
                        ]
                    ),
                    html.Div(
                        [
                            html.Label("Length bin"),
                            dcc.Dropdown(id="bin", clearable=False),
                        ]
                    ),
                ],
                className="controls",
            ),
            dcc.Loading(html.Div(id="group-error", role="alert")),
            html.Div(id="bin-error", role="alert"),
            html.Div(
                [
                    dcc.Dropdown(id="cell", placeholder="Choose a cell by ID"),
                    html.Button("Random cell", id="random"),
                ],
                className="cell-picker",
            ),
            html.Label("Foci coloring"),
            dcc.RadioItems(
                options=[
                    {"label": "KDE density", "value": "kde"},
                    {"label": "Cell / mirror colors", "value": "emphasis"},
                ],
                value="kde",
                id="coloring",
                inline=True,
            ),
            dcc.Store(id="selection"),
            html.Div(id="selection-message", className="selection"),
            dcc.Tabs(
                id="view",
                value="plot",
                children=[
                    dcc.Tab(label="Plot View", value="plot"),
                    dcc.Tab(label="Cell View", value="cell"),
                    dcc.Tab(label="FOV View", value="fov"),
                ],
            ),
            html.Div(
                [
                    html.P(
                        "Hover a focus for its cell and focus IDs. Click it to inspect the cell."
                    ),
                    graph("rep"),
                ],
                id="plot-panel",
            ),
            html.Div(
                [
                    dcc.Loading(html.Div(id="cell-details")),
                    graph("cell-map"),
                    dcc.Loading(html.Div(id="stepwise")),
                ],
                id="cell-panel",
                style={"display": "none"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(
                                [
                                    html.Label("Field of view"),
                                    dcc.Dropdown(id="fov", clearable=False),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Image layer"),
                                    dcc.Dropdown(id="image-layer", clearable=False),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Contrast percentiles"),
                                    dcc.RangeSlider(
                                        min=0,
                                        max=100,
                                        step=0.1,
                                        value=[1, 99.5],
                                        id="contrast",
                                        allowCross=False,
                                        tooltip={"placement": "bottom"},
                                    ),
                                ]
                            ),
                        ],
                        className="controls",
                    ),
                    dcc.Checklist(
                        [{"label": "Cell outlines", "value": "outlines"}],
                        ["outlines"],
                        id="outlines",
                    ),
                    html.Button(
                        "Zoom to selected cell",
                        id="zoom-to-cell",
                        disabled=True,
                        n_clicks=0,
                    ),
                    html.P(
                        "Drag to pan, scroll to zoom, or double-click to reset. Click a cell to inspect it."
                    ),
                    graph("fov-image"),
                ],
                id="fov-panel",
                style={"display": "none"},
            ),
        ]
    )

    @app.server.get("/stepwise/<token>")
    def stepwise_image(token):
        with lock:
            path = images.get(token)
        if path is None or not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/png")

    @app.callback(
        Output("channel", "options"),
        Output("channel", "value"),
        Output("group-error", "children"),
        Input("group", "value"),
    )
    def channels(group):
        try:
            choices = population(group).channels
            return choices, choices[0] if choices else None, ""
        except Exception as exc:
            return [], None, f"Could not load group: {exc}"

    @app.callback(
        Output("bin", "options"),
        Output("bin", "value"),
        Output("bin-error", "children"),
        Input("group", "value"),
        Input("channel", "value"),
    )
    def bins(group, channel):
        if not channel:
            return [], None, ""
        try:
            pop = population(group)
            with pop.lock:
                options = [
                    {"label": f"Bin {i + 1}: {len(records)} cells", "value": i}
                    for i, records in enumerate(pop.bins(channel))
                ]
            return options, 0 if options else None, ""
        except Exception as exc:
            return [], None, f"Could not load bins: {exc}"

    @app.callback(
        Output("cell", "options"),
        Output("cell", "value"),
        Input("group", "value"),
        Input("channel", "value"),
        Input("bin", "value"),
    )
    def cells(group, channel, bin_index):
        if not channel or bin_index is None:
            return [], None
        pop = population(group)
        with pop.lock:
            return [
                {"label": f"{r.id} · {r.length_um:.3f} µm", "value": r.id}
                for r in pop.bins(channel)[bin_index]
            ], None

    @app.callback(
        Output("selection", "data"),
        Output("selection-message", "children"),
        Output("view", "value"),
        Input("group", "value"),
        Input("channel", "value"),
        Input("bin", "value"),
        Input("cell", "value"),
        Input("random", "n_clicks"),
        Input("rep", "clickData"),
        Input("fov-image", "clickData"),
        State("fov", "value"),
        State("selection", "data"),
        prevent_initial_call=True,
    )
    def select(
        group,
        channel,
        bin_index,
        cell_id,
        clicks,
        rep_click,
        fov_click,
        fov_id,
        previous,
    ):
        trigger = ctx.triggered_id
        if trigger in {"group", "channel", "bin"}:
            return None, "Select a cell or focus to inspect it.", no_update
        if not channel or bin_index is None:
            raise PreventUpdate
        pop = population(group)
        signs, focus = [1, 1], None
        with pop.lock:
            if trigger == "random":
                records = pop.bins(channel)[bin_index]
                candidates = [
                    r for r in records if not previous or r.id != previous["id"]
                ]
                if not records:
                    raise PreventUpdate
                cell_id = random.choice(candidates or records).id
            elif trigger == "rep":
                point = (rep_click or {}).get("points", [{}])[0]
                custom = point.get("customdata")
                if not custom:
                    raise PreventUpdate
                cell_id, focus, *signs = custom
            elif trigger == "fov-image":
                point = (fov_click or {}).get("points", [{}])[0]
                if fov_id not in pop.fovs or "x" not in point or "y" not in point:
                    raise PreventUpdate
                labels = pop.fovs[fov_id].labels
                row, column = int(round(point["y"])), int(round(point["x"]))
                if not (0 <= row < labels.shape[0] and 0 <= column < labels.shape[1]):
                    raise PreventUpdate
                cell_id = f"{fov_id}_{int(labels[row, column])}"
                if cell_id not in pop.cells:
                    return no_update, "No finalized cell at this location.", no_update
            if cell_id not in pop.cells:
                raise PreventUpdate
            selected_bin = pop.cell_bin(channel, cell_id)
        selection = {
            "group": group,
            "channel": channel,
            "id": cell_id,
            "signs": signs,
            "focus": focus,
            "bin": selected_bin,
            "revision": uuid4().hex,
        }
        message = f"Selected cell: {cell_id}"
        if focus:
            message += f" · Focus: {focus}"
        if selected_bin is not None:
            message += f" · Bin {selected_bin + 1}"
        return selection, message, "cell"

    @app.callback(
        Output("plot-panel", "style"),
        Output("cell-panel", "style"),
        Output("fov-panel", "style"),
        Input("view", "value"),
    )
    def show_view(view):
        return tuple(
            {} if view == name else {"display": "none"}
            for name in ("plot", "cell", "fov")
        )

    @app.callback(
        Output("rep", "figure"),
        Input("group", "value"),
        Input("channel", "value"),
        Input("bin", "value"),
        Input("selection", "data"),
        Input("view", "value"),
        Input("coloring", "value"),
    )
    def rep_plot(group, channel, bin_index, selection, view, coloring):
        if view != "plot":
            raise PreventUpdate
        if not channel or bin_index is None:
            return blank
        try:
            pop = population(group)
            with pop.lock:
                return representative_figure(
                    pop, channel, bin_index, selection, coloring=coloring
                )
        except Exception as exc:
            return empty_figure(f"Could not draw representative plot: {exc}")

    @app.callback(
        Output("cell-details", "children"),
        Output("cell-map", "figure"),
        Input("selection", "data"),
        Input("view", "value"),
        Input("coloring", "value"),
    )
    def cell_details(selection, view, coloring):
        if view != "cell":
            raise PreventUpdate
        if not selection:
            return "Select a cell from a plot, list, or field of view.", empty_figure(
                "No cell selected"
            )
        pop = population(selection["group"])
        with pop.lock:
            cell = pop.cells[selection["id"]]
            mpp = cell.fov.image_dimensions.microns_per_pixel
            rows = [
                ("Cell ID", cell.id),
                ("Source", str(cell.fov.source_path.relative_to(root))),
                ("Label", cell.label),
                ("Midline length (µm)", f"{cell.props.midline_length * mpp:.4f}"),
            ]
            for key, label in [
                ("area", "Area (µm²)"),
                ("axis_major_length", "Major axis (µm)"),
                ("axis_minor_length", "Minor axis (µm)"),
            ]:
                rows.append((label, f"{getattr(cell.props, key):.4f}"))
            layers = pop.layers_df.loc[
                (pop.layers_df[CELL_ID] == cell.id)
                & (pop.layers_df[CHANNEL] == selection["channel"])
            ]
            if not layers.empty:
                rows.append(
                    ("Foci", int(layers.iloc[0]["CELL_LAYER::PROPS::NUM_FOCI"]))
                )
            details = html.Table(
                [html.Tbody([html.Tr([html.Th(k), html.Td(v)]) for k, v in rows])]
            )
            try:
                figure = (
                    representative_figure(
                        pop,
                        selection["channel"],
                        selection["bin"],
                        selection,
                        cell_view=True,
                        coloring=coloring,
                    )
                    if selection["bin"] is not None
                    else empty_figure("No saved layer for this channel")
                )
            except Exception as exc:
                figure = empty_figure(f"Could not transform cell map: {exc}")
            return details, figure

    @app.callback(
        Output("stepwise", "children"),
        Input("selection", "data"),
        Input("view", "value"),
    )
    def stepwise(selection, view):
        if view != "cell":
            raise PreventUpdate
        if not selection:
            return ""
        try:
            pop = population(selection["group"])
            with pop.lock:
                path = pop.stepwise(selection["channel"], selection["id"]).resolve()
            with lock:
                token = next((k for k, v in images.items() if v == path), None)
                if token is None:
                    token = uuid4().hex
                    images[token] = path
            url = f"/stepwise/{token}"
            return html.Div(
                [
                    html.A("Open full-size stepwise figure", href=url, target="_blank"),
                    html.Img(
                        src=url,
                        alt=f"Stepwise figure for {selection['id']}",
                        style={"width": "100%"},
                    ),
                ]
            )
        except Exception as exc:
            return html.P(f"Could not load stepwise figure: {exc}", role="alert")

    @app.callback(
        Output("fov", "options"),
        Output("fov", "value"),
        Output("zoom-to-cell", "disabled"),
        Input("group", "value"),
        Input("channel", "value"),
        Input("selection", "data"),
        Input("zoom-to-cell", "n_clicks"),
        State("fov", "value"),
    )
    def fovs(group, channel, selection, zoom_clicks, current):
        if not channel:
            return [], None, True
        pop = population(group)
        options = [
            {"label": str(fov.source_path.relative_to(root)), "value": fov_id}
            for fov_id, fov in pop.fovs.items()
        ]
        has_selection = bool(selection and selection["group"] == group)
        if has_selection:
            current = pop.cells[selection["id"]].fov.id
        return (
            options,
            current if current in pop.fovs else options[0]["value"],
            not has_selection,
        )

    @app.callback(
        Output("image-layer", "options"),
        Output("image-layer", "value"),
        Input("group", "value"),
        Input("fov", "value"),
        State("image-layer", "value"),
    )
    def image_layers(group, fov_id, current):
        if fov_id is None:
            return [], None
        pop = population(group)
        if fov_id not in pop.fovs:
            return [], None
        layers = pop.fovs[fov_id].layers
        options = [{"label": layer.name, "value": layer.index} for layer in layers]
        return options, current if current in [
            layer.index for layer in layers
        ] else layers[0].index

    @app.callback(
        Output("fov-image", "figure"),
        Input("group", "value"),
        Input("fov", "value"),
        Input("image-layer", "value"),
        Input("contrast", "value"),
        Input("outlines", "value"),
        Input("selection", "data"),
        Input("view", "value"),
        Input("zoom-to-cell", "n_clicks"),
    )
    def field_of_view(
        group, fov_id, layer_index, contrast, outlines, selection, view, zoom_clicks
    ):
        if view != "fov":
            raise PreventUpdate
        if fov_id is None or layer_index is None:
            return empty_figure("Choose a field of view and image layer")
        try:
            pop = population(group)
            with pop.lock:
                return fov_figure(
                    pop,
                    fov_id,
                    layer_index,
                    contrast,
                    bool(outlines),
                    selection["id"] if selection else None,
                    f"{selection.get('revision', selection['id'])}:{zoom_clicks}"
                    if selection
                    else None,
                )
        except Exception as exc:
            return empty_figure(f"Could not load field of view: {exc}")

    return app
