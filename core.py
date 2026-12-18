"""A reusable analysis page: its own model, data, parameters, layout and callbacks.

Every component id is prefixed with the analysis slug, so several analyses can be
registered in one app without clashing.
"""
import base64
import json
import logging
from dataclasses import dataclass
from pathlib import Path
import threading
import time

import numpy as np
from dash import ALL, Input, Output, State, dcc, ctx, html, no_update
from refnx.analysis import CurveFitter, Objective, Transform
from refnx.dataset import ReflectDataset
from refnx.reflect import SLD, ReflectModel

import saving
from common import (BUTTON_STYLE, CARD_STYLE, INPUT_STYLE, LINK_STYLE, ROW_STYLE,
                    SAVE_LABELS, WHITE, DEFAULT_SAVE_DIR, collapsible, display_value, error_message,
                    pick_file, pick_folder)
from figures import reflectivity_figure, sld_figure

dash_logger = logging.getLogger("dash")

BOUNDS_MSG = "Fix ya bounds."
NOTHING_VARYING_MSG = "Pick one to vary or I won't do it."
CENTER = {"textAlign": "center"}
POPUP_ON = {"display": "flex", "position": "fixed", "top": 0, "left": 0,
            "width": "100vw", "height": "100vh", "backgroundColor": "rgba(0, 0, 0, 0.6)",
            "alignItems": "center", "justifyContent": "center", "zIndex": 9999}


@dataclass(frozen=True)
class LayerSpec:
    """Read-only description of one layer. Each Analysis builds its own refnx objects."""
    name: str
    sld: float
    thickness: float
    roughness: float
    thickness_bounds: tuple
    sld_bounds: tuple
    roughness_bounds: tuple
    default: tuple  # (thickness, sld, roughness) applied at start-up
    optional: bool = False  # True: only in the model if a loaded parameter file contains it
    fixed_params: tuple = ()

    @property
    def fully_fixed(self):
        return set(self.fixed_params) >= {"thickness", "sld", "roughness"}


def load_clean_dataset(path):
    """Read a reflectivity file and drop points that break the log transform."""
    raw = ReflectDataset(path)
    if raw.y_err is None:
        raise ValueError("file has no error column")

    x, y, e = (np.asarray(v, dtype=float) for v in (raw.x, raw.y, raw.y_err))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(e) & (y > 0) & (e > 0)
    if not keep.any():
        raise ValueError("no valid points (check column order)")

    payload = (x[keep], y[keep], e[keep])
    if raw.x_err is not None:
        payload += (np.asarray(raw.x_err, dtype=float)[keep],)
    return ReflectDataset(data=payload), int((~keep).sum())


def validate_inputs(values, lowers, uppers, varys):
    """Return an error message for the first problem found, or None."""
    for value, lower, upper, vary in zip(values, lowers, uppers, varys):
        if value is None:
            return "Missing value"
        if (lower is None) != (upper is None):
            return BOUNDS_MSG
        if lower is not None and not (
                float(lower) < float(upper) and float(lower) <= float(value) <= float(upper)):
            return BOUNDS_MSG
        if "vary" in (vary or []) and lower is None:
            return BOUNDS_MSG
    if not any("vary" in (v or []) for v in varys):
        return NOTHING_VARYING_MSG
    return None


def _stat(title, cid, text):
    return html.Div([html.H4(title), html.H2(text, id=cid)], style=CARD_STYLE)


META_KEYS = {"sample", "method", "stack_order", "chi_squared", "model"}


def file_order_of(parameters):
    """Order the file was saved in (fronting -> backing)."""
    return list(parameters.get("stack_order")
                or [k for k in parameters if k not in META_KEYS])


def file_is_reversed(file_order, model_order):
    """True if the layers shared by the file and the model are in opposite order."""
    common = [k for k in file_order if k in model_order]
    return len(common) >= 2 and common == [k for k in reversed(model_order) if k in common]


def reverse_roughness(parameters, file_order, model_order):
    """Reassign interface roughness for a file saved in the opposite orientation."""

    def rough_of(key):
        group = parameters.get(key)
        return group.get("roughness") if isinstance(group, dict) else None

    # Drop the file's roughness values; they are re-added on the correct layers below
    result = {k: ({n: v for n, v in g.items() if n != "roughness"}
                  if k in model_order and isinstance(g, dict) else g)
              for k, g in parameters.items()}

    for before, key in zip(model_order, model_order[1:]):
        if before in file_order:
            rough = rough_of(before)
        elif key in file_order and file_order.index(key) + 1 < len(file_order):
            # Outer interface: the neighbour is not in the file, so use the
            # file's interface between this layer and its next layer
            rough = rough_of(file_order[file_order.index(key) + 1])
        else:
            rough = None
        if rough is not None:
            result.setdefault(key, {})["roughness"] = rough
    return result


class Analysis:
    def __init__(self, slug, title, description, layers, save_dir=None, start_file=None,
                 fronting_sld=0.0, fronting_name="Air",
                 backing_sld=2.07, backing_name="Si",
                 backing_sld_bounds=None, backing_roughness=2.0,
                 backing_roughness_bounds=None, backing_vary=False,
                 backing_fixed_params=(), model_bounds=None,
                 tag=""):
        self.slug, self.title, self.description = slug, title, description
        self.tag = tag
        self.save_dir = Path(save_dir) if save_dir else DEFAULT_SAVE_DIR / slug
        self.dashboard_suffix = "_dash.html"

        # Structure is configurable depending on which analysis is chosen.
        self.layers = {}
        self._specs = list(layers)
        self.fronting = SLD(fronting_sld, name=fronting_name)
        stack = self.fronting
        for spec in layers:
            slab = SLD(spec.sld, name=spec.name)(spec.thickness, spec.roughness)
            slab.thick.setp(bounds=spec.thickness_bounds, vary="thickness" not in spec.fixed_params)
            slab.sld.real.setp(bounds=spec.sld_bounds, vary="sld" not in spec.fixed_params)
            slab.rough.setp(bounds=spec.roughness_bounds, vary="roughness" not in spec.fixed_params)
            self.layers[spec.name] = slab
            stack = stack | slab

        # Backing medium. In refnx a slab's roughness is its interface with the layer
        # before it, so this is the roughness of "last layer / substrate".
        self.backing_fixed_params = backing_fixed_params
        self.backing_editable = (
            (backing_sld_bounds is not None and "sld" not in backing_fixed_params)
            or (backing_roughness_bounds is not None and "roughness" not in backing_fixed_params)
        )
        self.backing = SLD(backing_sld, name=backing_name)(0, backing_roughness)
        if backing_sld_bounds is not None:
            self.backing.sld.real.setp(bounds=backing_sld_bounds, vary=backing_vary)
        if backing_roughness_bounds is not None:
            self.backing.rough.setp(bounds=backing_roughness_bounds, vary=backing_vary)
        self.structure = stack | self.backing

        # Data, model, objective
        self.transform = Transform("logY")
        self.file_path = None
        self.sample_name = None
        self.fronting_name = fronting_name
        self.backing_name = backing_name
        self.data = None
        self.objective = None
        self.active = set(self.layers)
        self.model = ReflectModel(self.structure, name=title,
                                  scale=0.98, bkg=1e-6, dq=5.0)
        for key, bounds in (model_bounds or {}).items():       # keys: scale, bkg, dq
            getattr(self.model, key).setp(bounds=bounds, vary=False)
        if start_file:
            self.set_data(str(start_file))

        # Parameters shown in the editor
        self.parameter_definitions = {}

        # for name, slab in self.layers.items():
        for spec in layers:
            slab = self.layers[spec.name]
            for key, label, p in (("thickness", "thickness", slab.thick),
                                  ("sld", "SLD", slab.sld.real),
                                  ("roughness", "roughness", slab.rough)):
                if key not in spec.fixed_params:
                    self.parameter_definitions[f"{spec.name} {label}"] = p
        if backing_sld_bounds is not None and "sld" not in backing_fixed_params:
            self.parameter_definitions[f"{backing_name} SLD"] = self.backing.sld.real
        if backing_roughness_bounds is not None and "roughness" not in backing_fixed_params:
            self.parameter_definitions[f"{backing_name} roughness"] = self.backing.rough

        self.parameter_definitions.update(
            {"Scale": self.model.scale, "Background": self.model.bkg, "dq": self.model.dq})

        self.siblings = []  # other tabs' Analysis objects, set by TabbedAnalysis
        self.signal_id = self.cid("chi-signal")  # TabbedAnalysis overrides this
        self.backing_key = backing_name.lower()
        self.fronting_key = fronting_name.lower()
        self.default_parameters = {
            s.name: dict(zip(("thickness", "sld", "roughness"), s.default)) for s in layers}
        self.default_parameters["model"] = {"scale": 1, "background": 1e-6, "dq": 5.0}
        self.backing_editable = backing_sld_bounds is not None
        if self.backing_editable:
            self.default_parameters[self.backing_key] = {
                "sld": backing_sld, "roughness": backing_roughness}
        self.hidden_layers = [s.name for s in layers if s.fully_fixed]
        self.cancel_event = threading.Event()
        self.apply_parameters(self.default_parameters)

    # ------------------------------------------------------------------ ids
    def cid(self, name):
        return f"{self.slug}-{name}"

    def pid(self, kind):
        """Pattern-matching id for all editor boxes of one kind."""
        return {"type": f"{self.slug}-{kind}", "name": ALL}

    def mid(self, kind, name):
        return {"type": f"{self.slug}-{kind}", "name": name}

    # ----------------------------------------------------------- parameters
    def stack_keys(self):
        """Parameter-group names in model order, fronting -> backing."""
        return [self.fronting_key,
                *[s.name for s in self._specs if s.name in self.active],
                self.backing_key]

    def parameter_map(self):
        pm = {self.fronting_key: {"sld": self.fronting.real}}
        for name, s in self.layers.items():
            if name in self.active:
                pm[name] = {"thickness": s.thick, "sld": s.sld.real, "roughness": s.rough}
        pm[self.backing_key] = {"sld": self.backing.sld.real, "roughness": self.backing.rough}
        pm["model"] = {"scale": self.model.scale, "background": self.model.bkg,
                       "dq": self.model.dq}
        return pm

    def apply_all_box(self, name):
        """'Apply to all tabs' checkbox. Always in the layout (callbacks read it),
        but hidden when the analysis is not part of a tabbed page."""
        return dcc.Checklist(
            id=self.cid(name),
            options=[{"label": " Apply to all", "value": "all"}],
            value=[], persistence=True, persistence_type="session",
            labelStyle=WHITE,
            style={} if self.siblings else {"display": "none"})

    def apply_parameters(self, parameters):
        """Apply values, bounds and vary settings from a dict (or loaded JSON).

        Returns True if the file was saved in the opposite orientation and its
        interface roughness values were reassigned.
        """
        for spec in self._specs:
            if spec.optional:
                if parameters.get(spec.name):
                    self.active.add(spec.name)
                else:
                    self.active.discard(spec.name)
        self._assemble()

        model_order = self.stack_keys()
        file_order = file_order_of(parameters)
        swapped = file_is_reversed(file_order, model_order)
        if swapped:
            parameters = reverse_roughness(parameters, file_order, model_order)

        for group, params in self.parameter_map().items():
            saved_group = parameters.get(group)
            if not saved_group:
                continue
            for key, parameter in params.items():
                saved = saved_group.get(key)
                if saved is None:
                    continue
                if isinstance(saved, (int, float)):
                    parameter.value = saved
                    continue
                if saved.get("value") is not None:
                    parameter.value = saved["value"]
                lower, upper = saved.get("lower_bound"), saved.get("upper_bound")
                parameter.bounds = (lower if lower is not None else -np.inf,
                                    upper if upper is not None else np.inf)
                parameter.vary = saved.get("vary", False)

        for spec in self._specs:
            slab = self.layers[spec.name]
            for key, p in (
                    ("thickness", slab.thick),
                    ("sld", slab.sld.real),
                    ("roughness", slab.rough)
            ):
                if key in spec.fixed_params:
                    p.vary = False

        for key, p in (("sld", self.backing.sld.real), ("roughness", self.backing.rough)):
            if key in self.backing_fixed_params:
                p.vary = False

        return swapped

    # ----------------------------------------------------------------- data
    def _assemble(self):
        """Build the structure from the active layers, in listed order."""
        stack = self.fronting
        for spec in self._specs:
            if spec.name in self.active:
                stack = stack | self.layers[spec.name]
        self.structure = stack | self.backing
        if hasattr(self, "model"):
            self.model.structure = self.structure

    def set_data(self, path):
        """Load a file and make it the active dataset. Returns the number of points dropped."""
        new_data, dropped = load_clean_dataset(path)

        # Build the objective first, so nothing changes if it fails
        self.objective = Objective(self.model, new_data, transform=self.transform)
        self.data = new_data
        self.file_path, self.sample_name = str(path), Path(path).stem
        return dropped

    @ property
    def file_stem(self):
        return Path(self.file_path).stem if self.file_path else self.slug

    @property
    def parameter_filename(self):
        """<sample>_<analysis>_fitted_parameters.json, built when saving."""
        sample = self.sample_name or "no_data"
        return f"{sample}_{self.slug}_FP.json"

    def chisqr(self):
        return None if self.objective is None else self.objective.chisqr()

    def chi_text(self):
        """Chi-square for display: no decimals once it reaches 1000 or more."""
        chi = self.chisqr()
        if chi is None:
            return "N/A"
        return f"{chi:.0f}"

    def set_from_editor(self, ids, values, lowers, uppers, varys):
        """Apply editor values, bounds and vary flags, matched by parameter name.
        Names this model doesn't have are skipped."""
        for item, value, lower, upper, vary in zip(ids, values, lowers, uppers, varys):
            p = self.parameter_definitions.get(item["name"])
            if p is None:
                continue
            if lower is not None and upper is not None:
                p.setp(bounds=(float(lower), float(upper)), vary="vary" in (vary or []))
            else:
                p.vary = False
            p.value = float(value)

    def fit(self):
        def stop(xk, convergence=None):
            return self.cancel_event.is_set()

        CurveFitter(self.objective).fit("differential_evolution", callback=stop)


    # -------------------------------------------------------------- figures
    def refl_fig(self, current=None):
        fig = reflectivity_figure(self.data, self.model)
        layout = (current or {}).get("layout", {})
        for axis in ("xaxis", "yaxis"):
            settings = layout.get(axis, {})
            # Only keep ranges the user set by zooming or panning
            if settings.get("autorange") is False and settings.get("range"):
                fig.update_layout(
                    {axis: {"range": settings["range"], "autorange": False}})
        return fig

    def sld_fig(self):
        return sld_figure(self.structure)

    # ----------------------------------------------------------- components
    def parameter_table(self, show_all=False):
        """Fitted layer table.

        Default view: the layers being fitted (editable ones), plus the backing
        medium if its parameters are editable. With show_all: the fronting medium,
        every layer (including fixed ones) and the backing medium.
        """

        def fmt(p):
            if p is None:  # not applicable for this medium
                return "—", "—"
            value = getattr(p, "value", p)
            err = getattr(p, "stderr", None)
            return f"{value:.4g}", "N/A" if err is None else f"{err:.4g}"

        def row(name, thick, sld, rough):
            cells = [html.Td(name)]
            for p in (thick, sld, rough):
                value, error = fmt(p)
                cells += [html.Td(value), html.Td(error)]
            return html.Tr(cells)

        rows = []
        if show_all:
            rows.append(row(f"{self.fronting_name} (fronting)", None, self.fronting.real, None))

        for name, slab in self.layers.items():
            if name not in self.active:
                continue
            fixed = name in self.hidden_layers
            if fixed and not show_all:
                continue
            label = f"{name} (fixed)" if fixed else name
            rows.append(row(label, slab.thick, slab.sld.real, slab.rough))

        if show_all or self.backing_editable:
            rows.append(row(f"{self.backing_name} (backing)", None,
                            self.backing.sld.real, self.backing.rough))

        header = ["Layer", "Thickness (Å)", "Error", "SLD (10⁻⁶ Å⁻²)", "Error",
                  "Roughness (Å)", "Error"]
        return html.Table(
            [html.Thead(html.Tr([html.Th(h) for h in header])), html.Tbody(rows)],
            style={"width": "100%", "borderCollapse": "collapse",
                   "textAlign": "center", "color": "#FFFFFF"})

    def editor(self):
        rows = []
        for name, p in self.parameter_definitions.items():
            b = p.bounds
            box = {"type": "number", "step": "any",
                   "style": {"width": "100px",
                             "color": "#000000",
                             "backgroundColor": "#FFFFFF"}}
            rows.append(html.Tr([
                html.Td(name, style=WHITE),
                html.Td(dcc.Input(id=self.mid("fit-value", name),
                                  value=display_value(p.value), debounce=True, **box)),
                html.Td(dcc.Input(id=self.mid("fit-lower", name),
                                  value=display_value(b.lb), **box)),
                html.Td(dcc.Input(id=self.mid("fit-upper", name),
                                  value=display_value(b.ub), **box)),
                html.Td(dcc.Checklist(id=self.mid("fit-vary", name),
                                      options=[{"label": "Vary", "value": "vary"}],
                                      value=["vary"] if p.vary else [], labelStyle=WHITE)),
            ]))
        header = html.Thead(html.Tr([
            html.Th(h, style=WHITE)
            for h in ("Parameter", "Value", "Lower bound", "Upper bound", "Fit?")]))
        return html.Table([header, html.Tbody(rows)],
                          style={"width": "100%", "borderCollapse": "collapse",
                                 "textAlign": "center"})

    def save_panel(self):
        I = self.cid
        return html.Div(
            style={"display": "flex", "flexDirection": "column", "gap": "10px"},
            children=[
                dcc.Checklist(
                    id=I("save-options"),
                    options=[{"label": f" {v}", "value": k} for k, v in SAVE_LABELS.items()],
                    value=list(SAVE_LABELS), style=WHITE,
                    labelStyle={"display": "block", "color": "#FFFFFF"}),
                html.Div(style=ROW_STYLE, children=[
                    html.Button("Select all / none", id=I("save-toggle-button"),
                                n_clicks=0, style=BUTTON_STYLE),
                    html.Button("Save selected", id=I("save-fit-button"),
                                n_clicks=0, style=BUTTON_STYLE)]),
                html.Div(style=ROW_STYLE, children=[
                    html.Span("Filename suffix:"),
                    dcc.Input(id=I("save-suffix"), type="text", value="",
                              placeholder="e.g. fit2", style=INPUT_STYLE)]),
                html.Div(style=ROW_STYLE, children=[
                    dcc.Input(id=I("save-dir"), type="text", value=str(self.save_dir),
                              debounce=True, style={**INPUT_STYLE, "flex": "1"}),
                    html.Button("Browse…", id=I("browse-button"),
                                n_clicks=0, style=BUTTON_STYLE)]),
                html.Div(id=I("save-status"), children="", style=WHITE),
            ])

    def layout(self, standalone=True):
        """Built on every visit, so the page always shows the current model state."""
        I = self.cid
        m = self.model

        left = html.Div(
            style={"position": "sticky", "top": "20px", "minWidth": 0},
            children=[
                html.Div(style=CARD_STYLE, children=[dcc.Graph(
                    id=I("reflectivity-graph"), figure=self.refl_fig(),
                    config={"displayModeBar": True}, style={"height": "40vh"})]),
                html.Div(style=CARD_STYLE, children=[dcc.Graph(
                    id=I("sld-graph"), figure=self.sld_fig(),
                    config={"displayModeBar": True}, style={"height": "40vh"})]),
            ])

        right = html.Div(style={"minWidth": 0}, children=[
            html.Div(
                style={"display": "grid", "gap": "15px",
                       "gridTemplateColumns": "repeat(4, minmax(0, 1fr))"},
                children=[
                    _stat("Chi-square", I("chi-square-value"), self.chi_text()),
                    _stat("Scale", I("scale-value"), f"{m.scale.value:.2f}"),
                    _stat("Background", I("bkg-value"), f"{m.bkg.value:.2e}"),
                    _stat("Resolution (dq)", I("dq-value"), f"{m.dq.value:.2f}"),
                ]),
            collapsible("Sample data", [
                html.Div(style=ROW_STYLE, children=[
                    html.Button("Import data file", id=I("import-data-button"),
                                n_clicks=0, style=BUTTON_STYLE),
                    self.apply_all_box("apply-all-data"),
                    html.Span(self.file_path or "No data file loaded",
                              id=I("data-file-label"))]),
                html.Div(id=I("data-status"), style={"marginTop": "10px"}),
            ], open=True),
            collapsible("Fitting parameter editor", [
                html.P("Edit parameter values, optimisation bounds "
                       "and select which parameters to vary."),
                self.editor(),
                html.Br(),
                html.Div(style=ROW_STYLE, children=[
                    html.Button("Run fit", id=I("fit-button"), n_clicks=0, style=BUTTON_STYLE),
                    self.apply_all_box("apply-all-fit"),
                    dcc.Upload(id=I("load-parameter-file"),
                               children=html.Button("Load parameter file", style=BUTTON_STYLE),
                               accept=".json", multiple=False)]),
                self.apply_all_box("apply-all-params"),
                html.Br(),
                html.Div(id=I("fit-status"), children="",
                         style={"marginTop": "15px", "color": "#FFFFFF"}),
            ]),
            html.Div(style=CARD_STYLE, children=[
                html.H2("Fitted layer parameters"),
                dcc.Checklist(
                    id = I("show-all-layers"),
                    options = [{"label": " Show hidden layers", "value": "all"}],
                    value = [], style = {"color": "#FFFFFF", "marginBottom": "10px"},
                    labelStyle = WHITE),
                html.Div(id=I("parameter-table-container"), children=self.parameter_table())]),
            collapsible("Save results", [self.save_panel()]),
        ])

        popup = html.Div(
            id=I("fit-popup"), style={"display": "none"},
            children=html.Div(
                [html.H2("Fit fit fitting..."),
                 html.Button("Cancel", id=I("cancel-fit"), n_clicks=0,
                             style=BUTTON_STYLE)],
                style={"backgroundColor": "#1E1E1E", "color": "#FFFFFF",
                       "padding": "30px 50px", "borderRadius": "10px",
                       "boxShadow": "0 4px 20px rgba(0,0,0,0.6)",
                       "textAlign": "center"}))

        # Header only when the page is shown on its own, not inside a tab
        header = [dcc.Link("← Home", href="/", style=LINK_STYLE),
                  html.H1("Neutron Reflectometry Analysis", style=CENTER)] if standalone else []

        return html.Div(children=[
            *header[:1],
            popup,
            *([dcc.Store(id=self.signal_id)] if standalone else []),
            *header[1:],
            html.H3(self.title, style=CENTER),
            html.P(f"Sample: {self.sample_name}", id=I("sample-title"), style=CENTER),
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr",
                            "gap": "20px", "alignItems": "start"},
                     children=[left, right]),
        ])

    def chi_label(self):
        """Chi-square for a tab label: whole number, or empty when there is no data."""
        chi = self.chisqr()
        if chi is None or not np.isfinite(chi):
            return ""
        return f"{chi:.0f}"
        # chi = self.chisqr()
        # return "no data" if chi is None else f"{chi:.0f}"

    # ------------------------------------------------------------ callbacks
    def _dash_outputs(self, duplicate):
        kw = {"allow_duplicate": True} if duplicate else {}
        I, P = self.cid, self.pid
        return [
            Output(I("reflectivity-graph"), "figure", **kw),
            Output(I("sld-graph"), "figure", **kw),
            Output(I("fit-status"), "children", **kw),
            Output(I("chi-square-value"), "children", **kw),
            Output(I("scale-value"), "children", **kw),
            Output(I("bkg-value"), "children", **kw),
            Output(I("dq-value"), "children", **kw),
            Output(I("parameter-table-container"), "children", **kw),
            Output(P("fit-value"), "value", **kw),
            Output(P("fit-lower"), "value", **kw),
            Output(P("fit-upper"), "value", **kw),
            Output(P("fit-vary"), "value", **kw),
        ]

    def _unchanged(self, status=no_update, extra=()):
        """Outputs that change only the status message (shown red when it is text)."""
        if isinstance(status, str):
            status = error_message(status)
        n = len(self.parameter_definitions)
        return (no_update, no_update, status, *([no_update] * 5),
                *([[no_update] * n] * 4), *extra)

    def _refresh(self, show_all=False, current=None):
        """Everything on the page that depends on the current model state."""
        params = list(self.parameter_definitions.values())
        m = self.model
        return (
            self.refl_fig(current), self.sld_fig(),
            self.chi_text(), f"{m.scale.value:.2f}",
            f"{m.bkg.value:.2e}", f"{m.dq.value:.2f}",
            self.parameter_table(show_all),
            [display_value(p.value) for p in params],
            [display_value(p.bounds.lb) for p in params],
            [display_value(p.bounds.ub) for p in params],
            [["vary"] if p.vary else [] for p in params],
        )



    def register(self, app):
        I, P = self.cid, self.pid

        @app.callback(Output(I("save-dir"), "value"),
                      Input(I("browse-button"), "n_clicks"),
                      State(I("save-dir"), "value"),
                      prevent_initial_call=True)
        def browse(n_clicks, current):
            if not n_clicks:
                return no_update
            return pick_folder(current) or no_update

        @app.callback(Output(I("cancel-fit"), "disabled"),
                      Input(I("cancel-fit"), "n_clicks"),
                      prevent_initial_call=True)
        def cancel_fit(n_clicks):
            self.cancel_event.set()
            return True          # greyed out until the fit stops

        @app.callback(Output(I("reflectivity-graph"), "figure", allow_duplicate=True),
                      Output(I("chi-square-value"), "children", allow_duplicate=True),
                      Output(I("sample-title"), "children"),
                      Output(I("data-file-label"), "children"),
                      Output(I("data-status"), "children"),
                      Input(I("import-data-button"), "n_clicks"),
                      State(I("apply-all-data"), "value"),
                      prevent_initial_call=True)
        def import_data(n_clicks, apply_all):
            if not n_clicks:
                return (no_update,) * 5
            chosen = pick_file(Path(self.file_path).parent if self.file_path else self.save_dir)
            if not chosen:
                return (no_update,) * 5
            try:
                targets = [self, *self.siblings] if apply_all else [self]
                for a in targets:
                    a.set_data(chosen)
                note = f" Applied to {len(targets)} tabs." if len(targets) > 1 else ""
                return (self.refl_fig(), self.chi_text(),
                        f"Sample: {self.sample_name}", chosen,
                        f"Loaded {Path(chosen).name} ({len(self.data.x)} points).{note}")
            # try:
            #     dropped = self.set_data(chosen)
            #     return (self.refl_fig(), self.chi_text(),
            #             f"Sample: {self.sample_name}", chosen,
            #             f"Loaded {Path(chosen).name} "
            #             f"({len(self.data.x)} points, {dropped} removed).")
            except Exception as error:
                dash_logger.exception("Data import failed")
                return *([no_update] * 4), error_message(f"Could not load file: {error}")

        @app.callback(Output(I("reflectivity-graph"), "figure", allow_duplicate=True),
                      Output(I("sld-graph"), "figure", allow_duplicate=True),
                      Output(I("chi-square-value"), "children", allow_duplicate=True),
                      Output(I("scale-value"), "children", allow_duplicate=True),
                      Output(I("bkg-value"), "children", allow_duplicate=True),
                      Output(I("dq-value"), "children", allow_duplicate=True),
                      Input(P("fit-value"), "value"),
                      State(P("fit-value"), "id"),
                      State(I("reflectivity-graph"), "figure"),
                      prevent_initial_call=True)
        def preview_model(values, ids, current_figure):
            """Live preview: apply edited values to the model and redraw."""
            if any(v is None for v in values):
                return (no_update,) * 6
            changed = False
            for item, v in zip(ids, values):
                p = self.parameter_definitions[item["name"]]
                if display_value(p.value) != display_value(v):
                    p.value = float(v)
                    changed = True
            if not changed:      # boxes already match (e.g. just filled by a fit)
                return (no_update,) * 6
            m = self.model
            return (self.refl_fig(current_figure), self.sld_fig(), self.chi_text(),
                    f"{m.scale.value:.2f}", f"{m.bkg.value:.2e}", f"{m.dq.value:.2f}")

        @app.callback(Output(I("parameter-table-container"), "children", allow_duplicate=True),
                      Input(I("show-all-layers"), "value"),
                      prevent_initial_call=True)
        def toggle_layers(show_layers):
            return self.parameter_table("all" in (show_layers or []))

        @app.callback(Output(self.signal_id, "data", allow_duplicate=True),
                      Input(I("chi-square-value"), "children"),
                      Input(I("fit-status"), "children"),
                      Input(I("data-status"), "children"),
                      prevent_initial_call=True)
        def chi_changed(*_):
            return time.time()

        @app.callback(
            *self._dash_outputs(duplicate=False),
            Input(I("fit-button"), "n_clicks"),
            State(P("fit-value"), "value"), State(P("fit-value"), "id"),
            State(P("fit-lower"), "value"), State(P("fit-upper"), "value"),
            State(P("fit-vary"), "value"),
            State(I("show-all-layers"), "value"),
            State(I("apply-all-fit"), "value"),
            State(I("reflectivity-graph"), "figure"),
            prevent_initial_call=True,
            running=[(Output(I("fit-popup"), "style"), POPUP_ON, {"display": "none"}),
                     (Output(I("fit-button"), "disabled"), True, False),
                     (Output(I("cancel-fit"), "disabled"), False, False)],
        )
        def run_fit(n_clicks, values, ids, lowers, uppers,
                    varys, show_layers, apply_all, current_figure):
            if not n_clicks:
                return self._unchanged()
            if self.objective is None:
                return self._unchanged("Import a data file before fitting.")
            problem = validate_inputs(values, lowers, uppers, varys)
            if problem:
                return self._unchanged(problem)
            self.cancel_event.clear()
            try:
                targets = [self, *self.siblings] if apply_all else [self]
                for a in targets:
                    if self.cancel_event.is_set():
                        break
                    if a.objective is None:  # no data loaded in that tab
                        continue
                    a.set_from_editor(ids, values, lowers, uppers, varys)
                    a.fit()

                if self.cancel_event.is_set():
                    status = "Fit cancelled. Best values found so far were kept."
                else:
                    note = f" Fit {len(targets)} tabs." if len(targets) > 1 else ""
                    status = f"Fit completed successfully. {note}"

                r = self._refresh("all" in (show_layers or []), current_figure)
                return *r[:2], status, *r[2:]
            except Exception as error:
                dash_logger.exception("Fit failed")
                return self._unchanged(f"Fit failed: {error}")

        @app.callback(
            *self._dash_outputs(duplicate=True),
            Output(I("load-parameter-file"), "contents"),
            Input(I("load-parameter-file"), "contents"),
            State(I("load-parameter-file"), "filename"),
            State(I("show-all-layers"), "value"),
            State(I("apply-all-params"), "value"),
            State(I("reflectivity-graph"), "figure"),
            prevent_initial_call=True,
        )
        def load_parameters(contents, filename,
                            show_layers, apply_all, current_figure):
            if contents is None:
                return self._unchanged(extra=(no_update,))
            try:
                if not filename or not filename.lower().endswith(".json"):
                    raise ValueError("Please select a JSON file.")
                decoded = base64.b64decode(contents.split(",", 1)[1])
                parameters = json.loads(decoded)

                # Apply the same file to the other tabs if the box is ticked
                targets = [self, *self.siblings] if apply_all else [self]
                for a in targets:
                    a.apply_parameters(parameters)

                note = f" Applied to {len(targets)} tabs." if len(targets) > 1 else ""
                r = self._refresh("all" in (show_layers or []), current_figure)
                return *r[:2], f"Loaded parameters from {filename}.{note}.", *r[2:], None
            except Exception:
                dash_logger.exception("Parameter loading failed")
                return self._unchanged("Parameter loading failed. See dash_debug.log.",
                                       extra=(no_update,))

        @app.callback(Output(I("save-status"), "children"),
                      Input(I("save-fit-button"), "n_clicks"),
                      State(I("save-options"), "value"),
                      State(I("save-dir"), "value"),
                      State(I("save-suffix"), "value"),
                      prevent_initial_call=True)
        def save(n_clicks, selected, save_dir, suffix):
            if not n_clicks:
                return no_update
            if not selected:
                return error_message("Nothing selected to save.")
            if not save_dir or not save_dir.strip():
                return error_message("Please choose a save folder.")

            out_dir = Path(save_dir.strip())
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
            except Exception as error:
                return error_message(f"Cannot use folder '{out_dir}': {error}")

            savers = {"params": saving.save_parameters, "dashboard": saving.save_dashboard,
                      "reflectivity": saving.save_reflectivity, "sld": saving.save_sld}
            results = [html.Div(f"Saving to: {out_dir}")]
            for key, label in SAVE_LABELS.items():
                if key not in selected:
                    continue
                try:
                    path = savers[key](self, out_dir, suffix)
                    results.append(html.Div(f"✓ {label}: {Path(path).name}"))
                except Exception as error:
                    dash_logger.exception("Save failed")
                    results.append(error_message(f"✗ {label} failed: {error}"))
            return results

        @app.callback(Output(I("save-options"), "value"),
                      Input(I("save-toggle-button"), "n_clicks"),
                      State(I("save-options"), "value"),
                      prevent_initial_call=True)
        def toggle_all(n_clicks, selected):
            if not n_clicks:
                return no_update
            return [] if len(selected) == len(SAVE_LABELS) else list(SAVE_LABELS)


class Placeholder:
    """Stand-in page for analyses that have not been built yet."""

    def __init__(self, slug, title, description):
        self.slug, self.title, self.description = slug, title, description

    def layout(self):
        return html.Div([
            dcc.Link("← Home", href="/", style=LINK_STYLE),
            html.H1(self.title, style=CENTER),
            html.P("This analysis has not been built yet.", style=CENTER),
        ])

    def register(self, app):
        pass

class TabbedAnalysis:
    """One page with a tab per model. Each tab is a full Analysis."""

    def __init__(self, slug, title, description, analyses, labels):
        self.slug, self.title, self.description = slug, title, description
        self.analyses = dict(zip(labels, analyses))
        self.labels = list(labels)
        for a in analyses:
            a.siblings = [b for b in analyses if b is not a]
            a.signal_id = self.cid("chi-signal")

    def cid(self, name):
        return f"{self.slug}-{name}"

    def _button_style(self, selected):
        base = {"backgroundColor": "#1E1E1E", "color": "#FFFFFF",
                "border": "1px solid #444", "padding": "10px 16px",
                "cursor": "pointer", "flex": "1 1 0", "fontSize": "1em"}
        if selected:
            base.update({"backgroundColor": "#00BFFF", "color": "#000000",
                         "fontWeight": "bold"})
        return base

    def _button_children(self, label, analysis, selected):
        chi = analysis.chi_label()
        return [label, html.Span(chi, style=self._chi_style(selected))]

    def _chi_style(self, selected=False):
        return {"fontSize": "0.7em", "marginLeft": "8px",
                "color": "#000000" if selected else "#9A9A9A"}

    def layout(self):
        buttons = [
            html.Button(
                self._button_children(label, a, label == self.labels[0]),
                id={"type": self.cid("tab"), "label": label}, n_clicks=0,
                style=self._button_style(label == self.labels[0]))
            for label, a in self.analyses.items()]
        return html.Div([
            dcc.Link("← Home", href="/", style=LINK_STYLE),
            html.H1("Neutron Reflectometry Analysis", style=CENTER),
            html.H3(self.title, style=CENTER),
            dcc.Store(id=self.cid("selected"), data=self.labels[0]),
            dcc.Store(id=self.cid("chi-signal")),
            html.Div(buttons, style={"display": "flex", "width": "100%"}),
            html.Div(id=self.cid("tab-content"), style={"marginTop": "20px"}),
        ])

    def register(self, app):
        for analysis in self.analyses.values():
            analysis.register(app)

        tab_id = {"type": self.cid("tab"), "label": ALL}

        @app.callback(Output(self.cid("selected"), "data"),
                      Input(tab_id, "n_clicks"),
                      prevent_initial_call=True)
        def select_tab(clicks):
            if not ctx.triggered or not ctx.triggered[0]["value"]:
                return no_update
            return ctx.triggered_id["label"]

        @app.callback(Output(self.cid("tab-content"), "children"),
                      Input(self.cid("selected"), "data"))
        def show_tab(label):
            return self.analyses[label].layout(standalone=False)

        @app.callback(Output(tab_id, "style"),
                      Output(tab_id, "children"),
                      Input(self.cid("selected"), "data"),
                      Input(self.cid("chi-signal"), "data"))
        def refresh_tabs(selected, _signal):
            items = ctx.outputs_list[0]
            styles, children = [], []
            for item in items:
                label = item["id"]["label"]
                is_selected = label == selected
                styles.append(self._button_style(is_selected))
                children.append(self._button_children(
                    label, self.analyses[label], is_selected))
            return styles, children