"""Save functions. Each takes an Analysis `a`, an output folder and a filename suffix."""
import html as html_lib
import json
from pathlib import Path

import numpy as np
import plotly.io as pio

from common import format_number, get_parameter_info, to_json_number, with_suffix

_CSS = """
body { background-color: #121212; color: white;
       font-family: Arial, sans-serif; margin: 25px; }
h1, h3, p { text-align: center; }
h1, h2, h3, h4 { color: white; }
.layout { display: grid; grid-template-columns: 1fr 1fr; gap: 20px;
          align-items: start; }
.left { position: sticky; top: 20px; min-width: 0; }
.right { min-width: 0; }
.stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
         gap: 15px; margin-bottom: 20px; }
.card { background-color: #1E1E1E; padding: 20px; margin-bottom: 20px;
        border-radius: 8px; text-align: center; }
.card h2, .card h4 { margin: 5px 0; }
.chi-value { color: #00BFFF; }
.plot { background-color: #1E1E1E; padding: 10px; margin-bottom: 20px;
        border-radius: 8px; }
table { width: 100%; border-collapse: collapse; background-color: #1E1E1E; }
th, td { padding: 10px; text-align: center; border-bottom: 1px solid #444; }
th { background-color: #292929; color: white; }
tr:hover { background-color: #303030; }
@media (max-width: 1000px) {
    .layout { grid-template-columns: 1fr; }
    .left { position: static; }
    .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.bounds { display: none; font-size: 0.8em; color: #9A9A9A; }
.show-bounds .bounds { display: block; }
tr.optional { display: none; }
.show-fixed tr.optional { display: table-row; }
.controls { display: flex; gap: 20px; justify-content: center; margin-bottom: 10px; }
"""


_JS = """
document.querySelectorAll('[data-toggle]').forEach(function (box) {
    box.addEventListener('change', function () {
        document.getElementById('params').classList.toggle(box.dataset.toggle, box.checked);
    });
});
"""


def _out(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_parameters(a, out_dir, suffix=""):
    parameters = {"sample": a.sample_name, "method": a.title,
                  "stack_order": a.stack_keys()}
    for group, params in a.parameter_map().items():
        parameters[group] = {key: get_parameter_info(p) for key, p in params.items()}
    parameters["chi_squared"] = to_json_number(a.chisqr())

    path = _out(out_dir) / with_suffix(a.parameter_filename, suffix)
    path.write_text(json.dumps(parameters, indent=4, allow_nan=False), encoding="utf-8")
    return path


def save_reflectivity(a, out_dir, suffix=""):
    if a.data is None:
        raise ValueError("no data file loaded")
    q = np.asarray(a.data.x)
    x_err = getattr(a.data, "x_err", None)
    simulated = a.model(q, x_err=x_err) if x_err is not None else a.model(q)
    output = np.column_stack((q, simulated, np.asarray(a.data.y), np.asarray(a.data.y_err)))

    path = _out(out_dir) / with_suffix(f"{Path(a.file_path).stem}_reflectivity.dat", suffix)
    np.savetxt(path, output, fmt="%.10e", delimiter="\t",
               header="Q[A^-1]\tI_simulated\tI\terror(I)", comments="")
    return path


def save_sld(a, out_dir, suffix=""):
    z, sld = a.structure.sld_profile()
    output = np.column_stack((z, np.real(sld), np.imag(sld)))

    path = _out(out_dir) / with_suffix(f"{Path(a.file_path).stem}_SLD.dat", suffix)
    np.savetxt(path, output, fmt="%.10e", delimiter="\t",
               header="z [A]\tRe\tIm", comments="")
    return path


def _group_label(a, group):
    if group == a.fronting_key:
        return a.fronting_name
    if group == a.backing_key:
        return a.backing_name
    return {"model": "Model"}.get(group, group)


def _stat(title, value, extra_class=""):
    return (f'<div class="card"><h4>{html_lib.escape(title)}</h4>'
            f'<h2 class="{extra_class}">{html_lib.escape(value)}</h2></div>')


def _param_cells(p):
    """Value and error cells; the bounds sit under the value, hidden until toggled."""
    if p is None:                                   # not applicable (e.g. thickness of a medium)
        return "<td>—</td><td>—</td>"
    error = getattr(p, "stderr", None)
    error_text = "N/A" if error is None else f"{error:.4g}"
    lower, upper = p.bounds.lb, p.bounds.ub
    bounds = ""
    if np.isfinite(lower) and np.isfinite(upper):
        bounds = (f'<div class="bounds">[{format_number(lower)}, '
                  f'{format_number(upper)}]</div>')
    return f"<td>{p.value:.4g}{bounds}</td><td>{error_text}</td>"


def _layer_row(name, thick, sld, rough, optional=False):
    css = ' class="optional"' if optional else ""
    cells = "".join(_param_cells(p) for p in (thick, sld, rough))
    return f"<tr{css}><td>{html_lib.escape(name)}</td>{cells}</tr>"


def _parameter_table(a):
    """Same rows as Analysis.parameter_table(show_all=True); the fronting medium and
    fixed layers carry the 'optional' class, so the page can hide them by default."""
    rows = [_layer_row(f"{a.fronting_name} (fronting)", None, a.fronting.real, None,
                       optional=True)]
    for name, slab in a.layers.items():
        if name not in a.active:
            continue
        fixed = name in a.hidden_layers
        rows.append(_layer_row(f"{name} (fixed)" if fixed else name,
                               slab.thick, slab.sld.real, slab.rough, optional=fixed))
    rows.append(_layer_row(f"{a.backing_name} (backing)", None,
                           a.backing.sld.real, a.backing.rough,
                           optional=not a.backing_editable))

    header = ["Layer", "Thickness (Å)", "Error", "SLD (10⁻⁶ Å⁻²)", "Error",
              "Roughness (Å)", "Error"]
    head = "".join(f"<th>{h}</th>" for h in header)
    return (f"<table><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def save_dashboard(a, out_dir, suffix=""):
    title = html_lib.escape(Path(a.file_path).stem)
    model = a.model

    stats = "".join((
        _stat("Chi-square", a.chi_text(), "chi-value"),
        _stat("Scale", f"{model.scale.value:.2f}"),
        _stat("Background", f"{model.bkg.value:.2e}"),
        _stat("Resolution (dq)", f"{model.dq.value:.2f}"),
    ))
    refl_html = pio.to_html(
        a.refl_fig(), full_html=False, include_plotlyjs=True,
        default_height="40vh", default_width="100%")
    sld_html = pio.to_html(
        a.sld_fig(), full_html=False, include_plotlyjs=False,
        default_height="40vh", default_width="100%")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{title}</title>
<style>{_CSS}</style>
</head>
<body>
<h1>Neutron Reflectometry Analysis</h1>
<h3>{html_lib.escape(a.title)}</h3>
<p>Sample: {title}</p>
<div class="layout">
<div class="left">
<div class="plot">{refl_html}</div>
<div class="plot">{sld_html}</div>
</div>
<div class="right">
<div class="stats">{stats}</div>
<div class="card"><h2>Fitted layer parameters</h2>
<div class="controls">
<label><input type="checkbox" data-toggle="show-bounds"> Show bounds</label>
<label><input type="checkbox" data-toggle="show-fixed"> Show fixed layers and fronting</label>
</div>
<div id="params">{_parameter_table(a)}</div>
</div>
</div>
</div>
<script>{_JS}</script>
</body>
</html>
"""

    stem = Path(a.file_path).stem
    tag = f"_{a.tag}" if a.tag else ""
    name = f"{stem}{tag}{a.dashboard_suffix}"
    path = _out(out_dir) / with_suffix(name, suffix)
    path.write_text(page, encoding="utf-8")
    return path
