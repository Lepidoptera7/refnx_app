"""Plot functions. They take the data/model as arguments instead of reading globals."""
import numpy as np
import plotly.graph_objects as go

_BASE = dict(
    uirevision="keep",
    paper_bgcolor="white",
    plot_bgcolor="white",
    hovermode="x unified",
    margin=dict(l=60, r=25, t=75, b=55),
    font=dict(color="black", family="Arial", size=16),
)


DEFAULT_Q_RANGE = (0.005, 0.3) # used for the model curve when no data is loaded


def _style_axes(fig):
    for update in (fig.update_xaxes, fig.update_yaxes):
        update(showline=True, linecolor="black", linewidth=1, mirror=True,
               showgrid=False, zeroline=False, ticks="inside")
    return fig


def reflectivity_figure(data, model):
    """log10(R) against Q on linear axes. With no data, only the model curve is drawn."""
    hover = "Q: %{x:.5f} Å⁻¹<br>log₁₀(R): %{y:.3f}<extra></extra>"
    fig = go.Figure()

    if data is None:
        q_min, q_max = DEFAULT_Q_RANGE
    else:
        q = np.asarray(data.x)
        r = np.asarray(data.y, dtype=float)
        r_err = np.asarray(data.y_err, dtype=float)
        q_min, q_max = q.min(), q.max()

        # Points with R <= 0 become NaN and are not drawn
        pos = r > 0
        log_y = np.full_like(r, np.nan)
        log_y[pos] = np.log10(r[pos])
        log_err = np.full_like(r, np.nan)
        log_err[pos] = r_err[pos] / (r[pos] * np.log(10))
        fig.add_trace(go.Scatter(
            x=q, y=log_y, mode="markers", name="Experimental data",
            error_y=dict(type="data", array=log_err, visible=True),
            marker=dict(size=6), hovertemplate=hover))

    q_fit = np.geomspace(q_min, q_max, 1500)
    r_fit = np.asarray(model(q_fit), dtype=float)
    ok = r_fit > 0
    log_fit = np.full_like(r_fit, np.nan)
    log_fit[ok] = np.log10(r_fit[ok])
    fig.add_trace(go.Scatter(
        x=q_fit, y=log_fit, mode="lines", name="Fitted model",
        line=dict(width=2), hovertemplate=hover))

    fig.update_layout(
        **_BASE,
        xaxis_title="Q (Å⁻¹)",
        yaxis_title="log10(R)",
        xaxis=dict(type="linear", exponentformat="power", showexponent="all",
                   tickfont=dict(size=16), title_font=dict(size=16)),
        yaxis=dict(type="linear", dtick=1,
                   tickfont=dict(size=12), title_font=dict(size=16)),
        legend=dict(orientation="h", y=1.12, font=dict(size=16)),
    )
    return _style_axes(fig)


def sld_figure(structure):
    z, sld = structure.sld_profile()
    fig = go.Figure(go.Scatter(
        x=z, y=sld, mode="lines", name="Fitted SLD",
        line=dict(width=2.5, color="#FF3333"),
        hovertemplate="Distance: %{x:.2f} Å<br>SLD: %{y:.4f} × 10⁻⁶ Å⁻²<extra></extra>"))
    fig.update_layout(**_BASE, template="plotly_white",
                      xaxis_title="Distance (Å)", yaxis_title="SLD (10⁻⁶ Å⁻²)")
    return _style_axes(fig)
