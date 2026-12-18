"""Entry point: python app.py, then open http://127.0.0.1:8050"""

from dash import Dash, Input, Output, dcc, html

from analyses import ANALYSES
from common import LINK_STYLE


def home_layout():
    """Build the home layout"""
    card = {"backgroundColor": "#1E1E1E", "color": "#FFFFFF", "padding": "30px",
            "borderRadius": "10px", "textDecoration": "none",
            "display": "block", "textAlign": "center"}
    return html.Div(
        style={"maxWidth": "900px", "margin": "0 auto"},
        children=[
            html.H1("Neutron Reflectometry Analysis", style={"textAlign": "center"}),
            html.P("Select the type of analysis to complete.", style={"textAlign": "center"}),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "20px"},
                children=[
                    dcc.Link(html.Div([html.H2(page.title), html.P(page.description)]),
                             href=f"/{slug}", style=card)
                    for slug, page in ANALYSES.items()
                ]),
        ])


app = Dash(__name__, suppress_callback_exceptions=True)

app.layout = html.Div(
    style={"backgroundColor": "#121212", "color": "#FFFFFF", "minHeight": "100vh",
           "padding": "25px", "fontFamily": "Arial"},
    children=[dcc.Location(id="url", refresh=False), html.Div(id="page-content")],
)


@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def route(pathname):
    slug = (pathname or "/").strip("/")
    if slug == "":
        return home_layout()
    if slug in ANALYSES:
        return ANALYSES[slug].layout()
    return html.Div([html.H2("Page not found"),
                     dcc.Link("← Home", href="/", style=LINK_STYLE)])


for page in ANALYSES.values():
    page.register(app)

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, port=8050)
