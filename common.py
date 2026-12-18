"""Helpers and styles shared by every analysis page."""
import math
import re
import subprocess
import sys
from pathlib import Path
import os

import numpy as np
from dash import html

WHITE = {"color": "#FFFFFF"}
LINK_STYLE = {"color": "#00BFFF"}
BUTTON_STYLE = {"padding": "10px 25px", "fontSize": "16px",
                "fontWeight": "bold", "cursor": "pointer"}
CARD_STYLE = {"backgroundColor": "#1E1E1E", "color": "#FFFFFF", "padding": "20px",
              "borderRadius": "10px", "boxShadow": "0 2px 8px rgba(255,255,255,0.05)",
              "marginBottom": "20px"}
SUMMARY_STYLE = {"fontSize": "24px", "fontWeight": "bold",
                 "cursor": "pointer", "marginBottom": "10px"}
ROW_STYLE = {"display": "flex", "flexDirection": "row",
             "alignItems": "center", "gap": "10px"}
INPUT_STYLE = {"padding": "8px", "fontSize": "16px",
               "color": "#000000", "backgroundColor": "#FFFFFF"}
SAVE_LABELS = {
    "params": "Fitted parameters (.json)",
    "dashboard": "Dashboard (.html)",
    "reflectivity": "Reflectivity data (.dat)",
    "sld": "SLD profile (.dat)",
}

def collapsible(title, children, open=False):
    """A card the user can collapse by clicking its title."""
    return html.Details(
        open=open,
        style=CARD_STYLE,
        children=[html.Summary(title, style=SUMMARY_STYLE), *children],
    )


def _default_save_dir():
    """Per-user default save folder.

    Uses the REFLECTOMETRY_OUTPUT environment variable if it is set, otherwise
    <home>/Documents/ReflectometryApp. The folder is created on first save.
    """
    override = os.environ.get("REFLECTOMETRY_OUTPUT")
    if override:
        return Path(override).expanduser()
    documents = Path.home() / "Documents"
    return (documents if documents.exists() else Path.home())


DEFAULT_SAVE_DIR = _default_save_dir()


def error_message(text):
    return html.Div(text, style={"color": "#FF6B6B"})


def to_json_number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def format_number(value, precision=5):
    if value is None:
        return "N/A"
    value = float(value)
    return f"{value:.{precision}g}" if math.isfinite(value) else "N/A"


def display_value(x):
    """Round to 3 decimal places for display; keep small values readable."""
    if x is None:
        return None
    x = float(x)
    if not np.isfinite(x):
        return None
    if x == 0 or abs(x) >= 1e-3:
        return round(x, 3)
    return float(f"{x:.3g}")


def with_suffix(filename, suffix):
    """'name.ext' + 'fit2' -> 'name_fit2.ext'; illegal characters are removed."""
    suffix = re.sub(r'[<>:"/\\|?*\s]+', "_", (suffix or "").strip())
    if suffix and not suffix.startswith("_"):
        suffix = "_" + suffix
    p = Path(filename)
    return f"{p.stem}{suffix}{p.suffix}"


def get_parameter_info(parameter):
    bounds = parameter.bounds
    return {
        "value": to_json_number(parameter.value),
        "error": to_json_number(parameter.stderr),
        "lower_bound": to_json_number(bounds.lb),
        "upper_bound": to_json_number(bounds.ub),
        "vary": bool(parameter.vary),
    }


def _dialog(call, initial_dir, title, extra=""):
    """Run a native tkinter dialog in a subprocess (Tk needs its own main thread)."""
    script = (
        "import tkinter as tk\n"
        "from tkinter import filedialog\n"
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
        f"print(filedialog.{call}(initialdir={str(initial_dir or '')!r}, title={title!r}{extra}))\n"
    )
    result = subprocess.run([sys.executable, "-c", script],
                            capture_output=True, text=True)
    return result.stdout.strip() or None


def pick_folder(initial_dir=None):
    return _dialog("askdirectory", initial_dir, "Choose folder to save into")


def pick_file(initial_dir=None):
    return _dialog(
        "askopenfilename", initial_dir, "Choose sample data file",
        ", filetypes=[('Reflectivity data', '*.dat *.txt *.xml *.csv'), ('All files', '*.*')]",
    )
