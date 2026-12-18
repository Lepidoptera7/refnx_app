"""Multipotential model analysis post substrate and bulk fitting. Only configuration lives here."""
from core import Analysis, LayerSpec, TabbedAnalysis

ALL_FIXED = ("thickness", "sld", "roughness")

# Listed in the order the beam meets them: Si side -> bulk.
# Each roughness is the interface with the layer *before* it
# (SiO2 = Si/SiO2, Ti = SiO2/Ti, Au = Ti/Au, L1 = Au/L1).
#                 name    SLD   thick rough  thick bounds  SLD bounds   rough bounds  defaults          optional        fixed params
SIO2 = LayerSpec("SiO2", 3.47,   9,   1,    (2, 15),        (3, 3.47),   (1, 5),    (2.0, 3.47, 1.0),   optional=True,  fixed_params=ALL_FIXED)
TI   = LayerSpec("Ti",  -1.9,   33,  14,    (10, 50),       (-1.9, 1),   (2, 15),   (30.0, -1.9, 10.0),                 fixed_params=ALL_FIXED)
AU   = LayerSpec("Au",   4.5,  253,   9,    (200, 300),     (4, 5),      (2, 15),   (240.0, 4.5, 5.0),                  fixed_params=ALL_FIXED)
L1   = LayerSpec("L1",   2.5,   25,   5,    (5, 50),        (0, 5),      (2, 15),   (25.0, 2.5, 5.0))


def interlayer(i):
    """i-th layer between the Au and the bulk. Placeholder values: set per layer."""
    return LayerSpec(f"L{i}", 2.5, 25, 5, (5, 50), (0, 5), (2, 15), (25.0, 2.5, 5.0))


MAX_LAYERS = 5
MODEL_BOUNDS = None


def _model(n):
    return Analysis(
        slug=f"multi-potential-{n}",
        title=f"Multipotential L{n}",
        tag=f"L{n}",
        description=f"Si / SiO2 / Ti / Au / {n} layer(s) / bulk.",
        layers=[SIO2, TI, AU, *[interlayer(i) for i in range(1, n + 1)]],
        model_bounds=MODEL_BOUNDS,
        fronting_sld=2.07, fronting_name="Si",
        backing_sld=4.56, backing_name="Bulk",
        backing_sld_bounds=(4, 5.60),
        backing_roughness=5.0,
        backing_roughness_bounds=(2, 15),
        backing_vary=True,
        backing_fixed_params=("sld",)
    )


def build_multipotential_analysis():
    counts = range(MAX_LAYERS + 1)
    return TabbedAnalysis(
        slug="multi-potential-analysis",
        title="Multipotential Analysis",
        description="For analysis using fixed substrate and bulk parameters from 0-5 layers.",
        analyses=[_model(n) for n in counts],
        labels=[f"{n} layer{'s' if n != 1 else ''}" for n in counts],
    )