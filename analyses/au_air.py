"""Au in air, with and without the SiO2 layer. Only configuration lives here."""
from core import Analysis, LayerSpec

# Layers are listed from the air side down to the substrate.
#                 name    SLD   thick rough  thick bounds  SLD bounds  rough bounds  defaults
AU = LayerSpec("Au",   4.56,  253,   9, (200, 300), (4, 5),      (2, 15), (240.0, 4.56, 5.0))
TI = LayerSpec("Ti",  -1.0,    33,  14, (10, 50),   (-1.9, 1),   (2, 15), (30.0, -1.9, 10.0))
SIO2 = LayerSpec("SiO2", 3.47, 9,   1, (2, 15),    (3, 3.47),   (1, 5),  (2.0, 3.47, 1.0))

# Optional bounds for model parameters (not varied until ticked in the editor), e.g.
# MODEL_BOUNDS = {"scale": (0.5, 1.5), "bkg": (1e-8, 1e-5), "dq": (1, 10)}
MODEL_BOUNDS = None


def build_au_air():
    return Analysis(
        slug="au-air",
        title="Au in air",
        description="Au / Ti / SiO2 on Si, measured in air.",
        layers=[AU, TI, SIO2],
        model_bounds=MODEL_BOUNDS,
        fronting_sld=0, fronting_name="Air",
        backing_sld=2.07, backing_name="Si",
    )


def build_au_air_no_sio2():
    return Analysis(
        slug="au-air-no-sio2",
        title="Au in air without SiO2",
        description="Au / Ti on Si, measured in air.",
        layers=[AU, TI],
        model_bounds=MODEL_BOUNDS,
        fronting_sld=0, fronting_name="Air",
        backing_sld=2.07, backing_name="Si",
    )
