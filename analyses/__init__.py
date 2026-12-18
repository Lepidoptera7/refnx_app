"""Registry of every analysis page. Add a new analysis by appending it to _pages."""
from analyses.au_air import build_au_air, build_au_air_no_sio2
from analyses.first_potential import build_first_potential_analysis
from analyses.multipotential_fitting import build_multipotential_analysis

_pages = [
    build_au_air(),
    build_au_air_no_sio2(),
    build_first_potential_analysis(),
    build_multipotential_analysis(),
]

ANALYSES = {page.slug: page for page in _pages}
