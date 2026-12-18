# refnx_app

### N.B. THIS IS A PERSONALISED WORKFLOW. IT IS NOT DESIGNED FOR EVERY STYLE OF REFLECTOMETRY FITTING. ###

**A Python-based interactive workflow for neutron reflectometry data analysis using [refnx](https://refnx.readthedocs.io/).**

`refnx_app` is a web-based application built with [Plotly Dash](https://dash.plotly.com/) that provides an interactive interface for modelling, fitting and analysing neutron reflectometry data using the refnx codebase.

The application provides predefined sample configurations, an editable model parameter interface, reflectivity and scattering length density (SLD) visualisations, and tools for saving fitted parameters and analysis results.

## Features

- **Interactive analysis interface:** Select between predefined neutron reflectometry analysis configurations.
- **Reflectometry data import:** Load experimental reflectivity data from `.dat`, `.txt`, `.xml` and `.csv` files.
- **Model configuration:** Define multilayer structures with configurable thickness, scattering length density (SLD) and interfacial roughness.
- **Parameter optimisation:** Fit model parameters using differential evolution.
- **Parameter constraints:** Configure initial values, lower and upper bounds, and select which parameters should be varied during fitting.
- **Interactive visualisation:**
  - Experimental and modelled reflectivity, displayed as log10(R) against momentum transfer Q.
  - Scattering length density (SLD) profiles.
- **Tabbed analyses:** Compare different model configurations within a single analysis interface.
- **Parameter management:** Load and save fitted model parameters in JSON format.
- **Export functionality:** Save fitted parameters, interactive HTML dashboards, reflectivity data and SLD profiles.
- **Persistent analysis outputs:** Configure output directories for individual analyses.

## Analysis configurations

The application currently includes the following predefined analyses:

| Analysis | Description |
|---|---|
| Au in air | Au / Ti / SiO2 on Si, measured in air. |
| Au in air without SiO2 | Au / Ti on Si, measured in air. |
| First Potential Analysis | Multilayer model with variable Au thickness and 0–5 additional layers. |
| Multi-potential fitting | Analysis configuration for fitting multiple potential measurements. |

The analysis configurations are defined separately from the core application logic in the `analyses/` directory.

## Installation

### Requirements

The application requires Python and the following Python packages:

- [Dash](https://dash.plotly.com/)
- [NumPy](https://numpy.org/)
- [Plotly](https://plotly.com/python/)
- [refnx](https://refnx.readthedocs.io/)

### 1. Clone the repository

```bash
git clone https://github.com/Lepidoptera7/refnx_app.git
cd refnx_app
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install dash numpy plotly refnx
```

## Running the application

Start the application from the repository root:

```bash
python app.py
```

Open the following address in your web browser:

[http://127.0.0.1:8050](http://127.0.0.1:8050)

The application runs locally on port `8050`.

## Using the application

### 1. Select an analysis

The home page displays the available analysis configurations. Select the configuration corresponding to the sample or experimental system you want to analyse.

### 2. Import experimental data

Use the **Import data file** button to load an experimental reflectivity dataset.

The application uses `refnx` to read the experimental data and checks the data points before fitting. Points containing invalid values, non-positive reflectivity or non-positive uncertainties are excluded.

The dataset must contain an uncertainty column.

### 3. Configure the model

The model consists of a sequence of layers between a fronting and a backing medium.

Each layer can have the following parameters:

| Parameter | Description | Unit |
|---|---|---|
| Thickness | Layer thickness | Å |
| SLD | Scattering length density | 10⁻⁶ Å⁻² |
| Roughness | Interfacial roughness | Å |

Depending on the selected analysis, some parameters are fixed while others can be varied.

For each adjustable parameter, the interface allows you to specify:

- Initial parameter value.
- Lower parameter bound.
- Upper parameter bound.
- Whether the parameter should be included in the fitting procedure.

### 4. Fit the model

The application uses the `refnx.analysis.CurveFitter` implementation with the differential evolution optimisation algorithm.

The fitting procedure optimises the selected parameters within their specified bounds.

The resulting analysis includes a chi-square statistic and updated model parameters.

### 5. Inspect the results

The application provides two main visualisations:

- **Reflectivity:** Experimental data and fitted model as log10(R) versus Q.
- **SLD profile:** Scattering length density as a function of depth through the sample structure.

The fitted layer parameters and their estimated uncertainties are also presented in the interface.

### 6. Save the results

The application allows you to select which outputs to save:

| Output | Format | Description |
|---|---|---|
| Fitted parameters | `.json` | Parameter values, uncertainties, bounds and fitting settings. |
| Dashboard | `.html` | Interactive analysis dashboard. |
| Reflectivity | `.dat` | Reflectivity data. |
| SLD profile | `.dat` | Calculated scattering length density profile. |

You can also specify an output directory and add a filename suffix to distinguish between different fits.

### Output directory

By default, the application saves analysis results under:

```text
~/Documents/ReflectometryApp/
```

If the Documents directory does not exist, the application uses the user's home directory.

The application creates the required output directories when saving results.

## Scientific framework

The application uses [refnx](https://refnx.readthedocs.io/) as its underlying neutron reflectometry modelling and fitting framework.

## Limitations and considerations

- The application currently provides predefined analysis configurations rather than a completely unrestricted sample structure editor.
- Fitting results depend on the initial parameter values, parameter bounds and experimental data quality.
- Parameters that are fixed in a particular analysis configuration cannot be varied through the standard parameter editor.
- The application is designed to run locally and does not currently provide a multi-user authentication or deployment framework.
- Experimental results should always be assessed for physical consistency and agreement with the underlying measurement conditions.

## Contributing

Contributions, suggestions and bug reports are welcome.

If you would like to introduce a new analysis configuration, the recommended approach is to add a configuration module under `analyses/` and register it in `analyses/__init__.py`.

This allows new sample models to reuse the existing analysis, fitting, visualisation and saving functionality.


## Acknowledgements

This application builds upon the following open-source scientific Python projects:

- [refnx](https://github.com/refnx/refnx) – neutron reflectometry modelling and analysis.
- For further information, consult the [refnx documentation](https://refnx.readthedocs.io/).
- [Plotly Dash](https://github.com/plotly/dash) – interactive web application framework.
- [NumPy](https://github.com/numpy/numpy) – numerical computing.
