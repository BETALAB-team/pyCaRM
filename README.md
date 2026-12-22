# pyCaRM

[![PyPI version](https://img.shields.io/pypi/v/pyCaRM-BHE.svg?cacheSeconds=1)](https://pypi.org/project/pyCaRM-BHE/)
[![Python versions](https://img.shields.io/pypi/pyversions/pyCaRM-BHE.svg?cacheSeconds=1)](https://pypi.org/project/pyCaRM-BHE/)
[![CI](https://github.com/BETALAB-team/pyCaRM/actions/workflows/ci.yml/badge.svg)](https://github.com/BETALAB-team/pyCaRM/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/BETALAB-team/pyCaRM/graph/badge.svg)](https://codecov.io/gh/BETALAB-team/pyCaRM)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PySimHub](https://pysimhub.io/badge.svg)](https://pysimhub.io/projects/pycarm)

<img src="docs/pyCaRM_newlogo.svg" width="150" align="left">

**pyCaRM** (CApacity Resistance Model) is a Python library for the simulation of 
borehole heat exchanger (BHE) systems. It models the transient thermal response 
of the ground and borehole, supporting single and multi-borehole configurations 
with surface boundary conditions.

> 📖 **Documentation:** https://pycarm.readthedocs.io/

## Features

- Single and multi-borehole field configurations
- Supported BHE types: single U-tube, double U-tube, coaxial, helical
- Ground stratification support
- Surface boundary conditions (solar radiation, sky radiation, convection)
- Voronoi-based field decomposition for multi-borehole layouts
- Finite Line Source (FLS) thermal interference model
- Parallel and series borehole connection modes
- Heat flux mode: drive the simulation from a heat pump-side thermal load and
  supply temperature, with heat pump COP/EER performance accounted for
- Time-variable grout thermophysical properties driven by soil moisture
  content (irrigation input)

## Installation

Install from PyPI:
```bash
pip install pyCaRM-BHE
```

Alternatively, clone the repository and install from source:
```bash
git clone https://github.com/BETALAB-team/pyCaRM.git
cd pyCaRM
pip install .
```

**Developers:**
```bash
git clone https://github.com/BETALAB-team/pyCaRM.git
cd pyCaRM
pip install -e ".[dev]"
```

## Optional Dependencies

- [CoolProp](http://www.coolprop.org) — for computing fluid thermophysical properties. Install with `pip install pyCaRM-BHE[coolprop]`. See [Fluid Properties](https://pycarm.readthedocs.io/en/latest/fluid_properties.html) for usage.

## Documentation

Full documentation is available at **https://pycarm.readthedocs.io/**.

## Examples

Complete working scripts for all supported configurations are available in the
`examples/` folder. See also the [documentation](https://pycarm.readthedocs.io/)
for detailed usage guides.

- `SingleUtube_multi_parallel.py` — multi-borehole field, parallel mode
- `SingleUtube_multi_series.py` — multi-borehole field, series mode
- `SingleUtube_multi_series_heat_flux.py` — multi-borehole field, series mode, heat flux (COP/EER) mode
- `SingleUtube.py` — single borehole, single U-tube
- `DoubleUtube.py` — single borehole, double U-tube
- `Coaxial.py` — single borehole, coaxial
- `Helical.py` — single borehole, helical
- `Helical_variable_properties.py` — single borehole, helical, time-variable grout properties from soil moisture

## Authors

Developed at **BETALAB** – Department of Industrial Engineering, University of Padova.

- Alessio Tollin
- Angelo Zarrella

## Citation

If you use pyCaRM in your research, please cite:

> Tollin, A., & Zarrella, A. (2027). Effect of active grout irrigation in ground heat exchangers with helical-shaped pipe. *Energy Conversion and Management*, 372, 122336. https://doi.org/10.1016/j.enconman.2026.122336

```bibtex
@article{tollin2027carm,
  title   = {Effect of active grout irrigation in ground heat exchangers with helical-shaped pipe},
  author  = {Tollin, Alessio and Zarrella, Angelo},
  journal = {Energy Conversion and Management},
  volume  = {372},
  pages   = {122336},
  year    = {2027},
  doi     = {10.1016/j.enconman.2026.122336}
}
```

The models and methods pyCaRM builds on are listed in the
[References](https://pycarm.readthedocs.io/en/latest/references.html) page of the documentation.

## License

MIT License — see [LICENSE](LICENSE) for details.