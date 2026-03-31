# Stochastic Stratigraphy Simulation

Code repository accompanying:

**Understanding Uncertainty in Coastal Stratigraphy**
Robert Weiss, Tina Dura, and Adam Switzer
*Journal of Geophysical Research: Solid Earth* (submitted)

## Overview

This repository contains the Monte Carlo simulation code and analysis scripts for modeling how earthquake-generated subsidence, post-seismic recovery, and sediment deposition interact to create coastal stratigraphic records under varying uncertainty conditions.

The model tracks the evolution of a stratigraphic front through time, accumulating sediment units (mud, marsh, upper marsh, soil) whose character depends on elevation relative to sea level. Earthquake sequences produce co-seismic subsidence followed by logistic post-seismic recovery, with stochastic environmental forcing via Ornstein-Uhlenbeck processes on tectonic motion and sea level.

## Repository Structure

```
simulation/          Monte Carlo stratigraphic simulation
  model_current.py     Production simulation code
  src/                 Core physics and helper modules
  input_files/         Parameter configuration files (.in)

analysis/            Sensitivity analysis scripts
  analyze_sensitivity.py       Parameter sweep analysis
  plot_sensitivity_figures.py  Supporting Information figure generation

figures/             Scripts to reproduce manuscript figures
  Fig2/   Age distribution analysis
  Fig3/   Stratigraphic front evolution data
  Fig4/   Stratigraphic column visualization (4x4 grid)
  Fig5/   Hill numbers and R^c sensitivity analysis
  Fig6/   Earthquake frequency effects on complexity
```

## Dependencies

- Python >= 3.9
- NumPy
- SciPy
- Matplotlib
- Numba
- SymPy
- tqdm
- pandas

Install via conda:
```bash
conda env create -f environment.yml
conda activate stoch_strati
```

## Running a Simulation

```bash
cd simulation/
python model_current.py -um 1 -rc d -i input_files/boulder_enhanced.in -of output --production
```

Parameters:
- `-um`: Uncertainty mode (1 = all random, 2 = first fixed)
- `-rc`: Scenario type (a, b, c, d for constraint scenarios; o for no earthquakes)
- `-i`: Input configuration file
- `-of`: Output folder
- `--production`: Use production parameter sets

## Scenarios

| Scenario | Slip | Timing | Description |
|----------|------|--------|-------------|
| A | Unconstrained | Unconstrained | Maximum uncertainty |
| B | Constrained | Unconstrained | Slip budget enforced |
| C | Unconstrained | Constrained | Timing intervals fixed |
| D | Constrained | Constrained | Minimum uncertainty |

## Reproducing Figures

Each figure directory contains Python scripts that read simulation output and generate the data or TikZ commands used in the manuscript. See individual scripts for usage.

## License

MIT License. See [LICENSE](LICENSE).
