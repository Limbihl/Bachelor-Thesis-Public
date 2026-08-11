# XRD Residual-Stress Analysis

This repository contains the Python workflow developed for the bachelor thesis
*Development of Software for X-Ray Diffraction-Based Near-Surface Residual
Stress Analysis and Comparison with Finite-Element Simulations of
Laser-Remelted Nickel-Aluminium Bronze*.

The code processes chromium-anode X-ray diffraction measurements of
CuAl10Ni5Fe4 nickel-aluminium bronze. It extracts Kalpha1 peak positions from
Kalpha1/Kalpha2 doublets, evaluates fit quality and uncertainties, converts the
positions to lattice spacings and determines the in-plane residual-stress state
with a weighted plane-stress fit.

## Workflow

```text
RAW detector scans
    -> CSV conversion and angle assignment
    -> constrained Kalpha1/Kalpha2 peak fit
    -> fit-quality and uncertainty checks
    -> d-spacing and sin^2(psi) diagnostics
    -> weighted plane-stress fit
    -> CSV, JSON and PDF results
```

## Setup

Python 3.11 or newer is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The measurement files are intentionally not included. Set
`XRD_MEASUREMENT_ROOT` to the local `Messung_V3` directory containing the
dataset folders:

```powershell
$env:XRD_MEASUREMENT_ROOT = "C:\path\to\Messung_V3"
```

Without this variable, the workflow expects the data below
`data/CuAl10Ni5Fe4/Messung_V3`. The available dataset identifiers and expected
subdirectories are defined in `config/cu_al10ni5fe4_v3/datasets.py`.

## Running the analysis

Run commands from the repository root. Select the desired configuration module
near the top of each script before execution.

```powershell
# Extract peak positions for one measurement position
python -m scripts.run_peak_positions

# Create peak-fit and sin^2(psi) diagnostic PDFs
python -m scripts.plot_peak_fit_diagnostics
python -m scripts.plot_sin2psi_overview

# Evaluate all five static measurement positions and export stress results
python -m scripts.run_stress_analysis_batch
```

The five static positions are `y_m1_static`, `y_p1_static`, `y_p3_static`,
`y_p5_static` and `y_p7_static`. Peak-extraction settings live in the
`peak_*.py` modules; stress-model constants and selection settings live in the
corresponding `stress_*.py` modules.

## Repository structure

- `data_io/`: conversion and parsing of detector data
- `fit_logic/`: Kalpha doublet model, fitting and quality assessment
- `pipeline/`: orchestration, persisted run state and CSV export
- `plotting_engine/`: fit review and diagnostic plots
- `stress_analysis/`: d-spacing conversion, selection and stress fitting
- `config/cu_al10ni5fe4_v3/`: dataset-specific analysis settings
- `scripts/`: four user-facing entry points

## Scope and reproducibility

This is the research code associated with the thesis, not a general-purpose
XRD analysis package. Raw measurement data and generated result files are
excluded because they are large and may be subject to separate access rules.
For reproducing numerical results, verify the diffraction elastic constants
`S1_HKL` and `HALF_S2_HKL`, the wavelength constants and all fit-selection
settings against the values documented in the thesis.
