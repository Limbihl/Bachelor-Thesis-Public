# CuAl10Ni5Fe4 V3 Configuration Layout

This package contains one stable dataset id per measured position:

- `y_m1_static`
- `y_p1_static`
- `y_p3_static`
- `y_p5_static`
- `y_p7_static`
- `y_m1_phi_osc_xsum`
- `y_p1_phi_osc_xsum`

Use the `peak_*.py` modules for peak-position extraction and the
`stress_*.py` modules for stress analysis. Measurement files are not part of
the repository. Set the environment variable `XRD_MEASUREMENT_ROOT` to the
local `Messung_V3` directory. If the variable is not set, the code looks for
`data/CuAl10Ni5Fe4/Messung_V3` below the repository root. Analysis outputs are
written to `Messung_V3/analysis_results`.
