# Stress Analysis Package

This directory contains the residual-stress evaluation code after the
exploratory notebook logic has been reduced to reusable modules.

The target workflow is:

1. read the peak-position CSV export
2. select accepted peak fits
3. convert fitted K-alpha1 peak positions to d-spacing
4. run the global weighted d-space plane-stress fit
5. export compact tables and optional PDF diagnostics

Module roles:

- `selection.py`: filtering accepted peak-position rows for stress analysis
- `d_spacing.py`: conversion from two-theta peak position to d-spacing and uncertainty
- `fit.py`: global weighted d-space plane-stress fit
- `plots.py`: diagnostic plots for the stress fit
- `result_set_export.py`: compact CSV/JSON result-set export

Run-specific decisions, such as which configs are processed, which selection
variants are evaluated and where the result set is written, are set in
`scripts/run_stress_analysis_batch.py`.

## Result-set source

The result-set export is organized around two concepts:

- `ResultSet`: one technical export directory. It can contain one analysis case
  or many cases.
- `AnalysisCase`: one physical stress result for
  `dataset_id + selection_label + stress_model`.

This keeps single-point runs and multi-point comparison runs in the same format.
The current runner writes result sets to:

```text
analysis_results/stress/result_sets/<result_set_id>/
```

Each result set contains four files:

- `stress_result_set.json`: schema version, provenance, case metadata,
  material constants, selection/filter settings and compact fit results.
- `stress_values.csv`: long table of stress quantities for overview and
  comparison plots.
- `peak_analysis_rows.csv`: selected peak rows with d-spacing, model fit and
  residual columns for fixed/free tensor fits.
- `phi_diagnostics.csv`: per-phi direct diagnostic stress values.

Stress fitting and result-set creation are performed by
`scripts/run_stress_analysis_batch.py`.

Run the current configured result-set export with:

```powershell
python -m scripts.run_stress_analysis_batch
```
