from __future__ import annotations

"""
Plot compact sin^2(psi) diagnostics from an exported peak-position CSV.

The input CSV is expected to be written by core_pipeline_manager.export_peak_positions_csv.
This script intentionally reads only the CSV export, not the nested run state.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from config.cu_al10ni5fe4_v3.stress_y_m1_static_fixed_roi import PEAK_POSITIONS_CSV_PATH
from pipeline import quality_flag_filtering


# Export created by scripts/run_peak_positions.py. Change the imported stress
# configuration above to inspect another measurement position.

# None writes the PDF next to the CSV.
PDF_OUTPUT_PATH: str | None = None

# Rows matching these filters are removed before plotting and before calculating
# the phi-group mean used for Delta 2Theta_Ka1.
# Quality filtering checks only these flag names. Leave peak-shape-only flags
# out of this set when they should stay visible in the overview.
FILTER_BY_QUALITY_FLAGS = True
EXCLUDE_ALL_QUALITY_FLAGS = False  # True excludes every row with any quality flag.
EXCLUDED_QUALITY_FLAGS = {
    "fit_rmse_high_relative",
    "fit_rmse_high_absolute",
    "fit_ka1_two_theta_near_left_roi_edge",
    "fit_ka1_two_theta_near_right_roi_edge",
    "fit_ka1_two_theta_far_from_roi_reference",
    "fit_parameter_ka1_two_theta_deg_std_high_absolute",
    "fit_parameter_ka1_two_theta_deg_std_not_finite",
    "fit_parameter_ka1_two_theta_deg_relative_std_not_evaluable",
    "fit_parameter_ka1_two_theta_deg_std_high_relative",
}
IGNORED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
ANGLE_MATCH_TOLERANCE_DEG = 1e-3


REQUIRED_COLUMNS = (
    "phi_deg",
    "psi_deg",
    "ka1_two_theta_deg",
    "fwhm_deg",
    "ka1_integral_intensity_counts_deg",
    "background_at_x0",
    "amplitude",
    "relative_rmse",
    "quality_flags",
)


@dataclass(frozen=True)
class Sin2PsiDiagnosticTable:
    phi_deg: np.ndarray
    psi_deg: np.ndarray
    sin2psi: np.ndarray
    delta_ka1_two_theta_deg: np.ndarray
    fwhm_deg: np.ndarray
    ka1_integral_intensity_counts_deg: np.ndarray
    background_at_x0: np.ndarray
    amplitude: np.ndarray
    relative_rmse: np.ndarray


@dataclass(frozen=True)
class DiagnosticMetric:
    values: np.ndarray
    ylabel: str
    title: str


def _parse_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _validate_required_columns(fieldnames: list[str] | None) -> None:
    if fieldnames is None:
        raise ValueError("Peak-position CSV has no header row.")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in fieldnames]
    if missing_columns:
        raise ValueError(
            "Peak-position CSV is missing required columns: "
            + ", ".join(missing_columns)
            + ". Rerun the peak-position export with the current code."
        )


def _calculate_sin2psi(psi_deg: np.ndarray) -> np.ndarray:
    return np.sin(np.deg2rad(psi_deg)) ** 2


def _row_matches_ignored_angle_target(row: dict[str, str]) -> bool:
    phi_deg = _parse_float(row.get("phi_deg"))
    psi_deg = _parse_float(row.get("psi_deg"))
    if not np.isfinite(phi_deg) or not np.isfinite(psi_deg):
        return False

    return any(
        abs(phi_deg - target_phi_deg) <= ANGLE_MATCH_TOLERANCE_DEG
        and abs(psi_deg - target_psi_deg) <= ANGLE_MATCH_TOLERANCE_DEG
        for target_phi_deg, target_psi_deg in IGNORED_ANGLE_TARGETS
    )


def _row_is_ignored(row: dict[str, str]) -> bool:
    return _row_matches_ignored_angle_target(row) or (
        FILTER_BY_QUALITY_FLAGS
        and quality_flag_filtering.row_has_excluded_quality_flag(
            row.get("quality_flags"),
            EXCLUDED_QUALITY_FLAGS,
            exclude_all_quality_flags=EXCLUDE_ALL_QUALITY_FLAGS,
        )
    )


def _calculate_delta_to_phi_mean(
    phi_deg: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    delta_values = np.full(values.shape, np.nan, dtype=float)
    for phi_value in np.unique(phi_deg):
        phi_mask = phi_deg == phi_value
        delta_values[phi_mask] = values[phi_mask] - float(np.nanmean(values[phi_mask]))
    return delta_values


def _load_peak_positions_csv(csv_path: str | Path) -> Sin2PsiDiagnosticTable:
    resolved_csv_path = Path(csv_path)
    if not resolved_csv_path.exists():
        raise FileNotFoundError(f"Peak-position CSV not found: {resolved_csv_path}")

    rows: list[dict[str, str]] = []
    with resolved_csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _validate_required_columns(reader.fieldnames)
        rows = [row for row in reader if not _row_is_ignored(row)]

    if not rows:
        raise ValueError("All peak-position CSV rows were ignored by the diagnostic filters.")

    phi_deg = np.array([_parse_float(row["phi_deg"]) for row in rows], dtype=float)
    psi_deg = np.array([_parse_float(row["psi_deg"]) for row in rows], dtype=float)
    ka1_two_theta_deg = np.array([_parse_float(row["ka1_two_theta_deg"]) for row in rows], dtype=float)
    fwhm_deg = np.array([_parse_float(row["fwhm_deg"]) for row in rows], dtype=float)
    ka1_integral_intensity_counts_deg = np.array(
        [_parse_float(row["ka1_integral_intensity_counts_deg"]) for row in rows],
        dtype=float,
    )
    background_at_x0 = np.array([_parse_float(row["background_at_x0"]) for row in rows], dtype=float)
    amplitude = np.array([_parse_float(row["amplitude"]) for row in rows], dtype=float)
    relative_rmse = np.array([_parse_float(row["relative_rmse"]) for row in rows], dtype=float)

    valid_mask = (
        np.isfinite(phi_deg)
        & np.isfinite(psi_deg)
        & np.isfinite(ka1_two_theta_deg)
        & np.isfinite(fwhm_deg)
        & np.isfinite(ka1_integral_intensity_counts_deg)
        & np.isfinite(background_at_x0)
        & np.isfinite(amplitude)
        & np.isfinite(relative_rmse)
    )
    if not np.any(valid_mask):
        raise ValueError("Peak-position CSV contains no complete diagnostic rows.")

    phi_deg = phi_deg[valid_mask]
    psi_deg = psi_deg[valid_mask]
    ka1_two_theta_deg = ka1_two_theta_deg[valid_mask]
    sort_order = np.lexsort((_calculate_sin2psi(psi_deg), phi_deg))

    phi_deg = phi_deg[sort_order]
    psi_deg = psi_deg[sort_order]
    ka1_two_theta_deg = ka1_two_theta_deg[sort_order]
    return Sin2PsiDiagnosticTable(
        phi_deg=phi_deg,
        psi_deg=psi_deg,
        sin2psi=_calculate_sin2psi(psi_deg),
        delta_ka1_two_theta_deg=_calculate_delta_to_phi_mean(phi_deg, ka1_two_theta_deg),
        fwhm_deg=fwhm_deg[valid_mask][sort_order],
        ka1_integral_intensity_counts_deg=ka1_integral_intensity_counts_deg[valid_mask][sort_order],
        background_at_x0=background_at_x0[valid_mask][sort_order],
        amplitude=amplitude[valid_mask][sort_order],
        relative_rmse=relative_rmse[valid_mask][sort_order],
    )


def _resolve_pdf_output_path(csv_path: str | Path) -> Path:
    if PDF_OUTPUT_PATH is not None:
        return Path(PDF_OUTPUT_PATH)

    resolved_csv_path = Path(csv_path)
    csv_stem = resolved_csv_path.stem
    return resolved_csv_path.with_name(f"{csv_stem}__sin2psi_diagnostics.pdf")


def _build_diagnostic_metrics(table: Sin2PsiDiagnosticTable) -> list[DiagnosticMetric]:
    return [
        DiagnosticMetric(
            values=table.delta_ka1_two_theta_deg,
            ylabel="Delta 2Theta_Ka1 to phi mean [deg]",
            title="Kalpha1 position",
        ),
        DiagnosticMetric(values=table.fwhm_deg, ylabel="FWHM [deg]", title="FWHM"),
        DiagnosticMetric(
            values=table.ka1_integral_intensity_counts_deg,
            ylabel="Kalpha1 integral intensity [counts deg]",
            title="Integral intensity",
        ),
        DiagnosticMetric(
            values=table.background_at_x0,
            ylabel="Background at x0 [counts]",
            title="Background",
        ),
        DiagnosticMetric(values=table.amplitude, ylabel="Amplitude [counts]", title="Max intensity"),
        DiagnosticMetric(values=table.relative_rmse, ylabel="Relative RMSE", title="Fit quality"),
    ]


def _plot_metric_by_phi(axis, table: Sin2PsiDiagnosticTable, metric: DiagnosticMetric) -> None:
    phi_values = np.unique(table.phi_deg)
    color_map = plt.get_cmap("tab10", len(phi_values))

    for phi_index, phi_value in enumerate(phi_values):
        phi_mask = table.phi_deg == phi_value
        axis.plot(
            table.sin2psi[phi_mask],
            metric.values[phi_mask],
            marker="o",
            linestyle="-",
            linewidth=1.2,
            markersize=4,
            color=color_map(phi_index),
            label=f"phi={phi_value:.3f} deg",
        )

    axis.set_title(metric.title)
    axis.set_xlabel("sin^2(psi)")
    axis.set_ylabel(metric.ylabel)
    axis.grid(True, alpha=0.3)


def _write_sin2psi_diagnostics_pdf(
    table: Sin2PsiDiagnosticTable,
    output_path: str | Path,
) -> None:
    resolved_output_path = Path(output_path)
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(3, 2, figsize=(12.0, 12.0), squeeze=False)
    metrics = _build_diagnostic_metrics(table)
    for axis, metric in zip(axes.flatten(), metrics):
        _plot_metric_by_phi(axis, table, metric)

    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(len(labels), 4),
        fontsize=8,
        frameon=True,
        bbox_to_anchor=(0.5, 0.955),
    )
    figure.suptitle("sin^2(psi) peak-position diagnostics", fontsize=14, y=0.995)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))

    with PdfPages(resolved_output_path) as pdf:
        pdf.savefig(figure)
    plt.close(figure)


def main() -> None:
    table = _load_peak_positions_csv(PEAK_POSITIONS_CSV_PATH)
    output_path = _resolve_pdf_output_path(PEAK_POSITIONS_CSV_PATH)
    _write_sin2psi_diagnostics_pdf(table, output_path)
    print(f"PDF written: {output_path}")


if __name__ == "__main__":
    main()
