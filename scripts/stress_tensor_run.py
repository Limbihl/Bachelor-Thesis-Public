from __future__ import annotations

"""
Run a simple plane-stress analysis from exported peak positions.

Flow:
1) 2Theta -> d with propagated d uncertainty from center_two_theta_deg_std
2) weighted d vs sin^2(psi) fit per phi direction
3) simple d0 estimate from mean d-intercepts
4) strain and sigma_phi (with propagated uncertainties)
5) plane-stress tensor least-squares fit from sigma_phi
6) export figures to PDF and scalar/tabular results to JSON
"""

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from config import project_stress_analysis_settings
from math_and_physics_models import physics_models as phys


REQUIRED_COLUMNS = (
    "phi_deg",
    "psi_deg",
    "center_two_theta_deg",
    "center_two_theta_deg_std",
    "fit_status",
)


def _validate_required_columns(peak_positions_df: pd.DataFrame) -> None:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in peak_positions_df.columns]
    if missing_columns:
        raise ValueError(
            "Peak-position CSV is missing required columns: "
            + ", ".join(missing_columns)
            + ". Rerun the peak-position export with the current code."
        )


def _row_matches_ignored_angle_target(row: pd.Series) -> bool:
    phi_deg = float(row["phi_deg"])
    psi_deg = float(row["psi_deg"])
    tolerance_deg = project_stress_analysis_settings.ANGLE_MATCH_TOLERANCE_DEG
    return any(
        abs(phi_deg - target_phi_deg) <= tolerance_deg and abs(psi_deg - target_psi_deg) <= tolerance_deg
        for target_phi_deg, target_psi_deg in project_stress_analysis_settings.IGNORED_ANGLE_TARGETS
    )


def _load_peak_positions_dataframe(csv_path: str | Path) -> pd.DataFrame:
    resolved_csv_path = Path(csv_path)
    if not resolved_csv_path.exists():
        raise FileNotFoundError(f"Peak-position CSV not found: {resolved_csv_path}")

    peak_positions_df = pd.read_csv(resolved_csv_path)
    peak_positions_df.columns = peak_positions_df.columns.str.strip()
    _validate_required_columns(peak_positions_df)

    for column in ("phi_deg", "psi_deg", "center_two_theta_deg", "center_two_theta_deg_std"):
        peak_positions_df[column] = pd.to_numeric(peak_positions_df[column], errors="coerce")

    peak_positions_df = peak_positions_df.dropna(
        subset=("phi_deg", "psi_deg", "center_two_theta_deg", "center_two_theta_deg_std")
    )
    if peak_positions_df.empty:
        raise ValueError("Peak-position CSV contains no complete rows for stress analysis.")

    ignored_mask = peak_positions_df.apply(_row_matches_ignored_angle_target, axis=1)
    if project_stress_analysis_settings.EXCLUDE_FLAGGED_RESULTS:
        status_series = peak_positions_df["fit_status"].astype(str).str.lower()
        flagged_mask = status_series.str.contains("flagged", regex=False)
        peak_positions_df = peak_positions_df.loc[~ignored_mask & ~flagged_mask].copy()
    else:
        peak_positions_df = peak_positions_df.loc[~ignored_mask].copy()

    if peak_positions_df.empty:
        raise ValueError("All peak-position rows were filtered out by stress-analysis filters.")

    sort_order = np.lexsort(
        (
            np.sin(np.deg2rad(peak_positions_df["psi_deg"].to_numpy(dtype=float))) ** 2,
            peak_positions_df["phi_deg"].to_numpy(dtype=float),
        )
    )
    return peak_positions_df.iloc[sort_order].reset_index(drop=True)


def calculate_d_spacing_std_from_two_theta_std(
    two_theta_deg: np.ndarray,
    two_theta_std_deg: np.ndarray,
) -> np.ndarray:
    theta_rad = np.deg2rad(two_theta_deg / 2.0)
    d_spacing_angstrom = np.asarray(phys.calculate_d_from_theta(two_theta_deg), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_spacing_gradient = -d_spacing_angstrom * (1.0 / np.tan(theta_rad)) * (np.pi / 360.0)
    return np.abs(d_spacing_gradient) * two_theta_std_deg


def prepare_peak_analysis_dataframe(peak_positions_df: pd.DataFrame) -> pd.DataFrame:
    peak_analysis_df = peak_positions_df.copy()
    peak_analysis_df["phi_rad"] = np.deg2rad(peak_analysis_df["phi_deg"])
    peak_analysis_df["psi_rad"] = np.deg2rad(peak_analysis_df["psi_deg"])
    peak_analysis_df["sin2psi"] = np.sin(peak_analysis_df["psi_rad"]) ** 2
    peak_analysis_df["two_theta_deg"] = peak_analysis_df["center_two_theta_deg"]
    peak_analysis_df["two_theta_deg_std"] = peak_analysis_df["center_two_theta_deg_std"]
    peak_analysis_df["d_spacing_angstrom"] = phys.calculate_d_from_theta(
        peak_analysis_df["two_theta_deg"].to_numpy(dtype=float)
    )
    peak_analysis_df["d_spacing_std_angstrom"] = calculate_d_spacing_std_from_two_theta_std(
        peak_analysis_df["two_theta_deg"].to_numpy(dtype=float),
        peak_analysis_df["two_theta_deg_std"].to_numpy(dtype=float),
    )
    return peak_analysis_df


def linear_model(x: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return slope * x + intercept


def fit_linear_model(x: np.ndarray, y: np.ndarray, y_err: np.ndarray) -> dict[str, float | np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_err = np.asarray(y_err, dtype=float)

    valid_mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(y_err) & (y_err > 0)
    x = x[valid_mask]
    y = y[valid_mask]
    y_err = y_err[valid_mask]

    if len(x) < 2:
        raise ValueError("Need at least two valid points for a weighted linear fit.")

    initial_guess = np.polyfit(x, y, deg=1)
    popt, pcov = curve_fit(
        linear_model,
        x,
        y,
        p0=initial_guess,
        sigma=y_err,
        absolute_sigma=True,
    )

    slope, intercept = [float(value) for value in popt]
    variance_values = np.diag(pcov)
    variance_values = np.where(variance_values >= 0.0, variance_values, np.nan)
    slope_std, intercept_std = [float(value) for value in np.sqrt(variance_values)]

    y_fit = linear_model(x, slope, intercept)
    residuals = y - y_fit
    degrees_of_freedom = len(y) - len(popt)
    chi2_red = float(np.sum((residuals / y_err) ** 2) / degrees_of_freedom) if degrees_of_freedom > 0 else float("nan")

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {
        "slope": slope,
        "intercept": intercept,
        "slope_std": slope_std,
        "intercept_std": intercept_std,
        "chi2_red": chi2_red,
        "r_squared": r_squared,
    }


def fit_d_spacing_vs_sin2psi_by_phi(peak_analysis_df: pd.DataFrame) -> pd.DataFrame:
    fit_rows: list[dict[str, float | int]] = []
    for phi_deg, phi_group_df in peak_analysis_df.groupby("phi_deg", sort=True):
        phi_group_df = phi_group_df.sort_values("sin2psi")
        fit_result = fit_linear_model(
            x=phi_group_df["sin2psi"].to_numpy(dtype=float),
            y=phi_group_df["d_spacing_angstrom"].to_numpy(dtype=float),
            y_err=phi_group_df["d_spacing_std_angstrom"].to_numpy(dtype=float),
        )
        fit_rows.append(
            {
                "phi_deg": float(phi_deg),
                "n_points": int(len(phi_group_df)),
                "d_spacing_slope_angstrom": float(fit_result["slope"]),
                "d_spacing_slope_std_angstrom": float(fit_result["slope_std"]),
                "d_spacing_intercept_angstrom": float(fit_result["intercept"]),
                "d_spacing_intercept_std_angstrom": float(fit_result["intercept_std"]),
                "chi2_red": float(fit_result["chi2_red"]),
                "r_squared": float(fit_result["r_squared"]),
            }
        )
    return pd.DataFrame(fit_rows).sort_values("phi_deg").reset_index(drop=True)


def estimate_stress_free_d_spacing_from_intercepts(d_spacing_fit_by_phi_df: pd.DataFrame) -> float:
    return float(d_spacing_fit_by_phi_df["d_spacing_intercept_angstrom"].mean())


def add_strain_and_sigma_phi_columns(
    peak_analysis_df: pd.DataFrame,
    d_spacing_fit_by_phi_df: pd.DataFrame,
    stress_free_d_spacing_angstrom: float,
    half_s2_hkl: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    peak_analysis_df = peak_analysis_df.copy()
    d_spacing_fit_by_phi_df = d_spacing_fit_by_phi_df.copy()

    peak_analysis_df["strain"] = (
        peak_analysis_df["d_spacing_angstrom"] - stress_free_d_spacing_angstrom
    ) / stress_free_d_spacing_angstrom
    peak_analysis_df["strain_std"] = peak_analysis_df["d_spacing_std_angstrom"] / stress_free_d_spacing_angstrom

    d_spacing_fit_by_phi_df["strain_intercept"] = (
        d_spacing_fit_by_phi_df["d_spacing_intercept_angstrom"] - stress_free_d_spacing_angstrom
    ) / stress_free_d_spacing_angstrom
    d_spacing_fit_by_phi_df["strain_intercept_std"] = (
        d_spacing_fit_by_phi_df["d_spacing_intercept_std_angstrom"] / stress_free_d_spacing_angstrom
    )
    d_spacing_fit_by_phi_df["strain_slope"] = (
        d_spacing_fit_by_phi_df["d_spacing_slope_angstrom"] / stress_free_d_spacing_angstrom
    )
    d_spacing_fit_by_phi_df["strain_slope_std"] = (
        d_spacing_fit_by_phi_df["d_spacing_slope_std_angstrom"] / stress_free_d_spacing_angstrom
    )
    d_spacing_fit_by_phi_df["sigma_phi_MPa"] = d_spacing_fit_by_phi_df["strain_slope"] / half_s2_hkl
    d_spacing_fit_by_phi_df["sigma_phi_std_MPa"] = d_spacing_fit_by_phi_df["strain_slope_std"] / abs(half_s2_hkl)

    return peak_analysis_df, d_spacing_fit_by_phi_df


def solve_plane_stress_tensor_from_sigma_phi(sigma_phi_by_phi_df: pd.DataFrame) -> dict[str, float | np.ndarray]:
    phi_rad = np.deg2rad(sigma_phi_by_phi_df["phi_deg"].to_numpy(dtype=float))
    sigma_phi = sigma_phi_by_phi_df["sigma_phi_MPa"].to_numpy(dtype=float)

    design_matrix = np.column_stack(
        [
            np.cos(phi_rad) ** 2,
            np.sin(phi_rad) ** 2,
            2 * np.sin(phi_rad) * np.cos(phi_rad),
        ]
    )

    coefficients, residuals, rank, singular_values = np.linalg.lstsq(design_matrix, sigma_phi, rcond=None)
    sigma11, sigma22, tau12 = [float(value) for value in coefficients]
    sigma_phi_fit = design_matrix @ coefficients

    return {
        "sigma11_MPa": sigma11,
        "sigma22_MPa": sigma22,
        "tau12_MPa": tau12,
        "phi_deg": sigma_phi_by_phi_df["phi_deg"].to_numpy(dtype=float),
        "sigma_phi_fit_MPa": sigma_phi_fit,
        "sigma_phi_residual_MPa": sigma_phi - sigma_phi_fit,
        "rank": int(rank),
        "residual_sum_squares": float(residuals[0]) if len(residuals) else float("nan"),
        "singular_values": singular_values,
    }


def _create_d_spacing_figure(peak_analysis_df: pd.DataFrame, d_spacing_fit_by_phi_df: pd.DataFrame):
    phi_values = sorted(peak_analysis_df["phi_deg"].unique())
    n_cols = 3
    n_rows = max(1, math.ceil(len(phi_values) / n_cols))
    figure, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    flat_axes = axes.ravel()

    for axis, phi_deg in zip(flat_axes, phi_values):
        phi_group_df = peak_analysis_df[peak_analysis_df["phi_deg"] == phi_deg].sort_values("sin2psi")
        x = phi_group_df["sin2psi"].to_numpy(dtype=float)
        y = phi_group_df["d_spacing_angstrom"].to_numpy(dtype=float)
        y_std = phi_group_df["d_spacing_std_angstrom"].to_numpy(dtype=float)
        fit_row = d_spacing_fit_by_phi_df[d_spacing_fit_by_phi_df["phi_deg"] == phi_deg].iloc[0]
        x_fit = np.linspace(float(x.min()), float(x.max()), 200)
        y_fit = linear_model(
            x_fit,
            float(fit_row["d_spacing_slope_angstrom"]),
            float(fit_row["d_spacing_intercept_angstrom"]),
        )
        axis.errorbar(x, y, yerr=y_std, fmt="o", capsize=3)
        axis.plot(x_fit, y_fit, "--")
        axis.set_title(f"phi = {phi_deg:.0f} deg")
        axis.grid(True, alpha=0.3)

    for axis in flat_axes[len(phi_values) :]:
        axis.set_visible(False)
    for axis in flat_axes:
        axis.tick_params(labelleft=True, labelbottom=True)
    for axis in flat_axes[-n_cols:]:
        axis.set_xlabel(r"$\sin^2\psi$")
    for axis in flat_axes[::n_cols]:
        axis.set_ylabel(r"$d$ [$\AA$]")

    figure.suptitle("d-spacing vs sin^2(psi) (weighted by d uncertainty)", fontsize=13)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return figure


def _create_strain_figure(peak_analysis_df: pd.DataFrame, d_spacing_fit_by_phi_df: pd.DataFrame):
    phi_values = sorted(peak_analysis_df["phi_deg"].unique())
    n_cols = 3
    n_rows = max(1, math.ceil(len(phi_values) / n_cols))
    figure, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(5 * n_cols, 4 * n_rows),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    flat_axes = axes.ravel()

    for axis, phi_deg in zip(flat_axes, phi_values):
        phi_group_df = peak_analysis_df[peak_analysis_df["phi_deg"] == phi_deg].sort_values("sin2psi")
        x = phi_group_df["sin2psi"].to_numpy(dtype=float)
        y = phi_group_df["strain"].to_numpy(dtype=float)
        y_std = phi_group_df["strain_std"].to_numpy(dtype=float)
        fit_row = d_spacing_fit_by_phi_df[d_spacing_fit_by_phi_df["phi_deg"] == phi_deg].iloc[0]
        x_fit = np.linspace(float(x.min()), float(x.max()), 200)
        y_fit = linear_model(
            x_fit,
            float(fit_row["strain_slope"]),
            float(fit_row["strain_intercept"]),
        )
        axis.errorbar(x, y, yerr=y_std, fmt="o", capsize=3)
        axis.plot(x_fit, y_fit, "--")
        axis.set_title(f"phi = {phi_deg:.0f} deg")
        axis.grid(True, alpha=0.3)

    for axis in flat_axes[len(phi_values) :]:
        axis.set_visible(False)
    for axis in flat_axes:
        axis.tick_params(labelleft=True, labelbottom=True)
    for axis in flat_axes[-n_cols:]:
        axis.set_xlabel(r"$\sin^2\psi$")
    for axis in flat_axes[::n_cols]:
        axis.set_ylabel(r"$\varepsilon$")

    figure.suptitle("strain vs sin^2(psi)", fontsize=13)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return figure


def _create_sigma_phi_figure(
    d_spacing_fit_by_phi_df: pd.DataFrame,
    plane_stress_tensor_result: dict[str, float | np.ndarray],
):
    figure, axis = plt.subplots(figsize=(8.5, 5.0))
    axis.errorbar(
        d_spacing_fit_by_phi_df["phi_deg"],
        d_spacing_fit_by_phi_df["sigma_phi_MPa"],
        yerr=d_spacing_fit_by_phi_df["sigma_phi_std_MPa"],
        fmt="o",
        capsize=4,
        label=r"estimated $\sigma_\phi$",
    )
    axis.plot(
        np.asarray(plane_stress_tensor_result["phi_deg"], dtype=float),
        np.asarray(plane_stress_tensor_result["sigma_phi_fit_MPa"], dtype=float),
        "-",
        label="plane-stress tensor fit",
    )
    axis.set_xlabel(r"$\phi$ [deg]")
    axis.set_ylabel(r"$\sigma_\phi$ [MPa]")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.suptitle("Directional stress and plane-stress tensor fit", fontsize=13)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return figure


def _create_summary_figure(
    d_spacing_fit_by_phi_df: pd.DataFrame,
    plane_stress_tensor_result: dict[str, float | np.ndarray],
    stress_free_d_spacing_angstrom: float,
):
    figure, axis = plt.subplots(figsize=(8.5, 6.0))
    axis.axis("off")

    summary_lines = [
        f"Stress-analysis label: {project_stress_analysis_settings.STRESS_ANALYSIS_LABEL}",
        f"Input CSV: {project_stress_analysis_settings.PEAK_POSITIONS_CSV_PATH}",
        f"Rows used: {len(d_spacing_fit_by_phi_df)} phi groups",
        f"Simple d0 estimate [A]: {stress_free_d_spacing_angstrom:.6f}",
        f"sigma11 [MPa]: {float(plane_stress_tensor_result['sigma11_MPa']):.3f}",
        f"sigma22 [MPa]: {float(plane_stress_tensor_result['sigma22_MPa']):.3f}",
        f"tau12 [MPa]: {float(plane_stress_tensor_result['tau12_MPa']):.3f}",
        f"LSQ rank: {int(plane_stress_tensor_result['rank'])}",
        f"Residual sum of squares: {float(plane_stress_tensor_result['residual_sum_squares']):.6g}",
    ]
    axis.text(
        0.03,
        0.97,
        "\n".join(summary_lines),
        va="top",
        ha="left",
        fontsize=10,
        family="monospace",
    )

    table_columns = [
        "phi_deg",
        "d_spacing_slope_angstrom",
        "d_spacing_slope_std_angstrom",
        "sigma_phi_MPa",
        "sigma_phi_std_MPa",
    ]
    table_df = d_spacing_fit_by_phi_df[table_columns].copy()
    table_df = table_df.round(6)
    table = axis.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="lower left",
        cellLoc="center",
        colLoc="center",
        bbox=[0.03, 0.03, 0.94, 0.48],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)

    figure.suptitle("Plane-stress analysis summary", fontsize=13)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return figure


def _write_pdf_report(
    output_pdf_path: str | Path,
    peak_analysis_df: pd.DataFrame,
    d_spacing_fit_by_phi_df: pd.DataFrame,
    plane_stress_tensor_result: dict[str, float | np.ndarray],
    stress_free_d_spacing_angstrom: float,
) -> Path:
    resolved_output_pdf_path = Path(output_pdf_path)
    resolved_output_pdf_path.parent.mkdir(parents=True, exist_ok=True)

    summary_figure = _create_summary_figure(
        d_spacing_fit_by_phi_df,
        plane_stress_tensor_result,
        stress_free_d_spacing_angstrom,
    )
    d_spacing_figure = _create_d_spacing_figure(peak_analysis_df, d_spacing_fit_by_phi_df)
    strain_figure = _create_strain_figure(peak_analysis_df, d_spacing_fit_by_phi_df)
    sigma_phi_figure = _create_sigma_phi_figure(d_spacing_fit_by_phi_df, plane_stress_tensor_result)

    with PdfPages(resolved_output_pdf_path) as pdf:
        pdf.savefig(summary_figure)
        pdf.savefig(d_spacing_figure)
        pdf.savefig(strain_figure)
        pdf.savefig(sigma_phi_figure)

    for figure in (summary_figure, d_spacing_figure, strain_figure, sigma_phi_figure):
        plt.close(figure)

    return resolved_output_pdf_path


def _to_serializable_number(value: float) -> float | None:
    if np.isfinite(value):
        return float(value)
    return None


def _write_json_results(
    output_json_path: str | Path,
    d_spacing_fit_by_phi_df: pd.DataFrame,
    plane_stress_tensor_result: dict[str, float | np.ndarray],
    stress_free_d_spacing_angstrom: float,
) -> Path:
    resolved_output_json_path = Path(output_json_path)
    resolved_output_json_path.parent.mkdir(parents=True, exist_ok=True)

    fit_rows = []
    for row in d_spacing_fit_by_phi_df.to_dict(orient="records"):
        fit_rows.append(
            {
                key: _to_serializable_number(float(value))
                if isinstance(value, (float, np.floating))
                else int(value)
                if isinstance(value, (int, np.integer))
                else value
                for key, value in row.items()
            }
        )

    payload = {
        "stress_analysis_label": project_stress_analysis_settings.STRESS_ANALYSIS_LABEL,
        "peak_positions_csv_path": str(project_stress_analysis_settings.PEAK_POSITIONS_CSV_PATH),
        "stress_model": project_stress_analysis_settings.STRESS_MODEL,
        "stress_free_d_spacing_angstrom": _to_serializable_number(stress_free_d_spacing_angstrom),
        "tensor": {
            "sigma11_MPa": _to_serializable_number(float(plane_stress_tensor_result["sigma11_MPa"])),
            "sigma22_MPa": _to_serializable_number(float(plane_stress_tensor_result["sigma22_MPa"])),
            "tau12_MPa": _to_serializable_number(float(plane_stress_tensor_result["tau12_MPa"])),
            "rank": int(plane_stress_tensor_result["rank"]),
            "residual_sum_squares": _to_serializable_number(
                float(plane_stress_tensor_result["residual_sum_squares"])
            ),
            "singular_values": [
                _to_serializable_number(float(value))
                for value in np.asarray(plane_stress_tensor_result["singular_values"], dtype=float)
            ],
        },
        "sigma_phi_by_phi": fit_rows,
    }

    with resolved_output_json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    return resolved_output_json_path


def run_stress_analysis() -> tuple[Path, Path]:
    peak_positions_df = _load_peak_positions_dataframe(project_stress_analysis_settings.PEAK_POSITIONS_CSV_PATH)
    peak_analysis_df = prepare_peak_analysis_dataframe(peak_positions_df)
    d_spacing_fit_by_phi_df = fit_d_spacing_vs_sin2psi_by_phi(peak_analysis_df)
    stress_free_d_spacing_angstrom = estimate_stress_free_d_spacing_from_intercepts(d_spacing_fit_by_phi_df)
    peak_analysis_df, d_spacing_fit_by_phi_df = add_strain_and_sigma_phi_columns(
        peak_analysis_df=peak_analysis_df,
        d_spacing_fit_by_phi_df=d_spacing_fit_by_phi_df,
        stress_free_d_spacing_angstrom=stress_free_d_spacing_angstrom,
        half_s2_hkl=0.5 * project_stress_analysis_settings.S2_hkl,
    )
    plane_stress_tensor_result = solve_plane_stress_tensor_from_sigma_phi(d_spacing_fit_by_phi_df)

    pdf_output_path = _write_pdf_report(
        output_pdf_path=project_stress_analysis_settings.OUTPUT_PDF,
        peak_analysis_df=peak_analysis_df,
        d_spacing_fit_by_phi_df=d_spacing_fit_by_phi_df,
        plane_stress_tensor_result=plane_stress_tensor_result,
        stress_free_d_spacing_angstrom=stress_free_d_spacing_angstrom,
    )
    json_output_path = _write_json_results(
        output_json_path=project_stress_analysis_settings.OUTPUT_JSON,
        d_spacing_fit_by_phi_df=d_spacing_fit_by_phi_df,
        plane_stress_tensor_result=plane_stress_tensor_result,
        stress_free_d_spacing_angstrom=stress_free_d_spacing_angstrom,
    )
    return pdf_output_path, json_output_path


def main() -> None:
    pdf_output_path, json_output_path = run_stress_analysis()
    print(f"PDF written: {pdf_output_path}")
    print(f"JSON written: {json_output_path}")


if __name__ == "__main__":
    main()
