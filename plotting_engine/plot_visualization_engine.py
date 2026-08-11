from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import PeakFitResult, ScanFitDefinition
from pipeline import quality_flag_filtering

"""
Shared plotting engine for previews and fit-related visualizations.

This module only handles non-interactive visualization. It is meant to be the
common plotting layer that different scripts and pipeline stages can reuse. The
actual fitting stays in `peak_fitting_engine.py`, and the interactive manual review stays
in `visual_picker.py`.
"""


@dataclass(frozen=True)
class PeakFitOverviewTable:
    phi_deg: np.ndarray
    psi_deg: np.ndarray
    sin2psi: np.ndarray
    ka1_two_theta_deg: np.ndarray
    ka1_two_theta_deg_std: np.ndarray
    fwhm_deg: np.ndarray
    ka1_integral_intensity_counts_deg: np.ndarray
    background_at_x0: np.ndarray
    relative_rmse: np.ndarray


@dataclass(frozen=True)
class DiagnosticMetric:
    values: np.ndarray
    ylabel: str
    title: str


PHI_PLOT_STYLES = {
    -90.0: {"color": "#0072B2", "marker": "o", "linestyle": "-"},
    -45.0: {"color": "#D55E00", "marker": "s", "linestyle": "--"},
    0.0: {"color": "#009E73", "marker": "^", "linestyle": "-."},
    45.0: {"color": "#CC79A7", "marker": "D", "linestyle": ":"},
    90.0: {"color": "#000000", "marker": "P", "linestyle": "-"},
}
FALLBACK_PHI_COLORS = ["#56B4E9", "#E69F00", "#999999", "#F0E442", "#A6761D"]
FALLBACK_PHI_MARKERS = ["v", "X", "*", "<", ">"]
FALLBACK_PHI_LINESTYLES = ["--", "-.", ":", "-"]


def get_phi_plot_style(phi_deg: float, fallback_index: int = 0) -> dict[str, object]:
    phi_key = round(float(phi_deg), 6)
    for configured_phi_deg, style in PHI_PLOT_STYLES.items():
        if abs(phi_key - configured_phi_deg) <= 1e-6:
            return dict(style)

    return {
        "color": FALLBACK_PHI_COLORS[fallback_index % len(FALLBACK_PHI_COLORS)],
        "marker": FALLBACK_PHI_MARKERS[fallback_index % len(FALLBACK_PHI_MARKERS)],
        "linestyle": FALLBACK_PHI_LINESTYLES[fallback_index % len(FALLBACK_PHI_LINESTYLES)],
    }


def _compose_figure_title(base_title: str, run_display_name: str | None = None) -> str:
    if run_display_name is None:
        return base_title
    return f"run={run_display_name}\n{base_title}"


def plot_scan_preview(
    ax,
    two_theta_deg: np.ndarray,
    intensity_counts: np.ndarray,
    title: str,
) -> None:
    # Small helper so preview plots can be reused in single plots and galleries.
    ax.scatter(two_theta_deg, intensity_counts, s=4, color="black", alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("2Theta [deg]")
    ax.set_ylabel("Intensity [counts]")
    ax.grid(True, alpha=0.3)


def preview_scan_data(
    two_theta_deg: np.ndarray,
    intensity_counts: np.ndarray,
    filename: str = "Data Preview",
    block: bool = True,
) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    plot_scan_preview(axis, two_theta_deg, intensity_counts, title=f"Preview: {filename}")
    figure.tight_layout()
    plt.show(block=block)


def show_preview_gallery(
    scan_references: Iterable["core_pipeline_manager.ScanReference"],
    peak_label: str,
    run_display_name: str | None = None,
    columns: int = 3,
    max_plots_per_figure: int = 9,
) -> None:
    # Group by phi so neighboring subplots are physically easier to compare.
    sorted_scan_references = sorted(scan_references, key=lambda ref: (ref.phi_deg, ref.psi_deg))
    if not sorted_scan_references:
        return

    scan_references_by_phi: dict[float, list["core_pipeline_manager.ScanReference"]] = {}
    for scan_reference in sorted_scan_references:
        scan_references_by_phi.setdefault(scan_reference.phi_deg, []).append(scan_reference)

    for phi_deg, scan_references_for_phi in scan_references_by_phi.items():
        total_pages = math.ceil(len(scan_references_for_phi) / max_plots_per_figure)
        for page_start in range(0, len(scan_references_for_phi), max_plots_per_figure):
            page_scan_references = scan_references_for_phi[page_start : page_start + max_plots_per_figure]
            subplot_count = len(page_scan_references)
            subplot_columns = min(columns, subplot_count)
            subplot_rows = math.ceil(subplot_count / subplot_columns)

            figure, axes = plt.subplots(
                subplot_rows,
                subplot_columns,
                figsize=(5 * subplot_columns, 3.8 * subplot_rows),
                squeeze=False,
            )
            flat_axes = axes.flatten()
            page_number = page_start // max_plots_per_figure + 1
            figure.suptitle(
                _compose_figure_title(
                    f"{peak_label} preview | phi={phi_deg:.3f} deg | page {page_number}/{total_pages}",
                    run_display_name,
                ),
                fontsize=13,
            )

            for axis, scan_reference in zip(flat_axes, page_scan_references):
                scan_two_theta_deg, scan_intensity_counts = peak_fitting_engine.load_scan_csv(scan_reference.csv_path)
                subplot_title = (
                    f"psi={scan_reference.psi_deg:.3f} deg\n"
                    f"{Path(scan_reference.csv_file).name}"
                )
                plot_scan_preview(
                    axis,
                    scan_two_theta_deg,
                    scan_intensity_counts,
                    title=subplot_title,
                )

            for axis in flat_axes[subplot_count:]:
                axis.set_visible(False)

            figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.92 if run_display_name else 0.95))

    plt.show(block=True)


def plot_fit_overlay(
    ax,
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    title: str,
) -> None:
    # Compact fit view for galleries: data + fit components, no separate residual axis.
    ax.scatter(
        result.roi_two_theta_deg,
        result.roi_intensity_counts,
        s=10,
        color="black",
        alpha=0.6,
        label="ROI data",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.fitted_intensity_counts,
        color="red",
        linewidth=1.8,
        label="Doublet fit",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.ka1_component_intensity_counts,
        color="green",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha1",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.ka2_component_intensity_counts,
        color="blue",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha2",
    )
    ax.set_title(title)
    ax.set_xlabel("2Theta [deg]")
    ax.set_ylabel("Intensity [counts]")
    ax.grid(True, alpha=0.3)

    info_text = (
        f"2Theta_Ka1={result.ka1_two_theta_deg:.4f}\n"
        f"FWHM={result.fwhm_deg:.4f}\n"
        f"RMSE={result.rmse:.4f}"
    )
    if result.quality_flags:
        info_text += f"\nFlags={','.join(result.quality_flags)}"
    ax.text(
        0.02,
        0.98,
        info_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )


def plot_residual_axis(
    ax,
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    show_xlabel: bool = True,
    x_padding_deg: float = 0.0,
) -> None:
    residuals = result.residuals
    ax.scatter(result.roi_two_theta_deg, residuals, s=10, color="blue", alpha=0.6)
    ax.axhline(0.0, color="black", linestyle="-", linewidth=1)
    ax.set_ylabel("Residuals")
    if show_xlabel:
        ax.set_xlabel("2Theta [deg]")
    ax.grid(True, alpha=0.3)

    roi_lower_bound_deg = fit_definition.roi.min_two_theta_deg
    roi_upper_bound_deg = fit_definition.roi.max_two_theta_deg
    ax.set_xlim(roi_lower_bound_deg - x_padding_deg, roi_upper_bound_deg + x_padding_deg)

    if residuals.size:
        max_abs_residual = float(np.max(np.abs(residuals)))
        if max_abs_residual <= 0.0:
            max_abs_residual = 1.0
        ax.set_ylim(-1.1 * max_abs_residual, 1.1 * max_abs_residual)


def _plot_fit_detail_axis(ax, fit_definition: ScanFitDefinition, result: PeakFitResult) -> None:
    ax.scatter(
        result.roi_two_theta_deg,
        result.roi_intensity_counts,
        s=15,
        color="black",
        alpha=0.6,
        label="ROI data",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.fitted_intensity_counts,
        color="red",
        linewidth=2,
        label="Doublet fit",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.ka1_component_intensity_counts,
        color="green",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha1",
    )
    ax.plot(
        result.roi_two_theta_deg,
        result.ka2_component_intensity_counts,
        color="blue",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha2",
    )
    ax.axvline(
        fit_definition.roi.reference_center_deg,
        color="purple",
        linestyle=":",
        linewidth=1,
        alpha=0.8,
        label=f"ROI ref ({peak_fitting_engine.format_roi_source_label(fit_definition.roi.source)})",
    )
    if abs(fit_definition.parameters.ka1_two_theta_deg.value - fit_definition.roi.reference_center_deg) > 1e-12:
        ax.axvline(
            fit_definition.parameters.ka1_two_theta_deg.value,
            color="orange",
            linestyle="--",
            linewidth=1,
            alpha=0.8,
            label=f"Initial guess ({peak_fitting_engine.summarize_parameter_value_sources(fit_definition.parameters)})",
        )

    ax.set_ylabel("Intensity [counts]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(
        f"2Theta_Ka1={result.ka1_two_theta_deg:.4f} deg, "
        f"FWHM={result.fwhm_deg:.4f} deg, "
        f"RMSE={result.rmse:.4f}, relRMSE={result.relative_rmse:.3f}"
    )

    info_lines = [
        f"Parameter value source: {peak_fitting_engine.summarize_parameter_value_sources(fit_definition.parameters)}",
        f"Parameter bounds source: {peak_fitting_engine.summarize_parameter_bounds_sources(fit_definition.parameters)}",
        f"Review required: {result.review_required}",
    ]
    if result.quality_flags:
        info_lines.append("Flags: " + ", ".join(result.quality_flags))
    ax.text(
        0.02,
        0.98,
        "\n".join(info_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )


def _format_peak_parameter_label(parameter_name: str) -> str:
    labels = {
        "amplitude": "A1",
        "ka1_two_theta_deg": "2theta_Ka1",
        "fwhm_deg": "FWHM",
        "eta": "eta",
        "background_slope": "bg_slope",
        "background_at_x0": "bg_at_x0",
    }
    return labels.get(parameter_name, parameter_name)


def _parameter_values_and_stds_from_result(result: PeakFitResult) -> list[tuple[str, float, float]]:
    return [
        (
            parameter_name,
            float(getattr(result, parameter_name)),
            float(getattr(result, f"{parameter_name}_std")),
        )
        for parameter_name in result.parameter_names
    ]


def _correlation_matrix_from_covariance(covariance_matrix: np.ndarray) -> np.ndarray:
    covariance_matrix = np.asarray(covariance_matrix, dtype=float)
    correlation_matrix = np.full_like(covariance_matrix, np.nan, dtype=float)
    if covariance_matrix.ndim != 2 or covariance_matrix.shape[0] != covariance_matrix.shape[1]:
        return correlation_matrix

    diagonal = np.diag(covariance_matrix)
    std_values = np.sqrt(np.maximum(diagonal, 0.0))
    for row_index in range(covariance_matrix.shape[0]):
        for col_index in range(covariance_matrix.shape[1]):
            denominator = std_values[row_index] * std_values[col_index]
            if denominator > 0.0 and np.isfinite(covariance_matrix[row_index, col_index]):
                correlation_matrix[row_index, col_index] = covariance_matrix[row_index, col_index] / denominator

    for diagonal_index, std_value in enumerate(std_values):
        if std_value > 0.0:
            correlation_matrix[diagonal_index, diagonal_index] = 1.0
    return correlation_matrix


def plot_peak_parameter_correlation_heatmap(ax, result: PeakFitResult):
    label_count = len(result.parameter_names)
    if result.parameter_covariance is None:
        correlation_matrix = np.full((label_count, label_count), np.nan, dtype=float)
    else:
        covariance_matrix = np.asarray(result.parameter_covariance, dtype=float)
        correlation_matrix = _correlation_matrix_from_covariance(covariance_matrix)
    masked_correlation_matrix = np.ma.masked_invalid(correlation_matrix)
    image = ax.imshow(masked_correlation_matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)

    labels = [_format_peak_parameter_label(parameter_name) for parameter_name in result.parameter_names]
    ax.set_title("Parameter correlation")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for row_index in range(correlation_matrix.shape[0]):
        for col_index in range(correlation_matrix.shape[1]):
            value = correlation_matrix[row_index, col_index]
            if not np.isfinite(value):
                continue
            text_color = "white" if abs(value) >= 0.6 else "black"
            ax.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )
    return image


def plot_peak_parameter_summary_table(ax, result: PeakFitResult) -> None:
    parameter_rows = []
    for parameter_name, value, std_value in _parameter_values_and_stds_from_result(result):
        relative_std_percent = float("nan")
        # A relative uncertainty is not informative for parameters that are
        # numerically zero and can otherwise overflow the compact table.
        if abs(value) > 1e-8 and np.isfinite(value) and np.isfinite(std_value):
            relative_std_percent = 100.0 * std_value / abs(value)
        parameter_rows.append(
            [
                _format_peak_parameter_label(parameter_name),
                f"{value:.6g}",
                f"{std_value:.3g}" if np.isfinite(std_value) else "nan",
                f"{relative_std_percent:.2f}" if np.isfinite(relative_std_percent) else "n/a",
            ]
        )

    ax.set_title("Parameter summary")
    ax.axis("off")
    table = ax.table(
        cellText=parameter_rows,
        colLabels=["parameter", "value", "std", "rel std [%]"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.35)


def build_detailed_peak_fit_figure(
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    title: str,
    run_display_name: str | None = None,
):
    figure = plt.figure(figsize=(12, 9))
    grid = figure.add_gridspec(3, 2, height_ratios=[3.2, 1.1, 2.3], hspace=0.35, wspace=0.35)
    fit_axis = figure.add_subplot(grid[0, :])
    residual_axis = figure.add_subplot(grid[1, :], sharex=fit_axis)
    correlation_axis = figure.add_subplot(grid[2, 0])
    summary_axis = figure.add_subplot(grid[2, 1])

    figure.suptitle(_compose_figure_title(title, run_display_name), fontsize=13)
    _plot_fit_detail_axis(fit_axis, fit_definition, result)
    plot_residual_axis(residual_axis, fit_definition, result, show_xlabel=True, x_padding_deg=0.2)
    correlation_image = plot_peak_parameter_correlation_heatmap(correlation_axis, result)
    colorbar = figure.colorbar(correlation_image, ax=correlation_axis, fraction=0.046, pad=0.04)
    colorbar.set_label("correlation")
    plot_peak_parameter_summary_table(summary_axis, result)
    figure.subplots_adjust(
        left=0.07,
        right=0.96,
        bottom=0.06,
        top=0.90 if run_display_name is None else 0.87,
    )
    return figure


def show_detailed_fit_analysis(
    fit_entries: Iterable[tuple["core_pipeline_manager.ScanReference", ScanFitDefinition, PeakFitResult]],
    peak_label: str,
    run_display_name: str | None = None,
    pdf_output_path: str | Path | None = None,
    show_plots: bool = True,
) -> None:
    sorted_fit_entries = sorted(fit_entries, key=lambda entry: (entry[0].phi_deg, entry[0].psi_deg))
    if not sorted_fit_entries:
        return

    pdf: PdfPages | None = None
    resolved_pdf_output_path: Path | None = None
    if pdf_output_path is not None:
        resolved_pdf_output_path = Path(pdf_output_path)
        resolved_pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf = PdfPages(resolved_pdf_output_path)

    for scan_reference, fit_definition, fit_result in sorted_fit_entries:
        figure_title = (
            f"{peak_label} detailed fit | phi={scan_reference.phi_deg:.3f} deg | "
            f"psi={scan_reference.psi_deg:.3f} deg | {Path(scan_reference.csv_file).name}"
        )
        figure = build_detailed_peak_fit_figure(
            fit_definition=fit_definition,
            result=fit_result,
            title=figure_title,
            run_display_name=run_display_name,
        )
        if pdf is not None:
            pdf.savefig(figure)
        if not show_plots:
            plt.close(figure)

    if pdf is not None:
        pdf.close()
        print(f"PDF written: {resolved_pdf_output_path}")

    if show_plots:
        plt.show(block=True)


def _calculate_sin2psi(psi_deg: np.ndarray) -> np.ndarray:
    return np.sin(np.deg2rad(psi_deg)) ** 2


def _calculate_delta_to_phi_mean(phi_deg: np.ndarray, values: np.ndarray) -> np.ndarray:
    delta_values = np.full(values.shape, np.nan, dtype=float)
    for phi_value in np.unique(phi_deg):
        phi_mask = phi_deg == phi_value
        delta_values[phi_mask] = values[phi_mask] - float(np.nanmean(values[phi_mask]))
    return delta_values


def _build_peak_fit_overview_table(
    detail_records: Iterable[object],
    filter_by_quality_flags: bool = False,
    excluded_quality_flags: Iterable[str] | None = None,
    exclude_all_quality_flags: bool = False,
) -> PeakFitOverviewTable | None:
    excluded_flag_names = set(excluded_quality_flags or ())

    rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    for record in detail_records:
        if not record.fit_result.success:
            continue
        if filter_by_quality_flags and quality_flag_filtering.has_excluded_quality_flag(
            record.fit_result.quality_flags,
            excluded_flag_names,
            exclude_all_quality_flags=exclude_all_quality_flags,
        ):
            continue

        metric_values = (
            float(record.fit_result.ka1_two_theta_deg),
            float(record.fit_result.ka1_two_theta_deg_std),
            float(record.fit_result.fwhm_deg),
            float(record.fit_result.ka1_integral_intensity_counts_deg),
            float(record.fit_result.background_at_x0),
            float(record.fit_result.relative_rmse),
        )
        if not all(np.isfinite(value) for value in metric_values):
            continue

        rows.append(
            (
                float(record.phi_deg),
                float(record.psi_deg),
                metric_values[0],
                metric_values[1],
                metric_values[2],
                metric_values[3],
                metric_values[4],
                metric_values[5],
            )
        )

    if not rows:
        return None

    phi_deg = np.array([row[0] for row in rows], dtype=float)
    psi_deg = np.array([row[1] for row in rows], dtype=float)
    ka1_two_theta_deg = np.array([row[2] for row in rows], dtype=float)
    ka1_two_theta_deg_std = np.array([row[3] for row in rows], dtype=float)
    fwhm_deg = np.array([row[4] for row in rows], dtype=float)
    ka1_integral_intensity_counts_deg = np.array([row[5] for row in rows], dtype=float)
    background_at_x0 = np.array([row[6] for row in rows], dtype=float)
    relative_rmse = np.array([row[7] for row in rows], dtype=float)
    sin2psi = _calculate_sin2psi(psi_deg)
    sort_order = np.lexsort((sin2psi, phi_deg))

    phi_deg = phi_deg[sort_order]
    psi_deg = psi_deg[sort_order]
    ka1_two_theta_deg = ka1_two_theta_deg[sort_order]
    return PeakFitOverviewTable(
        phi_deg=phi_deg,
        psi_deg=psi_deg,
        sin2psi=sin2psi[sort_order],
        ka1_two_theta_deg=ka1_two_theta_deg,
        ka1_two_theta_deg_std=ka1_two_theta_deg_std[sort_order],
        fwhm_deg=fwhm_deg[sort_order],
        ka1_integral_intensity_counts_deg=ka1_integral_intensity_counts_deg[sort_order],
        background_at_x0=background_at_x0[sort_order],
        relative_rmse=relative_rmse[sort_order],
    )


def _build_peak_fit_overview_metrics(table: PeakFitOverviewTable) -> list[DiagnosticMetric]:
    return [
        DiagnosticMetric(
            values=table.ka1_two_theta_deg,
            ylabel="2Theta [deg]",
            title="2Theta",
        ),
        DiagnosticMetric(
            values=table.ka1_two_theta_deg_std,
            ylabel="2Theta std [deg]",
            title="2Theta uncertainty",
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
        DiagnosticMetric(values=table.relative_rmse, ylabel="Relative RMSE", title="Fit quality"),
    ]


def _plot_metric_by_phi(axis, table: PeakFitOverviewTable, metric: DiagnosticMetric) -> None:
    phi_values = np.unique(table.phi_deg)

    for phi_index, phi_value in enumerate(phi_values):
        phi_mask = table.phi_deg == phi_value
        style = get_phi_plot_style(float(phi_value), fallback_index=phi_index)
        axis.plot(
            table.sin2psi[phi_mask],
            metric.values[phi_mask],
            marker=style["marker"],
            linestyle=style["linestyle"],
            linewidth=1.2,
            markersize=4.5,
            markerfacecolor="white",
            markeredgewidth=1.0,
            color=style["color"],
            label=f"phi={phi_value:.3f} deg",
        )

    axis.set_title(metric.title)
    axis.set_xlabel("sin^2(psi)")
    axis.set_ylabel(metric.ylabel)
    axis.grid(True, alpha=0.3)


def build_peak_fit_overview_figure(
    detail_records: Iterable[object],
    peak_label: str,
    run_display_name: str | None = None,
    filter_by_quality_flags: bool = False,
    excluded_quality_flags: Iterable[str] | None = None,
    exclude_all_quality_flags: bool = False,
):
    table = _build_peak_fit_overview_table(
        detail_records,
        filter_by_quality_flags=filter_by_quality_flags,
        excluded_quality_flags=excluded_quality_flags,
        exclude_all_quality_flags=exclude_all_quality_flags,
    )
    if table is None:
        return None

    figure, axes = plt.subplots(3, 2, figsize=(12.0, 12.8), squeeze=False)
    for axis, metric in zip(axes.flatten(), _build_peak_fit_overview_metrics(table)):
        _plot_metric_by_phi(axis, table, metric)

    handles, labels = axes.flatten()[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.895),
            ncol=min(len(labels), 4),
            fontsize=8,
            frameon=True,
        )
    figure.suptitle(
        _compose_figure_title(f"{peak_label} diagnostics overview", run_display_name),
        fontsize=14,
        y=0.995,
    )
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    return figure


def show_peak_fit_diagnostic_report(
    detail_records: Iterable[object],
    peak_label: str,
    run_display_name: str | None = None,
    pdf_output_path: str | Path | None = None,
    show_plots: bool = True,
    filter_overview_by_quality_flags: bool = False,
    overview_excluded_quality_flags: Iterable[str] | None = None,
    overview_exclude_all_quality_flags: bool = False,
    include_overview_page: bool = True,
    include_detail_pages: bool = True,
) -> None:
    sorted_detail_records = sorted(detail_records, key=lambda record: (record.phi_deg, record.psi_deg))
    if not sorted_detail_records:
        return

    pdf: PdfPages | None = None
    resolved_pdf_output_path: Path | None = None
    if pdf_output_path is not None:
        resolved_pdf_output_path = Path(pdf_output_path)
        resolved_pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf = PdfPages(resolved_pdf_output_path)

    if include_overview_page:
        overview_figure = build_peak_fit_overview_figure(
            sorted_detail_records,
            peak_label=peak_label,
            run_display_name=run_display_name,
            filter_by_quality_flags=filter_overview_by_quality_flags,
            excluded_quality_flags=overview_excluded_quality_flags,
            exclude_all_quality_flags=overview_exclude_all_quality_flags,
        )
        if overview_figure is not None:
            if pdf is not None:
                pdf.savefig(overview_figure)
            if not show_plots:
                plt.close(overview_figure)

    if include_detail_pages:
        for record in sorted_detail_records:
            figure_title = (
                f"{peak_label} detailed fit | phi={record.phi_deg:.3f} deg | "
                f"psi={record.psi_deg:.3f} deg | {Path(record.csv_path).name} | {record.fit_status}"
            )
            detail_figure = build_detailed_peak_fit_figure(
                fit_definition=record.scan_fit_definition,
                result=record.fit_result,
                title=figure_title,
                run_display_name=run_display_name,
            )
            if pdf is not None:
                pdf.savefig(detail_figure)
            if not show_plots:
                plt.close(detail_figure)

    if pdf is not None:
        pdf.close()
        print(f"PDF written: {resolved_pdf_output_path}")

    if show_plots:
        plt.show(block=True)


def _collect_unique_legend_entries(axes) -> tuple[list[object], list[str]]:
    handles_by_label: dict[str, object] = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if not label or label.startswith("_"):
                continue
            handles_by_label.setdefault(label, handle)
    return list(handles_by_label.values()), list(handles_by_label)


def show_fit_gallery(
    fit_entries: Iterable[tuple["core_pipeline_manager.ScanReference", ScanFitDefinition, PeakFitResult]],
    peak_label: str,
    run_display_name: str | None = None,
    columns: int = 2,
    max_plots_per_figure: int = 6,
    pdf_output_path: str | Path | None = None,
    show_plots: bool = True,
) -> None:
    # Group by phi and sort by psi so scan evolution is easy to compare.
    sorted_fit_entries = sorted(fit_entries, key=lambda entry: (entry[0].phi_deg, entry[0].psi_deg))
    if not sorted_fit_entries:
        return

    fit_entries_by_phi: dict[float, list[tuple["core_pipeline_manager.ScanReference", ScanFitDefinition, PeakFitResult]]] = {}
    for scan_reference, fit_definition, fit_result in sorted_fit_entries:
        fit_entries_by_phi.setdefault(scan_reference.phi_deg, []).append((scan_reference, fit_definition, fit_result))

    resolved_pdf_output_path = Path(pdf_output_path) if pdf_output_path is not None else None
    pdf = None
    if resolved_pdf_output_path is not None:
        resolved_pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf = PdfPages(resolved_pdf_output_path)

    for phi_deg, fit_entries_for_phi in fit_entries_by_phi.items():
        total_pages = math.ceil(len(fit_entries_for_phi) / max_plots_per_figure)
        for page_start in range(0, len(fit_entries_for_phi), max_plots_per_figure):
            page_fit_entries = fit_entries_for_phi[page_start : page_start + max_plots_per_figure]
            subplot_count = len(page_fit_entries)
            subplot_columns = min(columns, subplot_count)
            subplot_rows = math.ceil(subplot_count / subplot_columns)

            figure, axes = plt.subplots(
                subplot_rows,
                subplot_columns,
                figsize=(6 * subplot_columns, 4.2 * subplot_rows),
                squeeze=False,
            )
            flat_axes = axes.flatten()
            page_number = page_start // max_plots_per_figure + 1
            figure.suptitle(
                _compose_figure_title(
                    f"{peak_label} fit gallery | phi={phi_deg:.3f} deg | page {page_number}/{total_pages}",
                    run_display_name,
                ),
                fontsize=13,
            )

            for axis, (scan_reference, fit_definition, fit_result) in zip(flat_axes, page_fit_entries):
                subplot_title = (
                    f"psi={scan_reference.psi_deg:.3f} deg\n"
                    f"{Path(scan_reference.csv_file).name}"
                )
                plot_fit_overlay(axis, fit_definition, fit_result, title=subplot_title)

            for axis in flat_axes[subplot_count:]:
                axis.set_visible(False)

            legend_handles, legend_labels = _collect_unique_legend_entries(flat_axes[:subplot_count])
            if legend_handles:
                legend_column_count = min(max(3, 2 * subplot_columns), len(legend_labels))
                figure.legend(
                    legend_handles,
                    legend_labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 0.88 if run_display_name else 0.91),
                    ncol=legend_column_count,
                    fontsize=8,
                    frameon=True,
                )
            figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.78 if run_display_name else 0.84))

            if pdf is not None:
                pdf.savefig(figure)
            if not show_plots:
                plt.close(figure)

    if pdf is not None:
        pdf.close()
        print(f"PDF written: {resolved_pdf_output_path}")

    if show_plots:
        plt.show(block=True)


def plot_fit_results(
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    block: bool = True,
    run_display_name: str | None = None,
) -> None:
    # Use the full two-panel plot only for detailed fit inspection.
    figure, axes = plt.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]}, figsize=(9, 6))
    fit_axis, residual_axis = axes

    if run_display_name is not None:
        figure.suptitle(f"run={run_display_name}", fontsize=12)

    _plot_fit_detail_axis(fit_axis, fit_definition, result)
    plot_residual_axis(residual_axis, fit_definition, result, show_xlabel=True, x_padding_deg=0.2)
    figure.subplots_adjust(hspace=0.05, top=0.90 if run_display_name else 0.95)
    plt.show(block=block)
