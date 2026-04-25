from __future__ import annotations
import math
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import PeakFitResult, ScanFitDefinition

"""
Shared plotting engine for previews and fit-related visualizations.

This module only handles non-interactive visualization. It is meant to be the
common plotting layer that different scripts and pipeline stages can reuse. The
actual fitting stays in `peak_fitting_engine.py`, and the interactive manual review stays
in `visual_picker.py`.
"""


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
        f"2Theta_Ka1={result.center_two_theta_deg:.4f}\n"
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

    fit_axis.scatter(
        result.roi_two_theta_deg,
        result.roi_intensity_counts,
        s=15,
        color="black",
        alpha=0.6,
        label="ROI data",
    )
    fit_axis.plot(
        result.roi_two_theta_deg,
        result.fitted_intensity_counts,
        color="red",
        linewidth=2,
        label="Doublet fit",
    )
    fit_axis.plot(
        result.roi_two_theta_deg,
        result.ka1_component_intensity_counts,
        color="green",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha1",
    )
    fit_axis.plot(
        result.roi_two_theta_deg,
        result.ka2_component_intensity_counts,
        color="blue",
        linestyle="--",
        linewidth=1,
        alpha=0.7,
        label="Kalpha2",
    )
    fit_axis.axvline(
        fit_definition.roi.reference_center_deg,
        color="purple",
        linestyle=":",
        linewidth=1,
        alpha=0.8,
        label=f"ROI ref ({peak_fitting_engine.format_roi_source_label(fit_definition.roi.source)})",
    )
    if abs(fit_definition.parameters.center_two_theta_deg.value - fit_definition.roi.reference_center_deg) > 1e-12:
        fit_axis.axvline(
            fit_definition.parameters.center_two_theta_deg.value,
            color="orange",
            linestyle="--",
            linewidth=1,
            alpha=0.8,
            label=f"Initial guess ({peak_fitting_engine.summarize_parameter_value_sources(fit_definition.parameters)})",
        )

    fit_axis.set_ylabel("Intensity [counts]")
    fit_axis.grid(True, alpha=0.3)
    fit_axis.legend()
    fit_axis.set_title(
        f"2Theta_Ka1={result.center_two_theta_deg:.4f} deg, "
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
    fit_axis.text(
        0.02,
        0.98,
        "\n".join(info_lines),
        transform=fit_axis.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )

    plot_residual_axis(residual_axis, fit_definition, result, show_xlabel=True, x_padding_deg=0.2)
    figure.subplots_adjust(hspace=0.05, top=0.90 if run_display_name else 0.95)
    plt.show(block=block)
