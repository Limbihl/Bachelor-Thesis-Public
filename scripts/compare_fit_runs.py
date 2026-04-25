from __future__ import annotations

"""
Compare multiple saved peak-fit runs by plotting their stored model curves on
top of the same measured scans.
"""

import csv
from dataclasses import dataclass
from pathlib import Path
import statistics

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from math_and_physics_models import constants as const, xrd_math_models
from pipeline import core_pipeline_manager, fit_experiment_manager

# -----------------------------------------------------------------------------
# Comparison inputs
EXPERIMENT_MANIFEST_PATH: str | None = None
MANIFEST_VARIANT_IDS: list[str] = []
STATE_FILE_PATHS: list[str] = [
    r"C:\Users\ludig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\Coll1_5_mit_os\results\peak_positions\fit_run_comparisons\fit comparison 4 changes\Fe-powder__3_Run_with_adaptive_revit_with_text_override__211__state.json",
    r"C:\Users\ludig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\Coll1_5_mit_os\results\peak_positions\fit_run_comparisons\fit comparison 4 changes\Fe-powder__3_Run_with_adaptive_revit_without_text_override__211__state.json",
    r"C:\Users\ludig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\Coll1_5_mit_os\results\peak_positions\fit_run_comparisons\fit comparison 4 changes\Fe-powder__3_Run_without_adaptive_revit_with_text_override__211__state.json",
    r"C:\Users\ludig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\Coll1_5_mit_os\results\peak_positions\fit_run_comparisons\fit comparison 4 changes\Fe-powder__3_Run_without_adaptive_revit_without_text_override__211__state.json"
]
COMPARISON_LABEL = "compare_fit_runs_residual_4.2"

# -----------------------------------------------------------------------------
# Optional: leave empty to compare all scans from the first run.
SCAN_IDS_TO_PLOT: list[str] = [
    # "phi=0.000|psi=0.000",
]
MAX_SCANS_TO_PLOT: int | None = None
SUBPLOT_COLUMNS = 2
SUBPLOT_ROWS = 3
SHOW_RESIDUAL_SUBPLOTS = True


@dataclass(frozen=True)
class LoadedRun:
    state_path: Path
    state: core_pipeline_manager.RunState
    variant_id: str | None = None
    variant_description: str = ""

    @property
    def run_stem(self) -> str:
        return self.state.run_metadata.run_stem

    @property
    def display_label(self) -> str:
        return self.variant_id or self.run_stem


@dataclass(frozen=True)
class ScanPlotEntry:
    loaded_run: LoadedRun
    record: core_pipeline_manager.PeakPositionRecord
    modeled_intensity_counts: np.ndarray | None


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def _format_optional_float(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}"


def _resolve_configured_runs() -> list[tuple[Path, str | None, str]]:
    if EXPERIMENT_MANIFEST_PATH is not None:
        manifest = fit_experiment_manager.load_experiment_manifest(EXPERIMENT_MANIFEST_PATH)
        selected_variants = manifest.variants
        if MANIFEST_VARIANT_IDS:
            variants_by_id = {variant.variant_id: variant for variant in manifest.variants}
            missing_variant_ids = [variant_id for variant_id in MANIFEST_VARIANT_IDS if variant_id not in variants_by_id]
            if missing_variant_ids:
                raise KeyError(f"Variant IDs not found in experiment manifest: {missing_variant_ids}")
            selected_variants = [variants_by_id[variant_id] for variant_id in MANIFEST_VARIANT_IDS]
        if len(selected_variants) < 2:
            raise ValueError("Please select at least two variants from the experiment manifest.")
        if manifest.baseline_variant_id is not None:
            selected_variants = sorted(
                selected_variants,
                key=lambda variant: variant.variant_id != manifest.baseline_variant_id,
            )
        return [
            (Path(variant.state_file), variant.variant_id, variant.description)
            for variant in selected_variants
        ]

    if len(STATE_FILE_PATHS) < 2:
        raise ValueError("Please configure at least two state files in STATE_FILE_PATHS.")
    return [(Path(state_file_path), None, "") for state_file_path in STATE_FILE_PATHS]


def _load_runs() -> list[LoadedRun]:
    loaded_runs: list[LoadedRun] = []
    for resolved_path, variant_id, variant_description in _resolve_configured_runs():
        if not resolved_path.exists():
            raise FileNotFoundError(f"State file not found: {resolved_path}")
        loaded_runs.append(
            LoadedRun(
                state_path=resolved_path,
                state=core_pipeline_manager.load_run_state(resolved_path),
                variant_id=variant_id,
                variant_description=variant_description,
            )
        )
    return loaded_runs


def _load_scan_csv(csv_file_path: str) -> tuple[np.ndarray, np.ndarray]:
    two_theta_deg, intensity_counts = np.loadtxt(csv_file_path, delimiter=",", unpack=True, skiprows=1)
    return two_theta_deg, intensity_counts


def _validate_run_compatibility(loaded_runs: list[LoadedRun]) -> None:
    baseline_metadata = loaded_runs[0].state.run_metadata
    baseline_scan_ids = set(loaded_runs[0].state.results.keys())
    seen_run_stems: set[str] = set()

    for loaded_run in loaded_runs:
        if loaded_run.run_stem in seen_run_stems:
            raise ValueError(f"Duplicate run_stem detected: {loaded_run.run_stem}")
        seen_run_stems.add(loaded_run.run_stem)

        metadata = loaded_run.state.run_metadata
        if metadata.data_folder_path != baseline_metadata.data_folder_path:
            raise ValueError("All compared runs must use the same data_folder_path.")
        if metadata.master_files != baseline_metadata.master_files:
            raise ValueError("All compared runs must use the same master_files configuration.")
        if set(loaded_run.state.results.keys()) != baseline_scan_ids:
            raise ValueError("All compared runs must have the same processed scan_ids.")


def _select_scan_references(loaded_runs: list[LoadedRun]) -> list[core_pipeline_manager.ScanReference]:
    reference_state = loaded_runs[0].state
    scan_references_by_id = {scan_reference.scan_id: scan_reference for scan_reference in core_pipeline_manager.sorted_scan_references(reference_state)}

    if SCAN_IDS_TO_PLOT:
        target_scan_references = []
        for scan_id in SCAN_IDS_TO_PLOT:
            if scan_id not in scan_references_by_id:
                raise KeyError(f"Configured scan_id not found in reference run: {scan_id}")
            target_scan_references.append(scan_references_by_id[scan_id])
    else:
        target_scan_references = [
            scan_references_by_id[scan_id]
            for scan_id in scan_references_by_id
            if scan_id in reference_state.results
        ]

    if MAX_SCANS_TO_PLOT is not None:
        target_scan_references = target_scan_references[:MAX_SCANS_TO_PLOT]

    if not target_scan_references:
        raise ValueError("No scan targets selected for comparison.")

    return target_scan_references


def _evaluate_saved_fit_model(
    record: core_pipeline_manager.PeakPositionRecord,
    two_theta_deg: np.ndarray,
) -> np.ndarray | None:
    fit_summary = record.fit_result
    params = [
        fit_summary.amplitude,
        fit_summary.center_two_theta_deg,
        fit_summary.fwhm_deg,
        fit_summary.eta,
        fit_summary.background_slope,
        fit_summary.background_at_x0,
    ]
    if any(value is None for value in params):
        return None

    return xrd_math_models.doublet_model_f(
        params=params,
        x=two_theta_deg,
        lam_k1=const.LAM_K1,
        lam_k2=const.LAM_K2,
        ratio=const.INTENSITY_RATIO,
        background_reference_two_theta_deg=record.scan_fit_definition.detector_header_two_theta_deg,
    )


def _build_scan_plot_entries(
    scan_reference: core_pipeline_manager.ScanReference,
    loaded_runs: list[LoadedRun],
    scan_two_theta_deg: np.ndarray,
) -> list[ScanPlotEntry]:
    plot_entries: list[ScanPlotEntry] = []
    for loaded_run in loaded_runs:
        record = loaded_run.state.results[scan_reference.scan_id]
        plot_entries.append(
            ScanPlotEntry(
                loaded_run=loaded_run,
                record=record,
                modeled_intensity_counts=_evaluate_saved_fit_model(record, scan_two_theta_deg),
            )
        )
    return plot_entries


def _determine_plot_window(
    scan_two_theta_deg: np.ndarray,
    plot_entries: list[ScanPlotEntry],
) -> tuple[float, float]:
    center_values_deg: list[float] = []
    fwhm_values_deg: list[float] = []

    for plot_entry in plot_entries:
        fit_summary = plot_entry.record.fit_result
        if fit_summary.center_two_theta_deg is not None:
            center_values_deg.append(fit_summary.center_two_theta_deg)
        if fit_summary.fwhm_deg is not None:
            fwhm_values_deg.append(fit_summary.fwhm_deg)

    if not center_values_deg:
        return float(np.min(scan_two_theta_deg)), float(np.max(scan_two_theta_deg))

    padding_deg = max(1.0, 8.0 * max(fwhm_values_deg, default=0.2))
    x_min_deg = max(float(np.min(scan_two_theta_deg)), min(center_values_deg) - padding_deg)
    x_max_deg = min(float(np.max(scan_two_theta_deg)), max(center_values_deg) + padding_deg)
    return x_min_deg, x_max_deg


def _build_scan_metrics_text(plot_entries: list[ScanPlotEntry]) -> str:
    blocks: list[str] = []
    for run_index, plot_entry in enumerate(plot_entries, start=1):
        fit_summary = plot_entry.record.fit_result
        blocks.append(
            " ".join(
                [
                    f"R{run_index}",
                    f"rr={_format_optional_float(fit_summary.relative_rmse, 4)}",
                    f"2ThK1={_format_optional_float(fit_summary.center_two_theta_deg, 4)}",
                    f"f={_format_optional_float(fit_summary.fwhm_deg, 4)}",
                ]
            )
        )
    return "\n".join(blocks)


def _build_run_style_maps(loaded_runs: list[LoadedRun]) -> tuple[dict[str, str], dict[str, str]]:
    run_label_map = {loaded_run.run_stem: f"R{index + 1}" for index, loaded_run in enumerate(loaded_runs)}
    run_color_map = {loaded_run.run_stem: f"C{index}" for index, loaded_run in enumerate(loaded_runs)}
    return run_label_map, run_color_map


def _plot_roi_segments(
    axis,
    plot_entries: list[ScanPlotEntry],
    run_color_map: dict[str, str],
) -> None:
    y_base_axes = 0.04
    y_step_axes = 0.028
    roi_transform = axis.get_xaxis_transform()

    for run_index, plot_entry in enumerate(plot_entries):
        roi_min_deg = plot_entry.record.scan_fit_definition.roi.min_two_theta_deg
        roi_max_deg = plot_entry.record.scan_fit_definition.roi.max_two_theta_deg
        run_stem = plot_entry.loaded_run.run_stem
        roi_y_axes = y_base_axes + run_index * y_step_axes
        axis.plot(
            [roi_min_deg, roi_max_deg],
            [roi_y_axes, roi_y_axes],
            transform=roi_transform,
            color=run_color_map[run_stem],
            linewidth=2.0,
            alpha=0.4,
            marker="o",
            markersize=2.5,
            solid_capstyle="round",
        )


def _plot_scan_comparison_on_axis(
    axis,
    residual_axis,
    scan_reference: core_pipeline_manager.ScanReference,
    loaded_runs: list[LoadedRun],
    run_color_map: dict[str, str],
) -> None:
    scan_two_theta_deg, scan_intensity_counts = _load_scan_csv(scan_reference.csv_path)
    plot_entries = _build_scan_plot_entries(scan_reference, loaded_runs, scan_two_theta_deg)
    x_min_deg, x_max_deg = _determine_plot_window(scan_two_theta_deg, plot_entries)
    axis.set_title(
        f"phi={scan_reference.phi_deg:.3f} | psi={scan_reference.psi_deg:.3f}",
        fontsize=9,
    )
    _plot_roi_segments(axis, plot_entries, run_color_map)

    axis.scatter(
        scan_two_theta_deg,
        scan_intensity_counts,
        s=6,
        color="black",
        alpha=0.25,
        rasterized=True,
    )

    for plot_entry in plot_entries:
        fit_summary = plot_entry.record.fit_result
        if plot_entry.modeled_intensity_counts is None:
            continue

        run_stem = plot_entry.loaded_run.run_stem
        fit_line = axis.plot(
            scan_two_theta_deg,
            plot_entry.modeled_intensity_counts,
            color=run_color_map[run_stem],
            linewidth=2.0,
            alpha=0.95,
        )[0]

        if fit_summary.center_two_theta_deg is not None:
            axis.axvline(
                fit_summary.center_two_theta_deg,
                color=fit_line.get_color(),
                linestyle=":",
                linewidth=1.2,
                alpha=0.8,
            )

    residual_extents: list[float] = []
    if residual_axis is not None:
        residual_axis.axhline(0.0, color="gray", linewidth=0.8, alpha=0.6)
        for plot_entry in plot_entries:
            if plot_entry.modeled_intensity_counts is None:
                continue

            roi_min_deg = plot_entry.record.scan_fit_definition.roi.min_two_theta_deg
            roi_max_deg = plot_entry.record.scan_fit_definition.roi.max_two_theta_deg
            roi_mask = (scan_two_theta_deg >= roi_min_deg) & (scan_two_theta_deg <= roi_max_deg)
            if not np.any(roi_mask):
                continue

            residuals = scan_intensity_counts[roi_mask] - plot_entry.modeled_intensity_counts[roi_mask]
            residual_extents.extend(np.abs(residuals).tolist())
            residual_axis.plot(
                scan_two_theta_deg[roi_mask],
                residuals,
                color=run_color_map[plot_entry.loaded_run.run_stem],
                linewidth=1.0,
                alpha=0.9,
            )

    axis.set_ylabel("Intensity [counts]", fontsize=8)
    axis.grid(True, alpha=0.3)
    axis.set_xlim(x_min_deg, x_max_deg)
    axis.tick_params(labelsize=8)
    axis.tick_params(labelbottom=False)
    axis.text(
        0.02,
        0.98,
        _build_scan_metrics_text(plot_entries),
        transform=axis.transAxes,
        va="top",
        ha="left",
        fontsize=6.5,
        fontfamily="monospace",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "gray"},
    )

    scan_id_label = scan_reference.scan_id.replace("|", "\n")
    axis.text(0.98, 0.02, scan_id_label, transform=axis.transAxes, va="bottom", ha="right", fontsize=6.5, alpha=0.7)

    if residual_axis is not None:
        residual_axis.set_xlim(x_min_deg, x_max_deg)
        residual_axis.set_xlabel("2Theta [deg]", fontsize=8)
        residual_axis.set_ylabel("Res.", fontsize=7)
        residual_axis.grid(True, alpha=0.25)
        residual_axis.tick_params(labelsize=7)
        if residual_extents:
            residual_limit = max(residual_extents)
            if residual_limit > 0.0:
                residual_axis.set_ylim(-1.05 * residual_limit, 1.05 * residual_limit)


def _build_page_legend_handles(
    loaded_runs: list[LoadedRun],
    run_label_map: dict[str, str],
    run_color_map: dict[str, str],
) -> list[Line2D]:
    legend_handles = [
        Line2D([0], [0], linestyle="none", marker="o", markersize=4, color="black", alpha=0.5, label="Measured scan"),
    ]
    for loaded_run in loaded_runs:
        run_stem = loaded_run.run_stem
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=run_color_map[run_stem],
                linewidth=2.0,
                label=f"{run_label_map[run_stem]} {loaded_run.display_label}",
            )
        )
    return legend_handles


def _build_abbreviation_legend_text() -> str:
    return "Abbrev.: rr = relative_rmse | 2ThK1 = 2Theta_Ka1 | f = fwhm_deg"


def _write_comparison_pdf(
    loaded_runs: list[LoadedRun],
    comparison_scan_references: list[core_pipeline_manager.ScanReference],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_label_map, run_color_map = _build_run_style_maps(loaded_runs)
    legend_handles = _build_page_legend_handles(loaded_runs, run_label_map, run_color_map)
    scans_per_page = SUBPLOT_COLUMNS * SUBPLOT_ROWS
    total_pages = max((len(comparison_scan_references) - 1) // scans_per_page + 1, 1)

    with PdfPages(output_path) as pdf:
        for page_index, page_start in enumerate(range(0, len(comparison_scan_references), scans_per_page), start=1):
            page_scan_references = comparison_scan_references[page_start : page_start + scans_per_page]
            if SHOW_RESIDUAL_SUBPLOTS:
                figure, axes = plt.subplots(
                    SUBPLOT_ROWS * 2,
                    SUBPLOT_COLUMNS,
                    figsize=(14.0, 12.0),
                    squeeze=False,
                    gridspec_kw={"height_ratios": [4.0, 1.1] * SUBPLOT_ROWS},
                )
                axis_pairs = [
                    (axes[2 * row_index][column_index], axes[2 * row_index + 1][column_index])
                    for row_index in range(SUBPLOT_ROWS)
                    for column_index in range(SUBPLOT_COLUMNS)
                ]
            else:
                figure, axes = plt.subplots(
                    SUBPLOT_ROWS,
                    SUBPLOT_COLUMNS,
                    figsize=(14.0, 10.0),
                    squeeze=False,
                )
                axis_pairs = [(axis, None) for axis in axes.flatten()]

            figure.suptitle(
                f"{COMPARISON_LABEL} | page {page_index}/{total_pages}",
                fontsize=14,
                y=0.992,
            )
            figure.legend(
                handles=legend_handles,
                loc="upper center",
                ncol=min(len(legend_handles), 2),
                fontsize=8,
                bbox_to_anchor=(0.5, 0.972),
            )

            if page_index == 1:
                figure.text(
                    0.02,
                    0.895,
                    _build_abbreviation_legend_text(),
                    ha="left",
                    va="center",
                    fontsize=8,
                )

            for (axis, residual_axis), scan_reference in zip(axis_pairs, page_scan_references):
                _plot_scan_comparison_on_axis(
                    axis,
                    residual_axis,
                    scan_reference,
                    loaded_runs,
                    run_color_map,
                )

            for axis, residual_axis in axis_pairs[len(page_scan_references):]:
                axis.set_visible(False)
                if residual_axis is not None:
                    residual_axis.set_visible(False)

            figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.84 if page_index == 1 else 0.89))
            pdf.savefig(figure)
            plt.close(figure)


def _build_summary_rows(
    loaded_runs: list[LoadedRun],
    comparison_scan_references: list[core_pipeline_manager.ScanReference],
) -> list[dict[str, str | int | float | None]]:
    comparison_scan_ids = [scan_reference.scan_id for scan_reference in comparison_scan_references]
    baseline_run = loaded_runs[0]

    summary_rows: list[dict[str, str | int | float | None]] = []
    for loaded_run in loaded_runs:
        relative_rmses: list[float] = []
        center_values_deg: list[float] = []
        fwhm_values_deg: list[float] = []
        center_deltas_vs_baseline_deg: list[float] = []
        fwhm_deltas_vs_baseline_deg: list[float] = []
        successful_fit_count = 0
        failed_fit_count = 0
        flagged_or_review_count = 0

        for scan_id in comparison_scan_ids:
            fit_summary = loaded_run.state.results[scan_id].fit_result
            baseline_fit_summary = baseline_run.state.results[scan_id].fit_result

            if fit_summary.success:
                successful_fit_count += 1
            else:
                failed_fit_count += 1

            if fit_summary.review_required or fit_summary.quality_flags:
                flagged_or_review_count += 1

            if fit_summary.relative_rmse is not None:
                relative_rmses.append(fit_summary.relative_rmse)

            if fit_summary.center_two_theta_deg is not None:
                center_values_deg.append(fit_summary.center_two_theta_deg)

            if fit_summary.fwhm_deg is not None:
                fwhm_values_deg.append(fit_summary.fwhm_deg)

            if fit_summary.center_two_theta_deg is not None and baseline_fit_summary.center_two_theta_deg is not None:
                center_deltas_vs_baseline_deg.append(
                    fit_summary.center_two_theta_deg - baseline_fit_summary.center_two_theta_deg
                )

            if fit_summary.fwhm_deg is not None and baseline_fit_summary.fwhm_deg is not None:
                fwhm_deltas_vs_baseline_deg.append(
                    fit_summary.fwhm_deg - baseline_fit_summary.fwhm_deg
                )

        summary_rows.append(
            {
                "comparison_label": COMPARISON_LABEL,
                "variant_id": loaded_run.variant_id,
                "variant_description": loaded_run.variant_description,
                "run_stem": loaded_run.run_stem,
                "state_file": str(loaded_run.state_path),
                "compared_scan_count": len(comparison_scan_ids),
                "successful_fit_count": successful_fit_count,
                "failed_fit_count": failed_fit_count,
                "flagged_or_review_count": flagged_or_review_count,
                "mean_relative_rmse": _mean_or_none(relative_rmses),
                "median_relative_rmse": _median_or_none(relative_rmses),
                "mean_center_two_theta_deg": _mean_or_none(center_values_deg),
                "mean_fwhm_deg": _mean_or_none(fwhm_values_deg),
                "mean_center_delta_vs_baseline_deg": _mean_or_none(center_deltas_vs_baseline_deg),
                "mean_fwhm_delta_vs_baseline_deg": _mean_or_none(fwhm_deltas_vs_baseline_deg),
            }
        )

    return summary_rows


def _write_summary_csv(
    summary_rows: list[dict[str, str | int | float | None]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "comparison_label",
        "variant_id",
        "variant_description",
        "run_stem",
        "state_file",
        "compared_scan_count",
        "successful_fit_count",
        "failed_fit_count",
        "flagged_or_review_count",
        "mean_relative_rmse",
        "median_relative_rmse",
        "mean_center_two_theta_deg",
        "mean_fwhm_deg",
        "mean_center_delta_vs_baseline_deg",
        "mean_fwhm_delta_vs_baseline_deg",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(
                {
                    field_name: "" if row[field_name] is None else row[field_name]
                    for field_name in fieldnames
                }
            )


def _print_summary(
    summary_rows: list[dict[str, str | int | float | None]],
    compared_scan_count: int,
    summary_csv_path: Path,
    comparison_pdf_path: Path,
) -> None:
    print(f"Comparison label: {COMPARISON_LABEL}")
    print(f"Compared runs: {len(summary_rows)}")
    print(f"Compared scans: {compared_scan_count}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Comparison PDF: {comparison_pdf_path}")

    for row in summary_rows:
        print()
        run_header = row["run_stem"] if not row.get("variant_id") else f"{row['variant_id']} ({row['run_stem']})"
        print(f"Run: {run_header}")
        if row.get("variant_description"):
            print(f"  Description: {row['variant_description']}")
        print(f"  State file: {row['state_file']}")
        print(f"  Successful fits: {row['successful_fit_count']}/{row['compared_scan_count']}")
        print(f"  Failed fits: {row['failed_fit_count']}")
        print(f"  Flagged or review: {row['flagged_or_review_count']}")
        print(f"  Mean relRMSE: {_format_optional_float(row['mean_relative_rmse'], 5)}")
        print(f"  Median relRMSE: {_format_optional_float(row['median_relative_rmse'], 5)}")
        print(f"  Mean 2Theta_Ka1 [deg]: {_format_optional_float(row['mean_center_two_theta_deg'], 6)}")
        print(f"  Mean FWHM [deg]: {_format_optional_float(row['mean_fwhm_deg'], 6)}")
        print(f"  Mean 2Theta_Ka1 delta vs baseline [deg]: {_format_optional_float(row['mean_center_delta_vs_baseline_deg'], 6)}")
        print(f"  Mean FWHM delta vs baseline [deg]: {_format_optional_float(row['mean_fwhm_delta_vs_baseline_deg'], 6)}")


def _build_summary_output_path(loaded_runs: list[LoadedRun]) -> Path:
    return loaded_runs[0].state_path.parent / "fit_run_comparisons" / f"{COMPARISON_LABEL}__summary_by_run.csv"


def _build_pdf_output_path(loaded_runs: list[LoadedRun]) -> Path:
    return loaded_runs[0].state_path.parent / "fit_run_comparisons" / f"{COMPARISON_LABEL}__comparison_plots.pdf"


def main() -> None:
    loaded_runs = _load_runs()
    _validate_run_compatibility(loaded_runs)

    comparison_scan_references = _select_scan_references(loaded_runs)

    summary_rows = _build_summary_rows(loaded_runs, comparison_scan_references)
    summary_csv_path = _build_summary_output_path(loaded_runs)
    comparison_pdf_path = _build_pdf_output_path(loaded_runs)
    _write_summary_csv(summary_rows, summary_csv_path)
    _write_comparison_pdf(loaded_runs, comparison_scan_references, comparison_pdf_path)
    _print_summary(summary_rows, len(comparison_scan_references), summary_csv_path, comparison_pdf_path)


if __name__ == "__main__":
    main()
