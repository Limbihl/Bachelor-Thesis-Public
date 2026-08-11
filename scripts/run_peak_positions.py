from __future__ import annotations

"""
Project-level run script for peak-position extraction.

This script is intentionally thin. It defines one run configuration and executes
the pipeline in a linear order:
1) auto fit (optional),
2) visual review (optional),
3) text overrides (optional),
4) export (optional).
"""

import importlib
from dataclasses import replace

from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import (
    AdaptiveRoiRefitConfig,
    FitParameterPatch,
    PeakParameterPatchSet,
    ScanFitDefinition,
    ScanFitPreset,
)
from pipeline import core_pipeline_manager, peak_fit_details_store, project_run_config, scan_target_selection
from plotting_engine import visual_picker

# Select the measured dataset here. Examples:
#   config.cu_al10ni5fe4_v3.peak_y_m1_static
#   config.cu_al10ni5fe4_v3.peak_y_p1_static
#   config.cu_al10ni5fe4_v3.peak_y_p3_static
#   config.cu_al10ni5fe4_v3.peak_y_p5_static
#   config.cu_al10ni5fe4_v3.peak_y_p7_static
#   config.cu_al10ni5fe4_v3.peak_y_m1_phi_osc_xsum
#   config.cu_al10ni5fe4_v3.peak_y_p1_phi_osc_xsum
PEAK_SETTINGS_MODULE = "config.cu_al10ni5fe4_v3.peak_y_m1_static"

project_peak_position_settings = importlib.import_module(PEAK_SETTINGS_MODULE)

PROJECT_CONFIG = project_peak_position_settings.PROJECT_CONFIG
FIT_QUALITY_CONFIG = project_peak_position_settings.FIT_QUALITY_CONFIG

# -----------------------------------------------------------------------------
# Production run identity
RUN_LABEL = getattr(project_peak_position_settings, "PEAK_POSITION_RUN_LABEL", "fixed_roi")

# -----------------------------------------------------------------------------
# Default fit preset
DEFAULT_FIT_PRESET = project_peak_position_settings.DEFAULT_FIT_PRESET

# Auto-fit step
RUN_AUTO_FIT = True
RESUME_AUTO_RUN = True
SKIP_EXISTING_AUTO_RESULTS = False

# -----------------------------------------------------------------------------
# Visual review step
RUN_VISUAL_REVIEW = False
VISUAL_REVIEW_TARGET_SCOPE = "selected"  # "all", "flagged", or "selected"
VISUAL_REVIEW_SELECTED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
    (90.0, 46.240)
]

# -----------------------------------------------------------------------------
# Manual text overrides for bounds and initial guesses.
# Keep this disabled for normal configured runs. Fixed ROI settings belong in
# the selected peak config's DEFAULT_FIT_PRESET, not in this manual override step.
APPLY_TEXT_OVERRIDES = False
TEXT_OVERRIDE_TARGET_SCOPE = "all"  # "all", "flagged", or "selected"
TEXT_OVERRIDE_TARGET_STATUSES = {"auto_flagged", "auto_failed", "manual_visual_skipped"}
TEXT_OVERRIDE_SELECTED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
# These values are applied to every text-override target on top of the default fit preset.
TEXT_OVERRIDE_DEFAULT_ROI_HALF_WIDTH_DEG = DEFAULT_FIT_PRESET.default_roi_half_width_deg
TEXT_OVERRIDE_ROI_OVERRIDE: tuple[float, float] | None = None
TEXT_OVERRIDE_USE_ADAPTIVE_REFIT = False
TEXT_OVERRIDE_ADAPTIVE_REFIT_LEFT_MARGIN_FWHM = (
    2.5 if DEFAULT_FIT_PRESET.adaptive_refit is None else DEFAULT_FIT_PRESET.adaptive_refit.left_margin_fwhm
)
TEXT_OVERRIDE_ADAPTIVE_REFIT_RIGHT_MARGIN_FWHM = (
    2.0 if DEFAULT_FIT_PRESET.adaptive_refit is None else DEFAULT_FIT_PRESET.adaptive_refit.right_margin_fwhm
)

TEXT_OVERRIDE_GUESS_AMPLITUDE: float | None = None
TEXT_OVERRIDE_GUESS_KA1_TWO_THETA_DEG: float | None = None
TEXT_OVERRIDE_GUESS_FWHM_DEG: float | None = None
TEXT_OVERRIDE_GUESS_ETA: float | None = None
TEXT_OVERRIDE_GUESS_BACKGROUND_SLOPE: float | None = None
TEXT_OVERRIDE_GUESS_BACKGROUND_AT_X0: float | None = None

TEXT_OVERRIDE_BOUNDS_AMPLITUDE: tuple[float, float] | None = None
TEXT_OVERRIDE_BOUNDS_KA1_TWO_THETA_DEG: tuple[float, float] | None = None
TEXT_OVERRIDE_BOUNDS_FWHM_DEG: tuple[float, float] | None = None
TEXT_OVERRIDE_BOUNDS_ETA: tuple[float, float] | None = None
TEXT_OVERRIDE_BOUNDS_BACKGROUND_SLOPE: tuple[float, float] | None = None
TEXT_OVERRIDE_BOUNDS_BACKGROUND_AT_X0: tuple[float, float] | None = None

# -----------------------------------------------------------------------------
# Export and angle matching
EXPORT_RESULTS = True
ANGLE_MATCH_TOLERANCE_DEG = 1e-3
VISUAL_REVIEW_TARGET_STATUSES = {"auto_flagged", "auto_failed", "manual_visual_skipped"}


# -----------------------------------------------------------------------------
# Naming and output files
RUN_ARTIFACTS = PROJECT_CONFIG.build_run_artifacts(RUN_LABEL)
RUN_STEM = RUN_ARTIFACTS.run_stem
STATE_FILE = RUN_ARTIFACTS.state_file
OUTPUT_CSV = RUN_ARTIFACTS.output_csv
FIT_DETAILS_FILE = RUN_ARTIFACTS.fit_details_file


# -----------------------------------------------------------------------------
# State loading/saving
def _load_or_initialize_run_state() -> core_pipeline_manager.RunState:
    return project_run_config.load_or_initialize_run_state(
        project_config=PROJECT_CONFIG,
        run_artifacts=RUN_ARTIFACTS,
        fit_quality_config=FIT_QUALITY_CONFIG,
    )


def _save_state(state: core_pipeline_manager.RunState) -> core_pipeline_manager.RunState:
    return project_run_config.save_state(state, STATE_FILE)


def _load_or_initialize_fit_details_state(
    state: core_pipeline_manager.RunState,
) -> peak_fit_details_store.PeakFitDetailsState:
    return project_run_config.load_or_initialize_peak_fit_details_state(
        project_config=PROJECT_CONFIG,
        run_artifacts=RUN_ARTIFACTS,
        run_state=state,
    )


def _save_fit_details_state(
    details_state: peak_fit_details_store.PeakFitDetailsState,
) -> peak_fit_details_store.PeakFitDetailsState:
    return project_run_config.save_peak_fit_details_state(details_state, FIT_DETAILS_FILE)


def _persist_fit_result(
    state: core_pipeline_manager.RunState,
    details_state: peak_fit_details_store.PeakFitDetailsState,
    scan_reference: core_pipeline_manager.ScanReference,
    scan_fit_definition: ScanFitDefinition,
    fit_result: peak_fitting_engine.PeakFitResult,
    source: str,
    status: str,
) -> tuple[core_pipeline_manager.RunState, peak_fit_details_store.PeakFitDetailsState]:
    state.results[scan_reference.scan_id] = core_pipeline_manager.build_peak_position_record(
        scan_reference,
        scan_fit_definition=scan_fit_definition,
        fit_result=fit_result,
        source=source,
        status=status,
    )
    details_state.results[scan_reference.scan_id] = core_pipeline_manager.build_peak_fit_details_record(
        scan_reference,
        scan_fit_definition=scan_fit_definition,
        fit_result=fit_result,
        source=source,
        status=status,
    )
    return _save_state(state), _save_fit_details_state(details_state)


# -----------------------------------------------------------------------------
# Pipeline steps
def _run_auto_fit_step() -> core_pipeline_manager.RunState:
    return core_pipeline_manager.run_peak_position_analysis(
        data_folder_path=PROJECT_CONFIG.data_folder_path,
        run_stem=RUN_STEM,
        dat_filenames=list(PROJECT_CONFIG.master_files),
        input_mode=PROJECT_CONFIG.input_mode,
        raw_file_glob=PROJECT_CONFIG.raw_file_glob,
        state_file=STATE_FILE,
        details_file=FIT_DETAILS_FILE,
        series_id=PROJECT_CONFIG.series_id,
        peak_label=PROJECT_CONFIG.peak_label,
        resume=RESUME_AUTO_RUN,
        fit_quality_config=FIT_QUALITY_CONFIG,
        default_fit_preset=DEFAULT_FIT_PRESET,
        skip_existing_results=SKIP_EXISTING_AUTO_RESULTS,
    )


def _select_visual_review_targets(
    state: core_pipeline_manager.RunState,
) -> list[core_pipeline_manager.ScanReference]:
    if VISUAL_REVIEW_TARGET_SCOPE == "all":
        return scan_target_selection.select_scan_targets_by_scope(state=state, target_scope="all")

    if VISUAL_REVIEW_TARGET_SCOPE == "selected":
        return scan_target_selection.select_scan_targets_by_scope(
            state=state,
            target_scope="selected",
            selected_angle_targets=VISUAL_REVIEW_SELECTED_ANGLE_TARGETS,
            angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
        )

    if VISUAL_REVIEW_TARGET_SCOPE != "flagged":
        raise ValueError("VISUAL_REVIEW_TARGET_SCOPE must be 'all', 'flagged', or 'selected'.")

    return scan_target_selection.select_scan_targets_by_status(state, VISUAL_REVIEW_TARGET_STATUSES)


def _select_text_override_targets(
    state: core_pipeline_manager.RunState,
) -> list[core_pipeline_manager.ScanReference]:
    if TEXT_OVERRIDE_TARGET_SCOPE == "all":
        return scan_target_selection.select_scan_targets_by_scope(state=state, target_scope="all")

    if TEXT_OVERRIDE_TARGET_SCOPE == "selected":
        if not TEXT_OVERRIDE_SELECTED_ANGLE_TARGETS:
            raise ValueError("TEXT_OVERRIDE_SELECTED_ANGLE_TARGETS must be set for 'selected' text overrides.")
        return scan_target_selection.select_scan_targets_by_scope(
            state=state,
            target_scope="selected",
            selected_angle_targets=TEXT_OVERRIDE_SELECTED_ANGLE_TARGETS,
            angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
        )

    if TEXT_OVERRIDE_TARGET_SCOPE != "flagged":
        raise ValueError("TEXT_OVERRIDE_TARGET_SCOPE must be 'all', 'flagged', or 'selected'.")

    return scan_target_selection.select_scan_targets_by_status(state, TEXT_OVERRIDE_TARGET_STATUSES)


def _build_text_override_fit_preset() -> ScanFitPreset:
    parameter_patch_map: dict[str, FitParameterPatch] = {}
    if DEFAULT_FIT_PRESET.parameter_updates is not None:
        parameter_patch_map = {
            field_name: parameter_patch
            for field_name in peak_fitting_engine.PEAK_PARAMETER_FIELD_NAMES
            if (parameter_patch := getattr(DEFAULT_FIT_PRESET.parameter_updates, field_name)) is not None
        }

    def _merge_parameter_patch(
        field_name: str,
        value: float | None = None,
        bounds: tuple[float, float] | None = None,
    ) -> None:
        if value is None and bounds is None and field_name not in parameter_patch_map:
            return
        current_patch = parameter_patch_map.get(field_name, FitParameterPatch())
        updated_patch = current_patch
        if value is not None:
            updated_patch = replace(updated_patch, value=value)
        if bounds is not None:
            updated_patch = replace(updated_patch, lower=float(bounds[0]), upper=float(bounds[1]))
        parameter_patch_map[field_name] = updated_patch

    _merge_parameter_patch("amplitude", value=TEXT_OVERRIDE_GUESS_AMPLITUDE, bounds=TEXT_OVERRIDE_BOUNDS_AMPLITUDE)
    _merge_parameter_patch(
        "ka1_two_theta_deg",
        value=TEXT_OVERRIDE_GUESS_KA1_TWO_THETA_DEG,
        bounds=TEXT_OVERRIDE_BOUNDS_KA1_TWO_THETA_DEG,
    )
    _merge_parameter_patch("fwhm_deg", value=TEXT_OVERRIDE_GUESS_FWHM_DEG, bounds=TEXT_OVERRIDE_BOUNDS_FWHM_DEG)
    _merge_parameter_patch("eta", value=TEXT_OVERRIDE_GUESS_ETA, bounds=TEXT_OVERRIDE_BOUNDS_ETA)
    _merge_parameter_patch(
        "background_slope",
        value=TEXT_OVERRIDE_GUESS_BACKGROUND_SLOPE,
        bounds=TEXT_OVERRIDE_BOUNDS_BACKGROUND_SLOPE,
    )
    _merge_parameter_patch(
        "background_at_x0",
        value=TEXT_OVERRIDE_GUESS_BACKGROUND_AT_X0,
        bounds=TEXT_OVERRIDE_BOUNDS_BACKGROUND_AT_X0,
    )

    parameter_updates = None
    if parameter_patch_map:
        parameter_updates = PeakParameterPatchSet(**parameter_patch_map)

    adaptive_refit = None
    if TEXT_OVERRIDE_USE_ADAPTIVE_REFIT:
        adaptive_refit = AdaptiveRoiRefitConfig(
            enabled=True,
            left_margin_fwhm=TEXT_OVERRIDE_ADAPTIVE_REFIT_LEFT_MARGIN_FWHM,
            right_margin_fwhm=TEXT_OVERRIDE_ADAPTIVE_REFIT_RIGHT_MARGIN_FWHM,
        )

    return ScanFitPreset(
        default_roi_half_width_deg=TEXT_OVERRIDE_DEFAULT_ROI_HALF_WIDTH_DEG,
        roi_override=TEXT_OVERRIDE_ROI_OVERRIDE,
        parameter_updates=parameter_updates,
        adaptive_refit=adaptive_refit,
    )


def _base_definition_for_scan(state: core_pipeline_manager.RunState, scan_id: str) -> ScanFitDefinition | None:
    existing_record = state.results.get(scan_id)
    if existing_record is not None:
        return existing_record.scan_fit_definition
    return None


def _run_visual_review_step(
    state: core_pipeline_manager.RunState,
    details_state: peak_fit_details_store.PeakFitDetailsState,
) -> tuple[core_pipeline_manager.RunState, peak_fit_details_store.PeakFitDetailsState]:
    target_scan_references = _select_visual_review_targets(state)
    print(f"Visual review targets: {len(target_scan_references)}")

    for scan_reference in target_scan_references:
        initial_definition = _base_definition_for_scan(state, scan_reference.scan_id)
        plot_title = (
            f"{state.run_metadata.run_stem} | {PROJECT_CONFIG.peak_label} | phi={scan_reference.phi_deg:.3f} deg | "
            f"psi={scan_reference.psi_deg:.3f} deg | {scan_reference.csv_file}"
        )
        picker_state = visual_picker.run_visual_picker(
            scan_reference.csv_path,
            quality_config=FIT_QUALITY_CONFIG,
            initial_definition=initial_definition,
            initial_preset=DEFAULT_FIT_PRESET if initial_definition is None else None,
            plot_title=plot_title,
        )

        if picker_state.accepted and picker_state.current_result is not None:
            fit_status = "manual_visual_accepted" if picker_state.current_result.success else "manual_visual_failed"
            fit_definition = picker_state.current_definition
            fit_result = picker_state.current_result
        else:
            fit_status = "manual_visual_skipped"
            fit_definition = picker_state.current_definition
            fit_result = replace(
                picker_state.current_result,
                optimizer_message=f"{picker_state.current_result.optimizer_message} | visual review skipped",
            )

        state, details_state = _persist_fit_result(
            state,
            details_state,
            scan_reference,
            scan_fit_definition=fit_definition,
            fit_result=fit_result,
            source="manual_visual",
            status=fit_status,
        )

    return state, details_state


def _apply_text_overrides_step(
    state: core_pipeline_manager.RunState,
    details_state: peak_fit_details_store.PeakFitDetailsState,
) -> tuple[core_pipeline_manager.RunState, peak_fit_details_store.PeakFitDetailsState]:
    target_scan_references = _select_text_override_targets(state)
    text_override_fit_preset = _build_text_override_fit_preset()
    print(f"Text override targets: {len(target_scan_references)}")

    for scan_reference in target_scan_references:
        scan_fit_definition, result = peak_fitting_engine.fit_peak_file_with_preset(
            scan_reference.csv_path,
            preset=text_override_fit_preset,
            quality_config=FIT_QUALITY_CONFIG,
        )
        fit_status = "manual_override_applied" if result.success else "manual_override_failed"
        state, details_state = _persist_fit_result(
            state,
            details_state,
            scan_reference,
            scan_fit_definition=scan_fit_definition,
            fit_result=result,
            source="manual_override_text",
            status=fit_status,
        )

    return state, details_state


def _export_step(state: core_pipeline_manager.RunState) -> None:
    core_pipeline_manager.export_peak_positions_csv(
        state=state,
        output_path=OUTPUT_CSV,
        series_id=PROJECT_CONFIG.series_id,
        peak_label=PROJECT_CONFIG.peak_label,
    )


def _print_summary(state: core_pipeline_manager.RunState) -> None:
    status_counts: dict[str, int] = {}
    for record in state.results.values():
        status_counts[record.fit_status] = status_counts.get(record.fit_status, 0) + 1

    print(f"Peak settings module: {PEAK_SETTINGS_MODULE}")
    print(f"Data folder: {PROJECT_CONFIG.data_folder_path}")
    print(f"Run stem: {RUN_STEM}")
    print(f"State file: {STATE_FILE}")
    print(f"Fit details: {FIT_DETAILS_FILE}")
    print(f"CSV export: {OUTPUT_CSV}")
    print(f"Scans indexed: {len(state.scans)}")
    print("Status counts:")
    if not status_counts:
        print("  (no results)")
        return
    for status in sorted(status_counts):
        print(f"  {status}: {status_counts[status]}")


# ----------------------------------------------------------------------------- 
# Entrypoint
def main() -> None:
    if PROJECT_CONFIG.input_mode == "dat" and not PROJECT_CONFIG.master_files and not STATE_FILE.exists():
        raise ValueError("MASTER_FILES is empty. Please set at least one .dat file.")

    RUN_ARTIFACTS.output_dir.mkdir(parents=True, exist_ok=True)

    state = _load_or_initialize_run_state()
    details_state = _load_or_initialize_fit_details_state(state)

    if RUN_AUTO_FIT:
        state = _run_auto_fit_step()
        details_state = _load_or_initialize_fit_details_state(state)

    if RUN_VISUAL_REVIEW:
        state, details_state = _run_visual_review_step(state, details_state)

    if APPLY_TEXT_OVERRIDES:
        state, details_state = _apply_text_overrides_step(state, details_state)

    if EXPORT_RESULTS:
        _export_step(state)

    _print_summary(state)


if __name__ == "__main__":
    main()
