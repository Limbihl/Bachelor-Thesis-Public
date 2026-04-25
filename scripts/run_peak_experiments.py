from __future__ import annotations

from dataclasses import replace

from pipeline import core_pipeline_manager, fit_experiment_manager, scan_target_selection
from fit_logic.peak_fitting_engine import FitParameterPatch, PeakParameterPatchSet
from config import project_peak_position_settings

PROJECT_CONFIG = project_peak_position_settings.PROJECT_CONFIG
FIT_QUALITY_CONFIG = project_peak_position_settings.FIT_QUALITY_CONFIG
BASE_FIT_PRESET = project_peak_position_settings.DEFAULT_ROI_STRATEGY

# -----------------------------------------------------------------------------
# Experiment identity
EXPERIMENT_ID = "roi_bounds_guess_screening_1"
BASELINE_VARIANT_ID = "baseline"

# -----------------------------------------------------------------------------
# Variant definitions
EXPERIMENT_VARIANTS: list[fit_experiment_manager.FitVariantDefinition] = [
    fit_experiment_manager.FitVariantDefinition(
        variant_id="baseline",
        description="Current production fit config.",
        fit_preset=BASE_FIT_PRESET,
    ),
    fit_experiment_manager.FitVariantDefinition(
        variant_id="roi_narrow",
        description="Narrower automatic ROI around the detector header position.",
        fit_preset=replace(BASE_FIT_PRESET, default_roi_half_width_deg=1.5),
    ),
    fit_experiment_manager.FitVariantDefinition(
        variant_id="roi_wide",
        description="Wider automatic ROI for scans with broader shoulders or background trends.",
        fit_preset=replace(BASE_FIT_PRESET, default_roi_half_width_deg=2.5),
    ),
    fit_experiment_manager.FitVariantDefinition(
        variant_id="guess_background_700",
        description="Manual background_at_x0 initial guess while keeping auto bounds.",
        fit_preset=replace(
            BASE_FIT_PRESET,
            parameter_updates=PeakParameterPatchSet(
                background_at_x0=FitParameterPatch(value=700.0),
            ),
        ),
    ),
    fit_experiment_manager.FitVariantDefinition(
        variant_id="bounds_background_600_800",
        description="Constrain background_at_x0 to a narrow interval.",
        fit_preset=replace(
            BASE_FIT_PRESET,
            parameter_updates=PeakParameterPatchSet(
                background_at_x0=FitParameterPatch(lower=600.0, upper=800.0),
            ),
        ),
    ),
]

# -----------------------------------------------------------------------------
# Target scan selection
ANGLE_MATCH_TOLERANCE_DEG = 1e-3
TARGET_MODE = "all"  # "all", "selected", "filtered", or "state_status"
TARGET_SELECTED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
TARGET_FILTER_PHI_VALUES: list[float] = [
    # 45.0,
]
TARGET_FILTER_PSI_VALUES: list[float] = [
    # 25.0,
]
TARGET_FILTER_PSI_RANGE_DEG: tuple[float, float] | None = None
TARGET_STATUS_SOURCE_STATE_FILE: str | None = None
TARGET_STATUS_VALUES = {"auto_flagged", "auto_failed", "manual_visual_skipped"}

# -----------------------------------------------------------------------------
# Run behavior
RESUME_VARIANT_RUNS = True
SKIP_EXISTING_VARIANT_RESULTS = True
EXPORT_VARIANT_CSVS = True


def _resolve_target_scan_ids() -> list[str]:
    if TARGET_MODE == "state_status":
        if TARGET_STATUS_SOURCE_STATE_FILE is None:
            raise ValueError("TARGET_STATUS_SOURCE_STATE_FILE must be set for TARGET_MODE='state_status'.")
        selection_state = core_pipeline_manager.load_run_state(TARGET_STATUS_SOURCE_STATE_FILE)
        target_scan_references = scan_target_selection.select_scan_targets_by_status(selection_state, TARGET_STATUS_VALUES)
    else:
        if TARGET_MODE not in {"all", "selected", "filtered"}:
            raise ValueError("TARGET_MODE must be 'all', 'selected', 'filtered', or 'state_status'.")
        scan_references = PROJECT_CONFIG.load_scan_references()
        target_scan_references = scan_target_selection.select_scan_references_by_scope(
            scan_references=scan_references,
            target_scope=TARGET_MODE,
            selected_angle_targets=TARGET_SELECTED_ANGLE_TARGETS,
            filter_phi_values=TARGET_FILTER_PHI_VALUES,
            filter_psi_values=TARGET_FILTER_PSI_VALUES,
            filter_psi_range_deg=TARGET_FILTER_PSI_RANGE_DEG,
            angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
        )

    if not target_scan_references:
        raise ValueError("No target scans selected for the experiment.")
    return [scan_reference.scan_id for scan_reference in target_scan_references]


def main() -> None:
    manifest, manifest_path = fit_experiment_manager.run_fit_experiment(
        project_config=PROJECT_CONFIG,
        experiment_id=EXPERIMENT_ID,
        variants=EXPERIMENT_VARIANTS,
        fit_quality_config=FIT_QUALITY_CONFIG,
        target_scan_ids=_resolve_target_scan_ids(),
        baseline_variant_id=BASELINE_VARIANT_ID,
        resume=RESUME_VARIANT_RUNS,
        skip_existing_results=SKIP_EXISTING_VARIANT_RESULTS,
        export_results=EXPORT_VARIANT_CSVS,
    )
    fit_experiment_manager.print_experiment_summary(manifest, manifest_path)


if __name__ == "__main__":
    main()
