from __future__ import annotations

from fit_logic.peak_fitting_engine import (
    AdaptiveRoiRefitConfig,
    FitParameterPatch,
    FitQualityConfig,
    ParameterQualityRule,
    PeakParameterPatchSet,
    PeakParameterQualityConfig,
    ScanFitPreset,
)
from pipeline.project_run_config import XrdMeasurementSeriesConfig

from .datasets import PEAK_ANALYSIS_ROOT, get_dataset


PEAK_LABEL = "111"
RAW_FILE_GLOB = "*.raw"

# Main run used for the current comparison and stress-analysis exports.
PEAK_POSITION_RUN_LABEL = "fixed_roi"
FIXED_ROI_BOUNDS_DEG = (64.0, 67.5)


def build_project_config(dataset_id: str) -> XrdMeasurementSeriesConfig:
    dataset = get_dataset(dataset_id)
    return XrdMeasurementSeriesConfig(
        series_id=f"ANSTO-3-1_{dataset.dataset_id}",
        peak_label=PEAK_LABEL,
        data_folder_path=str(dataset.data_folder),
        input_mode="raw_folder",
        master_files=(),
        raw_file_glob=RAW_FILE_GLOB,
        output_dir=str(PEAK_ANALYSIS_ROOT / dataset.dataset_id),
    )


FIT_QUALITY_CONFIG = FitQualityConfig(
    relative_rmse_threshold=0.09,
    absolute_rmse_threshold=None,
    ka1_roi_edge_margin_fraction=0.05,
    ka1_roi_edge_margin_deg_min=0.02,
    ka1_roi_reference_offset_fraction=0.35,
    parameter_quality=PeakParameterQualityConfig(
        amplitude=ParameterQualityRule(
            bound_margin_fraction=0.02,
            relative_std_max=0.25,
        ),
        ka1_two_theta_deg=ParameterQualityRule(
            bound_margin_fraction=None,
            absolute_std_max=0.01,
        ),
        fwhm_deg=ParameterQualityRule(
            bound_margin_fraction=None,
            absolute_std_max=0.08,
            relative_std_max=0.30,
        ),
        eta=ParameterQualityRule(
            bound_margin_fraction=None,
            absolute_std_max=None,
        ),
        background_at_x0=ParameterQualityRule(
            bound_margin_fraction=0.02,
            relative_std_max=0.20,
        ),
    ),
)


AUTO_ADAPTIVE_FIT_PRESET = ScanFitPreset(
    default_roi_half_width_deg=2.0,
    parameter_updates=PeakParameterPatchSet(
        background_at_x0=FitParameterPatch(
            lower=0,
            upper=1500,
        ),
    ),
    adaptive_refit=AdaptiveRoiRefitConfig(
        enabled=True,
        left_margin_fwhm=4,
        right_margin_fwhm=4,
    ),
)


FIXED_ROI_FIT_PRESET = ScanFitPreset(
    default_roi_half_width_deg=2.0,
    roi_override=FIXED_ROI_BOUNDS_DEG,
    parameter_updates=PeakParameterPatchSet(
        background_at_x0=FitParameterPatch(
            lower=0,
            upper=1500,
        ),
    ),
    adaptive_refit=None,
)


DEFAULT_FIT_PRESET = FIXED_ROI_FIT_PRESET
