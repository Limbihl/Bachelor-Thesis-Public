from __future__ import annotations

from .stress_common import build_stress_paths


DATASET_ID = "y_p1_phi_osc_xsum"
PEAK_POSITION_INPUT_LABEL = "fixed_roi"
STRESS_SELECTION_LABEL = "baseline"

STRESS_MODEL = "plane_stress_weighted_d_spacing"

# Diffraction elastic constants for Cu {111}, Kroener/self-consistent approximation.
# The sin^2(psi) formulation uses S1^{hkl} and (1/2)S2^{hkl};
# therefore the half-S2 value is stored directly.
S1_HKL = -1.95e-6
HALF_S2_HKL = 8.24e-6
STRESS_FREE_D_SPACING_ANGSTROM: float | None = None

# Dataset-specific filtering. Edit these values only for this measurement point.
EXCLUDE_BY_QUALITY_FLAGS = False
EXCLUDE_ALL_QUALITY_FLAGS = False
EXCLUDED_QUALITY_FLAGS: set[str] = {
    # "fit_parameter_ka1_two_theta_deg_std_high_absolute",
    # "fit_rmse_high_relative",
}

ACCEPTED_FIT_STATUSES: set[str] = {
    "auto_ok",
    "auto_flagged",
    "manual_visual_accepted",
    "manual_override_applied",
}
MAX_KA1_TWO_THETA_STD_DEG: float | None = None
MAX_RELATIVE_RMSE: float | None = None
MIN_AMPLITUDE_COUNTS: float | None = None
MIN_AMPLITUDE_OVER_RMSE: float | None = None

IGNORED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
ANGLE_MATCH_TOLERANCE_DEG = 1e-3

(
    PROJECT_CONFIG,
    PEAK_POSITION_RUN_ARTIFACTS,
    PEAK_POSITIONS_CSV_PATH,
    STRESS_ANALYSIS_LABEL,
    OUTPUT_DIR,
    OUTPUT_PDF,
    OUTPUT_JSON,
) = build_stress_paths(
    DATASET_ID,
    peak_position_run_label=PEAK_POSITION_INPUT_LABEL,
    stress_selection_label=STRESS_SELECTION_LABEL,
)
