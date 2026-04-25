from __future__ import annotations

from pathlib import Path

from config import project_peak_position_settings
from math_and_physics_models import constants as const

"""
Project settings for the residual-stress analysis stage.

This configuration starts from an exported peak-position CSV and contains only
stress-analysis assumptions: material constants, hkl, filtering, and output
paths. Peak fitting and ROI settings remain in project_peak_position_settings.
"""

PROJECT_CONFIG = project_peak_position_settings.PROJECT_CONFIG

PEAK_POSITION_RUN_LABEL = "1_run"
PEAK_POSITION_RUN_ARTIFACTS = PROJECT_CONFIG.build_run_artifacts(PEAK_POSITION_RUN_LABEL)
PEAK_POSITIONS_CSV_PATH = r"C:\Users\ludwig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\AISI304 chi, phi scan V5 (25min belichtung)\results\peak_positions\Aisi304__2_run__220__peak_positions.csv"

STRESS_ANALYSIS_LABEL = "plane_stress_unweighted_1"
OUTPUT_DIR = Path(PROJECT_CONFIG.data_folder_path) / "results" / "Stress_analysis"
OUTPUT_PDF = OUTPUT_DIR / f"{PROJECT_CONFIG.series_id}__{STRESS_ANALYSIS_LABEL}__stress_analysis.pdf"
OUTPUT_JSON = OUTPUT_DIR / f"{PROJECT_CONFIG.series_id}__{STRESS_ANALYSIS_LABEL}__stress_analysis.json"

# First implementation target: isotropic, near-surface plane-stress model.
STRESS_MODEL = "plane_stress_unweighted"
S1_hkl = -1.28e-6      # 1/MPa
S2_hkl = 11.34e-6      # 1/MPa
STRESS_FREE_D_SPACING_ANGSTROM: float | None = None

# Fit filtering. Flagged points can still be inspected in diagnostics, but the
# first stress estimate should start from the accepted peak-position set.
EXCLUDE_FLAGGED_RESULTS = True
IGNORED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
ANGLE_MATCH_TOLERANCE_DEG = 1e-3

# Explicit current limitations. Keep these visible in reports until implemented.
USE_WEIGHTED_LEAST_SQUARES = False
APPLY_LORENTZ_POLARIZATION_CORRECTION = False
APPLY_PENETRATION_DEPTH_CORRECTION = False
