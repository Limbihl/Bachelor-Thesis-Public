from __future__ import annotations

from .peak_common import (
    DEFAULT_FIT_PRESET,
    FIT_QUALITY_CONFIG,
    FIXED_ROI_BOUNDS_DEG,
    PEAK_POSITION_RUN_LABEL,
    build_project_config,
)


DATASET_ID = "y_m1_phi_osc_xsum"
PROJECT_CONFIG = build_project_config(DATASET_ID)
