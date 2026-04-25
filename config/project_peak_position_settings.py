from __future__ import annotations

from pathlib import Path

from fit_logic.peak_fitting_engine import AdaptiveRoiRefitConfig, FitQualityConfig, ScanFitPreset
from pipeline.project_run_config import XrdMeasurementSeriesConfig

"""
Projektweite Einstellungen fuer eine Messreihe:
Datenordner, Ergebnisordner, Fit-Qualitaetskriterien und Standard-ROI-Strategie.
Fuer andere Messungen/Proben kannst du diese Datei kopieren oder eine zweite
Settings-Datei anlegen.
"""

DATA_FOLDER_PATH = r"C:\Users\ludwig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\AISI304 chi, phi scan V5 (25min belichtung)"

PROJECT_CONFIG = XrdMeasurementSeriesConfig(
    series_id="Aisi304",
    peak_label="220",
    data_folder_path=DATA_FOLDER_PATH,
    input_mode="raw_folder",
    master_files=(

    ),
    raw_file_glob="*.raw",
    output_dir=str(Path(DATA_FOLDER_PATH) / "results" / "peak_positions"),
)

FIT_QUALITY_CONFIG = FitQualityConfig(
    relative_rmse_threshold=0.15,
    absolute_rmse_threshold=None,
    roi_edge_margin_fraction=0.05,
    roi_edge_margin_deg_min=0.02,
    center_offset_fraction=0.35,
    bound_hit_fraction=0.02,
)

DEFAULT_ROI_STRATEGY = ScanFitPreset(
    default_roi_half_width_deg=2.0,
    adaptive_refit=AdaptiveRoiRefitConfig(
        enabled=True,
        left_margin_fwhm=4,
        right_margin_fwhm=4,
    ),
)


