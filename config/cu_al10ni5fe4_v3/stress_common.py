from __future__ import annotations

from pathlib import Path

from .datasets import STRESS_ANALYSIS_ROOT
from .peak_common import PEAK_POSITION_RUN_LABEL, build_project_config


def build_stress_paths(
    dataset_id: str,
    peak_position_run_label: str = PEAK_POSITION_RUN_LABEL,
    stress_selection_label: str = "baseline",
) -> tuple[object, object, str, str, Path, Path, Path]:
    project_config = build_project_config(dataset_id)
    peak_position_run_artifacts = project_config.build_run_artifacts(peak_position_run_label)
    stress_analysis_label = stress_selection_label
    output_dir = STRESS_ANALYSIS_ROOT / dataset_id / stress_selection_label
    output_pdf = output_dir / f"{project_config.series_id}__{stress_analysis_label}__stress_analysis.pdf"
    output_json = output_dir / f"{project_config.series_id}__{stress_analysis_label}__stress_analysis.json"
    return (
        project_config,
        peak_position_run_artifacts,
        str(peak_position_run_artifacts.output_csv),
        stress_analysis_label,
        output_dir,
        output_pdf,
        output_json,
    )
