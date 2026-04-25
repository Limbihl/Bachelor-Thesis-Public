from __future__ import annotations

"""
Plot fits from an existing peak-position RunState without changing it.

The JSON state file provides the stored ScanFitDefinition. DATA_FOLDER_PATH can
optionally point to the folder with the matching RAW/CSV scan files; this is
useful when the paths stored in the JSON are stale or from another machine.
"""

from dataclasses import replace
from pathlib import Path

from data_io import read_raw_to_cvs
from fit_logic import peak_fitting_engine
from pipeline import core_pipeline_manager, scan_target_selection
from plotting_engine import plot_visualization_engine

# State JSON created by run_peak_positions.py. If this is None, the script
# searches DATA_FOLDER_PATH recursively and requires exactly one matching file.
STATE_FILE_PATH: str | None =r"C:\Users\ludwig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\AISI304 chi, phi scan V5 (25min belichtung)\results\peak_positions\Aisi304__2_run__220__state.json"
STATE_FILE_GLOB = "*__state.json"

# Optional: folder containing matching .raw/.csv files. If None, the script uses
# csv_path values stored in the JSON and falls back to the JSON data folder.
DATA_FOLDER_PATH: str | None = (
     r"C:\Users\ludwig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\AISI304 chi, phi scan V5 (25min belichtung)"
)
CONVERT_MISSING_RAW_TO_CSV = True

# This is only used in plot titles; the actual fit definition comes from JSON.
PEAK_LABEL = "220"

# Example for "selected": [(45.0, 25.0), (45.0, 35.0)]
# Example for "filtered": FILTER_PHI_VALUES = [45.0], FILTER_PSI_RANGE_DEG = (25.0, 90.0)
TARGET_SCOPE = "all"  # "all", "selected", or "filtered"
SELECTED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
FILTER_PHI_VALUES: list[float] = [
    # 45.0,
]
FILTER_PSI_VALUES: list[float] = [
    # 25.0,
]
FILTER_PSI_RANGE_DEG: tuple[float, float] | None = None
ANGLE_MATCH_TOLERANCE_DEG = 1e-3

GALLERY_COLUMNS = 2
GALLERY_MAX_PLOTS_PER_FIGURE = 6
SHOW_PLOTS = False
SAVE_TO_PDF = True
# None writes a PDF next to the state file.
PDF_OUTPUT_PATH: str | None = None


def _resolve_state_file_path() -> Path:
    if STATE_FILE_PATH is not None:
        return Path(STATE_FILE_PATH)
    if DATA_FOLDER_PATH is None:
        raise ValueError("Set STATE_FILE_PATH or DATA_FOLDER_PATH.")

    data_folder_path = Path(DATA_FOLDER_PATH)
    state_paths = sorted(data_folder_path.rglob(STATE_FILE_GLOB))
    if len(state_paths) == 1:
        return state_paths[0]
    if not state_paths:
        raise FileNotFoundError(f"No state file matching {STATE_FILE_GLOB!r} found under {data_folder_path}")

    candidate_list = "\n".join(f"  {state_path}" for state_path in state_paths[:10])
    raise ValueError(
        "Multiple state files found. Set STATE_FILE_PATH explicitly.\n"
        f"Candidates:\n{candidate_list}"
    )


def _load_state() -> tuple[Path, core_pipeline_manager.RunState]:
    state_path = _resolve_state_file_path()
    print(f"State file: {state_path}")
    if not state_path.exists():
        raise FileNotFoundError(f"State file not found: {state_path}")
    return state_path, core_pipeline_manager.load_run_state(state_path)


def _resolve_pdf_output_path(state_path: Path) -> Path:
    if PDF_OUTPUT_PATH is not None:
        return Path(PDF_OUTPUT_PATH)
    state_stem = state_path.stem.removesuffix("__state")
    return state_path.with_name(f"{state_stem}__saved_fit_plots.pdf")


def _select_fit_plot_targets(
    state: core_pipeline_manager.RunState,
) -> list[core_pipeline_manager.ScanReference]:
    return scan_target_selection.select_scan_targets_by_scope(
        state=state,
        target_scope=TARGET_SCOPE,
        selected_angle_targets=SELECTED_ANGLE_TARGETS,
        filter_phi_values=FILTER_PHI_VALUES,
        filter_psi_values=FILTER_PSI_VALUES,
        filter_psi_range_deg=FILTER_PSI_RANGE_DEG,
        angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
    )


def _data_folder_path_from_state(state: core_pipeline_manager.RunState) -> Path:
    if DATA_FOLDER_PATH is not None:
        return Path(DATA_FOLDER_PATH)
    return Path(state.run_metadata.data_folder_path)


def _resolve_scan_csv_path(
    state: core_pipeline_manager.RunState,
    scan_reference: core_pipeline_manager.ScanReference,
) -> Path:
    data_folder_path = _data_folder_path_from_state(state)
    stored_csv_path = Path(scan_reference.csv_path)

    candidate_csv_paths: list[Path] = []
    if DATA_FOLDER_PATH is not None:
        candidate_csv_paths.append(data_folder_path / scan_reference.csv_file)
    candidate_csv_paths.extend(
        [
            stored_csv_path,
            data_folder_path / scan_reference.csv_file,
        ]
    )

    for csv_path in candidate_csv_paths:
        if csv_path.exists():
            return csv_path

    csv_path = candidate_csv_paths[0]
    raw_path = data_folder_path / scan_reference.raw_file if scan_reference.raw_file else csv_path.with_suffix(".raw")
    if not raw_path.exists():
        raise FileNotFoundError(f"CSV not found and matching RAW file is missing: {csv_path}")

    if not CONVERT_MISSING_RAW_TO_CSV:
        raise FileNotFoundError(
            f"CSV not found for {scan_reference.scan_id}: {csv_path}. "
            "Set CONVERT_MISSING_RAW_TO_CSV=True to create it from RAW."
        )

    print(f"Converting on the fly: {raw_path.name} -> {csv_path.name}")
    conversion_success = read_raw_to_cvs.convert_raw_scan_to_csv(str(raw_path), str(csv_path))
    if not conversion_success:
        raise RuntimeError(f"RAW to CSV conversion failed for {raw_path}")
    return csv_path


def _scan_reference_with_resolved_csv_path(
    scan_reference: core_pipeline_manager.ScanReference,
    csv_path: Path,
) -> core_pipeline_manager.ScanReference:
    return replace(
        scan_reference,
        csv_path=str(csv_path),
        csv_file=csv_path.name,
        raw_file=scan_reference.raw_file or csv_path.with_suffix(".raw").name,
        converted=csv_path.exists(),
    )


def main() -> None:
    state_path, state = _load_state()
    quality_config = state.run_metadata.fit_quality_config.to_config()
    target_scan_references = _select_fit_plot_targets(state)
    print(f"Fit plot targets: {len(target_scan_references)}")

    fit_entries: list[
        tuple[
            core_pipeline_manager.ScanReference,
            peak_fitting_engine.ScanFitDefinition,
            peak_fitting_engine.PeakFitResult,
        ]
    ] = []
    skipped_scan_ids: list[str] = []
    for scan_reference in target_scan_references:
        existing_record = state.results.get(scan_reference.scan_id)
        if existing_record is None:
            skipped_scan_ids.append(scan_reference.scan_id)
            continue

        csv_path = _resolve_scan_csv_path(state, scan_reference)
        resolved_scan_reference = _scan_reference_with_resolved_csv_path(scan_reference, csv_path)
        fit_definition = existing_record.scan_fit_definition
        fit_result = peak_fitting_engine.fit_peak_file_with_definition(
            str(csv_path),
            definition=fit_definition,
            quality_config=quality_config,
        )
        fit_entries.append((resolved_scan_reference, fit_definition, fit_result))

    if skipped_scan_ids:
        print(f"Skipped scans without saved state result: {len(skipped_scan_ids)}")

    pdf_output_path = _resolve_pdf_output_path(state_path) if SAVE_TO_PDF else None
    plot_visualization_engine.show_fit_gallery(
        fit_entries,
        peak_label=PEAK_LABEL,
        run_display_name=state.run_metadata.run_stem,
        columns=GALLERY_COLUMNS,
        max_plots_per_figure=GALLERY_MAX_PLOTS_PER_FIGURE,
        pdf_output_path=pdf_output_path,
        show_plots=SHOW_PLOTS,
    )


if __name__ == "__main__":
    main()
