from __future__ import annotations

"""
Plot a unified peak-fit diagnostics report from a saved peak-fit-details JSON.

The detailed artifact is written by run_peak_positions.py alongside the regular
state JSON and the compact peak-position CSV. This script does not refit scans.
It reads one persisted diagnostic source and can generate:

- one sin^2(psi)-style overview page
- detailed per-scan fit pages
"""

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import peak_fit_details_store
from plotting_engine import plot_visualization_engine


STRESS_CONFIG_MODULES = [
    "config.cu_al10ni5fe4_v3.stress_y_m1_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p1_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p3_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p5_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p7_static_fixed_roi",
]

# Peak-fit-details JSON created by scripts/run_peak_positions.py. If this is
# None, the script searches DATA_FOLDER_PATH recursively and requires exactly
# one matching file.
DETAILS_FILE_PATH: str | None = None
DETAILS_FILE_GLOB = "*__peak_fit_details.json"

# Optional base folder used for recursive search when DETAILS_FILE_PATH is not
# set.
DATA_FOLDER_PATH: str | None = None

TARGET_SCOPE = "all"  # "all", "selected", or "filtered"
SELECTED_ANGLE_TARGETS: list[tuple[float, float]] = [
    # (phi_deg, psi_deg),
]
FILTER_PHI_VALUES: list[float] = [
    # 0.0,
    # 45.0,
    # 90.0,
    # 135.0,
]
FILTER_PSI_VALUES: list[float] = [
    # 25.0,
]
FILTER_PSI_RANGE_DEG: tuple[float, float] | None = None
ANGLE_MATCH_TOLERANCE_DEG = 1e-3

INCLUDE_OVERVIEW_PAGE = True
INCLUDE_DETAIL_PAGES = False

# Overview filtering checks only these flag names. Leave peak-shape-only flags
# out of this set when they should stay visible in the overview.
FILTER_OVERVIEW_BY_QUALITY_FLAGS = False
OVERVIEW_EXCLUDE_ALL_QUALITY_FLAGS = False  # True excludes every fit with any quality flag.
OVERVIEW_EXCLUDED_QUALITY_FLAGS = {
    #"fit_rmse_high_relative",
    #"fit_rmse_high_absolute",
    #"fit_ka1_two_theta_near_left_roi_edge",
    #"fit_ka1_two_theta_near_right_roi_edge",
    #"fit_ka1_two_theta_far_from_roi_reference",
    #"fit_parameter_ka1_two_theta_deg_std_high_absolute",
    #"fit_parameter_ka1_two_theta_deg_std_not_finite",
    #"fit_parameter_ka1_two_theta_deg_std_high_relative",
}

SHOW_PLOTS = False
SAVE_TO_PDF = True
# None writes the PDF next to the details file. In batch mode this is ignored.
PDF_OUTPUT_PATH: str | None = None


def _resolve_details_file_path() -> Path:
    if DETAILS_FILE_PATH is not None:
        return Path(DETAILS_FILE_PATH)
    if DATA_FOLDER_PATH is None:
        raise ValueError("Set DETAILS_FILE_PATH or DATA_FOLDER_PATH.")

    data_folder_path = Path(DATA_FOLDER_PATH)
    details_paths = sorted(data_folder_path.rglob(DETAILS_FILE_GLOB))
    if len(details_paths) == 1:
        return details_paths[0]
    if not details_paths:
        raise FileNotFoundError(f"No peak-fit-details file matching {DETAILS_FILE_GLOB!r} found under {data_folder_path}")

    candidate_list = "\n".join(f"  {details_path}" for details_path in details_paths[:10])
    raise ValueError(
        "Multiple peak-fit-details files found. Set DETAILS_FILE_PATH explicitly.\n"
        f"Candidates:\n{candidate_list}"
    )


def _load_details_state(details_path: Path | None = None) -> tuple[Path, peak_fit_details_store.PeakFitDetailsState]:
    if details_path is None:
        details_path = _resolve_details_file_path()
    print(f"Peak-fit-details file: {details_path}")
    if not details_path.exists():
        raise FileNotFoundError(f"Peak-fit-details file not found: {details_path}")
    return details_path, peak_fit_details_store.load_peak_fit_details_state(details_path)


def _resolve_pdf_output_path(details_path: Path) -> Path:
    if PDF_OUTPUT_PATH is not None:
        return Path(PDF_OUTPUT_PATH)
    details_stem = details_path.stem.removesuffix("__peak_fit_details")
    return details_path.with_name(f"{details_stem}__peak_fit_diagnostics.pdf")


def _resolve_batch_pdf_output_path(details_path: Path) -> Path:
    details_stem = details_path.stem.removesuffix("__peak_fit_details")
    return details_path.with_name(f"{details_stem}__peak_fit_diagnostics.pdf")


def _angle_matches_any_target(
    angle_deg: float,
    target_angles_deg: list[float],
    angle_tolerance_deg: float = 1e-3,
) -> bool:
    return any(abs(angle_deg - target_angle_deg) <= angle_tolerance_deg for target_angle_deg in target_angles_deg)


def _find_record_by_angle(
    records: list[peak_fit_details_store.PeakFitDetailsRecord],
    phi_deg: float,
    psi_deg: float,
    angle_tolerance_deg: float,
) -> peak_fit_details_store.PeakFitDetailsRecord:
    matches = [
        record
        for record in records
        if abs(record.phi_deg - phi_deg) <= angle_tolerance_deg
        and abs(record.psi_deg - psi_deg) <= angle_tolerance_deg
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous record lookup for phi={phi_deg}, psi={psi_deg} with tolerance {angle_tolerance_deg}."
        )
    raise KeyError(f"No record found for phi={phi_deg}, psi={psi_deg}.")


def _select_target_records(
    details_state: peak_fit_details_store.PeakFitDetailsState,
) -> list[peak_fit_details_store.PeakFitDetailsRecord]:
    records = sorted(details_state.results.values(), key=lambda record: (record.phi_deg, record.psi_deg))
    if TARGET_SCOPE == "all":
        return records

    if TARGET_SCOPE == "selected":
        return [
            _find_record_by_angle(
                records,
                phi_deg=phi_deg,
                psi_deg=psi_deg,
                angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
            )
            for phi_deg, psi_deg in SELECTED_ANGLE_TARGETS
        ]

    if TARGET_SCOPE != "filtered":
        raise ValueError("TARGET_SCOPE must be 'all', 'selected', or 'filtered'.")

    selected_records: list[peak_fit_details_store.PeakFitDetailsRecord] = []
    psi_bounds_deg = None if FILTER_PSI_RANGE_DEG is None else tuple(sorted(FILTER_PSI_RANGE_DEG))
    for record in records:
        if FILTER_PHI_VALUES and not _angle_matches_any_target(
            record.phi_deg,
            FILTER_PHI_VALUES,
            angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
        ):
            continue
        if FILTER_PSI_VALUES and not _angle_matches_any_target(
            record.psi_deg,
            FILTER_PSI_VALUES,
            angle_tolerance_deg=ANGLE_MATCH_TOLERANCE_DEG,
        ):
            continue
        if psi_bounds_deg is not None and not (psi_bounds_deg[0] <= record.psi_deg <= psi_bounds_deg[1]):
            continue
        selected_records.append(record)
    return selected_records


def _run_report(details_path: Path, pdf_output_path: Path | None) -> None:
    details_path, details_state = _load_details_state(details_path)
    target_records = _select_target_records(details_state)
    print(f"Diagnostic targets: {len(target_records)}")

    plot_visualization_engine.show_peak_fit_diagnostic_report(
        target_records,
        peak_label=details_state.metadata.peak_label,
        run_display_name=details_state.metadata.run_stem,
        pdf_output_path=pdf_output_path,
        show_plots=SHOW_PLOTS,
        filter_overview_by_quality_flags=FILTER_OVERVIEW_BY_QUALITY_FLAGS,
        overview_excluded_quality_flags=OVERVIEW_EXCLUDED_QUALITY_FLAGS,
        overview_exclude_all_quality_flags=OVERVIEW_EXCLUDE_ALL_QUALITY_FLAGS,
        include_overview_page=INCLUDE_OVERVIEW_PAGE,
        include_detail_pages=INCLUDE_DETAIL_PAGES,
    )


def _run_config_batch() -> None:
    for module_name in STRESS_CONFIG_MODULES:
        config = importlib.import_module(module_name)
        details_path = Path(config.PEAK_POSITION_RUN_ARTIFACTS.fit_details_file)
        pdf_output_path = _resolve_batch_pdf_output_path(details_path) if SAVE_TO_PDF else None
        print(f"Running diagnostics for {module_name}")
        _run_report(details_path, pdf_output_path)


def main() -> None:
    if STRESS_CONFIG_MODULES:
        _run_config_batch()
        return

    details_path = _resolve_details_file_path()
    pdf_output_path = _resolve_pdf_output_path(details_path) if SAVE_TO_PDF else None
    _run_report(details_path, pdf_output_path)


if __name__ == "__main__":
    main()
