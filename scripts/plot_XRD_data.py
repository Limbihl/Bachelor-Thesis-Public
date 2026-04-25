from __future__ import annotations

"""
Plot XRD scan data directly from a folder.

The folder may contain RAW files, CSV files, or both. Missing CSV files are
created from matching RAW files when CONVERT_MISSING_RAW_TO_CSV is enabled.
Phi/psi filtering is only possible when angle metadata is available, normally
from the matching RAW file header.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from data_io import read_raw_to_cvs
from fit_logic import peak_fitting_engine
from plotting_engine import plot_visualization_engine


# Folder with .raw and/or .csv scan files.
DATA_FOLDER_PATH = (
    r"C:\Users\ludwig\OneDrive - TUM\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\RSXRD\AISI304 chi, phi scan V5 (25min belichtung)"
)

RAW_FILE_GLOB = "*.raw"
CSV_FILE_GLOB = "*.csv"
SEARCH_RECURSIVELY = False
CONVERT_MISSING_RAW_TO_CSV = True

# Optional angle filters. If both VALUES and RANGE are set for one angle, a scan
# matches that angle when it matches either the value list or the range.
PHI_VALUES_DEG: list[float] = [
    # 45.0,
]
PHI_RANGE_DEG: tuple[float, float] | None = None
PSI_VALUES_DEG: list[float] = [
    # 25.0,
]
PSI_RANGE_DEG: tuple[float, float] | None = None
ANGLE_MATCH_TOLERANCE_DEG = 1e-3

# CSV-only files without matching RAW metadata can be plotted when no angle
# filters are active. When filters are active, keeping them would be misleading.
INCLUDE_FILES_WITHOUT_ANGLE_METADATA_WHEN_FILTERED = False

# The main PDF/view uses a geometry grid: columns are phi, rows are psi.
MAX_PHI_COLUMNS_PER_PAGE = 3
MAX_PSI_ROWS_PER_PAGE = 4

# Files without phi/psi metadata cannot be placed in the geometry grid. If they
# are selected, they are appended as simple list pages.
UNGROUPED_GALLERY_COLUMNS = 3
UNGROUPED_MAX_PLOTS_PER_FIGURE = 9
SHOW_PLOTS = False
SAVE_TO_PDF = True
# None writes xrd_data_preview.pdf into DATA_FOLDER_PATH.
PDF_OUTPUT_PATH: str | None = None


@dataclass(frozen=True)
class XrdDataFile:
    csv_path: Path
    raw_path: Path | None
    phi_deg: float | None
    psi_deg: float | None


def _iter_paths(folder_path: Path, pattern: str) -> list[Path]:
    if SEARCH_RECURSIVELY:
        return sorted(folder_path.rglob(pattern))
    return sorted(folder_path.glob(pattern))


def _load_raw_angles(raw_path: Path) -> tuple[float | None, float | None]:
    try:
        metadata = read_raw_to_cvs.load_raw_header_metadata(str(raw_path))
    except ValueError as exc:
        print(f"WARNING: Could not read RAW metadata from {raw_path.name}: {exc}")
        return None, None
    return metadata.get("phi_deg"), metadata.get("psi_deg")


def _ensure_csv_for_raw(raw_path: Path) -> Path | None:
    csv_path = raw_path.with_suffix(".csv")
    if csv_path.exists():
        return csv_path

    if not CONVERT_MISSING_RAW_TO_CSV:
        print(f"WARNING: Missing CSV for {raw_path.name}; skipping because conversion is disabled.")
        return None

    print(f"Converting on the fly: {raw_path.name} -> {csv_path.name}")
    conversion_success = read_raw_to_cvs.convert_raw_scan_to_csv(str(raw_path), str(csv_path))
    if not conversion_success:
        print(f"WARNING: Conversion failed for {raw_path.name}; skipping.")
        return None
    return csv_path


def _angle_matches_selection(
    angle_deg: float | None,
    selected_values_deg: list[float],
    selected_range_deg: tuple[float, float] | None,
) -> bool:
    has_value_filter = bool(selected_values_deg)
    has_range_filter = selected_range_deg is not None
    if not has_value_filter and not has_range_filter:
        return True

    if angle_deg is None:
        return False

    matches_value = has_value_filter and any(
        abs(angle_deg - selected_value_deg) <= ANGLE_MATCH_TOLERANCE_DEG
        for selected_value_deg in selected_values_deg
    )
    if has_range_filter:
        range_min_deg, range_max_deg = sorted(selected_range_deg)
        matches_range = (
            range_min_deg - ANGLE_MATCH_TOLERANCE_DEG
            <= angle_deg
            <= range_max_deg + ANGLE_MATCH_TOLERANCE_DEG
        )
    else:
        matches_range = False

    return matches_value or matches_range


def _angle_filters_are_active() -> bool:
    return bool(PHI_VALUES_DEG or PHI_RANGE_DEG or PSI_VALUES_DEG or PSI_RANGE_DEG)


def _entry_matches_angle_filters(entry: XrdDataFile) -> bool:
    if entry.phi_deg is None or entry.psi_deg is None:
        return not _angle_filters_are_active() or INCLUDE_FILES_WITHOUT_ANGLE_METADATA_WHEN_FILTERED

    return _angle_matches_selection(entry.phi_deg, PHI_VALUES_DEG, PHI_RANGE_DEG) and _angle_matches_selection(
        entry.psi_deg,
        PSI_VALUES_DEG,
        PSI_RANGE_DEG,
    )


def _discover_xrd_data_files(folder_path: Path) -> list[XrdDataFile]:
    raw_paths = _iter_paths(folder_path, RAW_FILE_GLOB)
    csv_paths = _iter_paths(folder_path, CSV_FILE_GLOB)
    raw_paths_by_stem = {raw_path.with_suffix("").resolve(): raw_path for raw_path in raw_paths}

    entries: list[XrdDataFile] = []
    seen_csv_paths: set[Path] = set()

    for raw_path in raw_paths:
        phi_deg, psi_deg = _load_raw_angles(raw_path)
        candidate_entry = XrdDataFile(
            csv_path=raw_path.with_suffix(".csv"),
            raw_path=raw_path,
            phi_deg=None if phi_deg is None else float(phi_deg),
            psi_deg=None if psi_deg is None else float(psi_deg),
        )
        if not _entry_matches_angle_filters(candidate_entry):
            continue

        csv_path = _ensure_csv_for_raw(raw_path)
        if csv_path is None:
            continue
        entries.append(
            XrdDataFile(
                csv_path=csv_path,
                raw_path=raw_path,
                phi_deg=candidate_entry.phi_deg,
                psi_deg=candidate_entry.psi_deg,
            )
        )
        seen_csv_paths.add(csv_path.resolve())

    for csv_path in csv_paths:
        if csv_path.resolve() in seen_csv_paths:
            continue

        matching_raw_path = raw_paths_by_stem.get(csv_path.with_suffix("").resolve())
        if matching_raw_path is not None:
            phi_deg, psi_deg = _load_raw_angles(matching_raw_path)
        else:
            phi_deg, psi_deg = None, None

        entries.append(
            XrdDataFile(
                csv_path=csv_path,
                raw_path=matching_raw_path,
                phi_deg=None if phi_deg is None else float(phi_deg),
                psi_deg=None if psi_deg is None else float(psi_deg),
            )
        )

    return sorted(
        entries,
        key=lambda entry: (
            math.inf if entry.phi_deg is None else entry.phi_deg,
            math.inf if entry.psi_deg is None else entry.psi_deg,
            entry.csv_path.name,
        ),
    )


def _format_angle_label(label: str, value_deg: float | None) -> str:
    if value_deg is None:
        return f"{label}=unknown"
    return f"{label}={value_deg:.3f} deg"


def _build_subplot_title(entry: XrdDataFile) -> str:
    angle_line = f"{_format_angle_label('phi', entry.phi_deg)}, {_format_angle_label('psi', entry.psi_deg)}"
    return f"{angle_line}\n{entry.csv_path.name}"


def _chunked(values: list[float], chunk_size: int) -> list[list[float]]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")
    return [values[start : start + chunk_size] for start in range(0, len(values), chunk_size)]


def _canonical_angle_value(angle_deg: float) -> float:
    if abs(angle_deg) <= ANGLE_MATCH_TOLERANCE_DEG:
        return 0.0
    return angle_deg


def _build_canonical_angle_mapping(values_deg: list[float]) -> tuple[dict[float, float], list[float]]:
    angle_mapping: dict[float, float] = {}
    if not values_deg:
        return angle_mapping, []

    clusters: list[list[float]] = []
    for value_deg in sorted(_canonical_angle_value(value) for value in values_deg):
        if not clusters or abs(value_deg - clusters[-1][-1]) > ANGLE_MATCH_TOLERANCE_DEG:
            clusters.append([value_deg])
        else:
            clusters[-1].append(value_deg)

    canonical_values: list[float] = []
    for cluster in clusters:
        canonical_value = round(sum(cluster) / len(cluster), 6)
        canonical_value = _canonical_angle_value(canonical_value)
        canonical_values.append(canonical_value)
        for value_deg in cluster:
            angle_mapping[value_deg] = canonical_value

    return angle_mapping, canonical_values


def _index_entries_by_phi_psi(
    entries: list[XrdDataFile],
    canonical_phi_by_value: dict[float, float],
    canonical_psi_by_value: dict[float, float],
) -> dict[tuple[float, float], XrdDataFile]:
    entries_by_angle: dict[tuple[float, float], XrdDataFile] = {}
    for entry in entries:
        if entry.phi_deg is None or entry.psi_deg is None:
            continue

        key = (
            canonical_phi_by_value[_canonical_angle_value(entry.phi_deg)],
            canonical_psi_by_value[_canonical_angle_value(entry.psi_deg)],
        )
        if key in entries_by_angle:
            print(
                "WARNING: Duplicate phi/psi angle; keeping first file and skipping duplicate: "
                f"phi={entry.phi_deg:.3f}, psi={entry.psi_deg:.3f}, file={entry.csv_path.name}"
            )
            continue
        entries_by_angle[key] = entry
    return entries_by_angle


def _plot_entry_on_axis(axis, entry: XrdDataFile, title: str | None = None) -> None:
    two_theta_deg, intensity_counts = peak_fitting_engine.load_scan_csv(str(entry.csv_path))
    plot_visualization_engine.plot_scan_preview(
        axis,
        two_theta_deg,
        intensity_counts,
        title=_build_subplot_title(entry) if title is None else title,
    )


def _mark_missing_grid_cell(axis, phi_deg: float, psi_deg: float) -> None:
    axis.text(
        0.5,
        0.5,
        "missing",
        ha="center",
        va="center",
        transform=axis.transAxes,
        color="gray",
    )
    axis.set_title(f"phi={phi_deg:.3f} deg, psi={psi_deg:.3f} deg")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)


def _resolve_pdf_output_path(folder_path: Path) -> Path:
    if PDF_OUTPUT_PATH is not None:
        return Path(PDF_OUTPUT_PATH)
    return folder_path / "xrd_data_preview.pdf"


def _save_and_optionally_close_figure(figure, pdf: PdfPages | None, show_plots: bool) -> None:
    if pdf is not None:
        pdf.savefig(figure)
    if not show_plots:
        plt.close(figure)


def _plot_phi_psi_grid_pages(
    entries: list[XrdDataFile],
    pdf: PdfPages | None,
    show_plots: bool,
) -> None:
    grid_entries = [entry for entry in entries if entry.phi_deg is not None and entry.psi_deg is not None]
    if not grid_entries:
        return

    raw_phi_values = [entry.phi_deg for entry in grid_entries if entry.phi_deg is not None]
    raw_psi_values = [entry.psi_deg for entry in grid_entries if entry.psi_deg is not None]
    canonical_phi_by_value, phi_values = _build_canonical_angle_mapping(raw_phi_values)
    canonical_psi_by_value, psi_values = _build_canonical_angle_mapping(raw_psi_values)
    phi_pages = _chunked(phi_values, MAX_PHI_COLUMNS_PER_PAGE)
    psi_pages = _chunked(psi_values, MAX_PSI_ROWS_PER_PAGE)
    entries_by_angle = _index_entries_by_phi_psi(
        grid_entries,
        canonical_phi_by_value=canonical_phi_by_value,
        canonical_psi_by_value=canonical_psi_by_value,
    )
    total_pages = len(phi_pages) * len(psi_pages)

    page_number = 0
    for phi_page in phi_pages:
        for psi_page in psi_pages:
            page_number += 1
            subplot_columns = len(phi_page)
            subplot_rows = len(psi_page)

            figure, axes = plt.subplots(
                subplot_rows,
                subplot_columns,
                figsize=(5 * subplot_columns, 3.8 * subplot_rows),
                squeeze=False,
            )
            phi_range_label = f"phi {phi_page[0]:.3f} to {phi_page[-1]:.3f} deg"
            psi_range_label = f"psi {psi_page[0]:.3f} to {psi_page[-1]:.3f} deg"
            figure.suptitle(
                f"XRD data preview | {phi_range_label} | {psi_range_label} | page {page_number}/{total_pages}",
                fontsize=13,
            )

            for row_index, psi_deg in enumerate(psi_page):
                for column_index, phi_deg in enumerate(phi_page):
                    axis = axes[row_index][column_index]
                    if row_index == 0:
                        axis.text(
                            0.5,
                            1.12,
                            f"phi={phi_deg:.3f} deg",
                            ha="center",
                            va="bottom",
                            transform=axis.transAxes,
                            fontsize=10,
                        )
                    if column_index == 0:
                        axis.text(
                            -0.18,
                            0.5,
                            f"psi={psi_deg:.3f} deg",
                            ha="right",
                            va="center",
                            rotation=90,
                            transform=axis.transAxes,
                            fontsize=10,
                        )

                    entry = entries_by_angle.get((phi_deg, psi_deg))
                    if entry is None:
                        _mark_missing_grid_cell(axis, phi_deg, psi_deg)
                        continue
                    _plot_entry_on_axis(axis, entry, title=entry.csv_path.name)

            figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.92))
            _save_and_optionally_close_figure(figure, pdf, show_plots)


def _plot_ungrouped_gallery_pages(
    entries: list[XrdDataFile],
    pdf: PdfPages | None,
    show_plots: bool,
) -> None:
    if not entries:
        return

    total_pages = math.ceil(len(entries) / UNGROUPED_MAX_PLOTS_PER_FIGURE)
    for page_start in range(0, len(entries), UNGROUPED_MAX_PLOTS_PER_FIGURE):
        page_entries = entries[page_start : page_start + UNGROUPED_MAX_PLOTS_PER_FIGURE]
        subplot_count = len(page_entries)
        subplot_columns = min(UNGROUPED_GALLERY_COLUMNS, subplot_count)
        subplot_rows = math.ceil(subplot_count / subplot_columns)

        figure, axes = plt.subplots(
            subplot_rows,
            subplot_columns,
            figsize=(5 * subplot_columns, 3.8 * subplot_rows),
            squeeze=False,
        )
        flat_axes = axes.flatten()
        page_number = page_start // UNGROUPED_MAX_PLOTS_PER_FIGURE + 1
        figure.suptitle(f"XRD data preview | files without phi/psi metadata | page {page_number}/{total_pages}", fontsize=13)

        for axis, entry in zip(flat_axes, page_entries):
            _plot_entry_on_axis(axis, entry)

        for axis in flat_axes[subplot_count:]:
            axis.set_visible(False)

        figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
        _save_and_optionally_close_figure(figure, pdf, show_plots)


def _plot_xrd_data_gallery(
    entries: list[XrdDataFile],
    pdf_output_path: Path | None = None,
    show_plots: bool = True,
) -> None:
    if not entries:
        print("No XRD data files selected.")
        return

    pdf = None
    if pdf_output_path is not None:
        pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        pdf = PdfPages(pdf_output_path)

    grid_entries = [entry for entry in entries if entry.phi_deg is not None and entry.psi_deg is not None]
    ungrouped_entries = [entry for entry in entries if entry.phi_deg is None or entry.psi_deg is None]

    try:
        _plot_phi_psi_grid_pages(grid_entries, pdf, show_plots)
        _plot_ungrouped_gallery_pages(ungrouped_entries, pdf, show_plots)

    finally:
        if pdf is not None:
            pdf.close()

    if pdf_output_path is not None:
        print(f"PDF written: {pdf_output_path}")
    if show_plots:
        plt.show(block=True)


def main() -> None:
    folder_path = Path(DATA_FOLDER_PATH)
    if not folder_path.exists():
        raise FileNotFoundError(f"Data folder not found: {folder_path}")

    entries = _discover_xrd_data_files(folder_path)
    selected_entries = [entry for entry in entries if _entry_matches_angle_filters(entry)]

    print(f"Discovered XRD data files: {len(entries)}")
    print(f"Selected XRD data files: {len(selected_entries)}")
    if _angle_filters_are_active():
        missing_metadata_count = sum(1 for entry in entries if entry.phi_deg is None or entry.psi_deg is None)
        if missing_metadata_count:
            print(
                "Files without phi/psi metadata cannot be angle-filtered: "
                f"{missing_metadata_count}"
            )

    pdf_output_path = _resolve_pdf_output_path(folder_path) if SAVE_TO_PDF else None
    _plot_xrd_data_gallery(
        selected_entries,
        pdf_output_path=pdf_output_path,
        show_plots=SHOW_PLOTS,
    )


if __name__ == "__main__":
    main()
