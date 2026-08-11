from __future__ import annotations

"""
Helpers for turning an XRD measurement-series config into concrete run files.

This module does not define optimizer settings. It builds stable run names,
state/output paths, and loads or initializes the persisted RunState for the
pipeline.
"""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re

from pipeline import core_pipeline_manager, peak_fit_details_store
from fit_logic.peak_fitting_engine import FitQualityConfig


def slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    cleaned = cleaned.strip("-")
    return cleaned or "unnamed"


def build_run_stem(series_id: str, run_label: str, peak_label: str) -> str:
    return "__".join(slug(part) for part in (series_id, run_label, peak_label) if part)


@dataclass(frozen=True)
class XrdMeasurementSeriesConfig:
    series_id: str
    peak_label: str
    data_folder_path: str
    # "dat": read scan references from the configured .dat master files.
    # "raw_folder": scan data_folder_path directly for matching .raw files.
    input_mode: str = "dat"
    # Used only when input_mode == "dat".
    master_files: tuple[str, ...] = ()
    # Used only when input_mode == "raw_folder".
    raw_file_glob: str = "*.raw"
    output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.input_mode not in {"dat", "raw_folder"}:
            raise ValueError("input_mode must be 'dat' or 'raw_folder'.")

    def output_dir_path(self) -> Path:
        if self.output_dir is not None:
            return Path(self.output_dir)
        return Path(self.data_folder_path) / "results" / "peak_positions"

    def configured_run_inputs(self) -> list[str]:
        if self.input_mode == "dat":
            return list(self.master_files)
        return [f"RAW_FOLDER:{self.raw_file_glob}"]

    def load_scan_references(self) -> list[core_pipeline_manager.ScanReference]:
        return core_pipeline_manager.load_scan_references(
            dat_filenames=list(self.master_files),
            data_folder_path=self.data_folder_path,
            input_mode=self.input_mode,
            raw_file_glob=self.raw_file_glob,
        )

    def build_run_artifacts(
        self,
        run_label: str,
        output_dir: str | Path | None = None,
    ) -> "PeakPositionRunArtifacts":
        resolved_output_dir = self.output_dir_path() if output_dir is None else Path(output_dir)
        run_stem = build_run_stem(self.series_id, run_label, self.peak_label)
        return PeakPositionRunArtifacts(
            run_label=run_label,
            run_stem=run_stem,
            state_file=resolved_output_dir / f"{run_stem}__state.json",
            output_csv=resolved_output_dir / f"{run_stem}__peak_positions.csv",
            fit_details_file=resolved_output_dir / f"{run_stem}__peak_fit_details.json",
        )


@dataclass(frozen=True)
class PeakPositionRunArtifacts:
    run_label: str
    run_stem: str
    state_file: Path
    output_csv: Path
    fit_details_file: Path

    @property
    def output_dir(self) -> Path:
        return self.state_file.parent


def load_or_initialize_run_state(
    project_config: XrdMeasurementSeriesConfig,
    run_artifacts: PeakPositionRunArtifacts,
    fit_quality_config: FitQualityConfig,
) -> core_pipeline_manager.RunState:
    run_inputs = project_config.configured_run_inputs()
    scan_references = project_config.load_scan_references()

    if run_artifacts.state_file.exists():
        state = core_pipeline_manager.load_run_state(run_artifacts.state_file)
        if state.run_metadata.data_folder_path != project_config.data_folder_path or state.run_metadata.master_files != run_inputs:
            raise ValueError(
                "Existing state file belongs to a different input configuration. "
                "Change the run label or remove the state file."
            )
        refreshed_scans = {scan_reference.scan_id: scan_reference for scan_reference in scan_references}
        return replace(state, scans=refreshed_scans)

    run_metadata = core_pipeline_manager.RunMetadata(
        data_folder_path=project_config.data_folder_path,
        master_files=run_inputs,
        created_at=core_pipeline_manager.utc_now_iso(),
        updated_at=core_pipeline_manager.utc_now_iso(),
        fit_quality_config=core_pipeline_manager.FitQualityConfigSummary.from_config(fit_quality_config),
        run_stem=run_artifacts.run_stem,
    )
    scans = {scan_reference.scan_id: scan_reference for scan_reference in scan_references}
    return core_pipeline_manager.RunState(run_metadata=run_metadata, scans=scans, results={})


def load_existing_run_state(run_artifacts: PeakPositionRunArtifacts) -> core_pipeline_manager.RunState:
    if not run_artifacts.state_file.exists():
        raise FileNotFoundError(f"State file not found: {run_artifacts.state_file}")
    return core_pipeline_manager.load_run_state(run_artifacts.state_file)


def load_or_initialize_peak_fit_details_state(
    project_config: XrdMeasurementSeriesConfig,
    run_artifacts: PeakPositionRunArtifacts,
    run_state: core_pipeline_manager.RunState,
) -> peak_fit_details_store.PeakFitDetailsState:
    if run_artifacts.fit_details_file.exists():
        details_state = peak_fit_details_store.load_peak_fit_details_state(run_artifacts.fit_details_file)
        metadata = details_state.metadata
        if (
            metadata.series_id != project_config.series_id
            or metadata.peak_label != project_config.peak_label
            or metadata.data_folder_path != project_config.data_folder_path
            or metadata.run_inputs != project_config.configured_run_inputs()
            or metadata.fit_quality_config != asdict(run_state.run_metadata.fit_quality_config)
            or metadata.run_stem != run_artifacts.run_stem
        ):
            raise ValueError(
                "Existing peak-fit-details file belongs to a different input configuration. "
                "Change the run label or remove the peak-fit-details file."
            )
        return details_state

    return peak_fit_details_store.initialize_peak_fit_details_state(
        series_id=project_config.series_id,
        peak_label=project_config.peak_label,
        data_folder_path=project_config.data_folder_path,
        run_inputs=project_config.configured_run_inputs(),
        fit_quality_config=asdict(run_state.run_metadata.fit_quality_config),
        run_stem=run_artifacts.run_stem,
        created_at=run_state.run_metadata.created_at,
        updated_at=run_state.run_metadata.updated_at,
    )


def save_state(
    state: core_pipeline_manager.RunState,
    state_file: str | Path,
) -> core_pipeline_manager.RunState:
    updated_state = replace(
        state,
        run_metadata=replace(state.run_metadata, updated_at=core_pipeline_manager.utc_now_iso()),
    )
    core_pipeline_manager.save_run_state(updated_state, state_file)
    return updated_state


def save_peak_fit_details_state(
    details_state: peak_fit_details_store.PeakFitDetailsState,
    fit_details_file: str | Path,
) -> peak_fit_details_store.PeakFitDetailsState:
    return peak_fit_details_store.save_peak_fit_details_state(
        details_state,
        fit_details_file,
        updated_at=core_pipeline_manager.utc_now_iso(),
    )

