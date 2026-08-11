from __future__ import annotations

"""
Core pipeline manager for multi-scan sin^2(psi) peak-position runs.

This module loads and indexes scans by phi/psi, orchestrates batch peak fitting
via peak_fitting_engine, stores resumable run state as JSON, and exports
consolidated peak-position tables for later geometry and stress-analysis
stages.
"""

import csv
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

from data_io import frm2_data_loader_sin2psi
from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import FitQualityConfig, PeakFitResult, ScanFitDefinition, ScanFitPreset
from pipeline import peak_fit_details_store

# Increment when persisted run-state JSON is intentionally incompatible.
RUN_STATE_VERSION = "peak-position-v8"


@dataclass(frozen=True)
class FitQualityConfigSummary:
    """JSON-safe copy of FitQualityConfig stored in each run state."""

    relative_rmse_threshold: float
    absolute_rmse_threshold: float | None
    ka1_roi_edge_margin_fraction: float
    ka1_roi_edge_margin_deg_min: float
    ka1_roi_reference_offset_fraction: float
    parameter_quality: peak_fitting_engine.PeakParameterQualityConfig

    @classmethod
    def from_config(cls, cfg: FitQualityConfig) -> "FitQualityConfigSummary":
        """Capture the active quality config for run metadata."""

        return cls(
            relative_rmse_threshold=cfg.relative_rmse_threshold,
            absolute_rmse_threshold=cfg.absolute_rmse_threshold,
            ka1_roi_edge_margin_fraction=cfg.ka1_roi_edge_margin_fraction,
            ka1_roi_edge_margin_deg_min=cfg.ka1_roi_edge_margin_deg_min,
            ka1_roi_reference_offset_fraction=cfg.ka1_roi_reference_offset_fraction,
            parameter_quality=cfg.parameter_quality,
        )

    @classmethod
    def from_dict(cls, data: dict) -> "FitQualityConfigSummary":
        """Restore quality config metadata from a saved run state."""

        return cls(
            relative_rmse_threshold=float(data["relative_rmse_threshold"]),
            absolute_rmse_threshold=(
                None if data["absolute_rmse_threshold"] is None else float(data["absolute_rmse_threshold"])
            ),
            ka1_roi_edge_margin_fraction=float(data["ka1_roi_edge_margin_fraction"]),
            ka1_roi_edge_margin_deg_min=float(data["ka1_roi_edge_margin_deg_min"]),
            ka1_roi_reference_offset_fraction=float(data["ka1_roi_reference_offset_fraction"]),
            parameter_quality=peak_fitting_engine.peak_parameter_quality_config_from_dict(
                data["parameter_quality"]
            ),
        )

    def to_config(self) -> FitQualityConfig:
        """Convert persisted metadata back into an executable quality config."""

        return FitQualityConfig(
            relative_rmse_threshold=self.relative_rmse_threshold,
            absolute_rmse_threshold=self.absolute_rmse_threshold,
            ka1_roi_edge_margin_fraction=self.ka1_roi_edge_margin_fraction,
            ka1_roi_edge_margin_deg_min=self.ka1_roi_edge_margin_deg_min,
            ka1_roi_reference_offset_fraction=self.ka1_roi_reference_offset_fraction,
            parameter_quality=self.parameter_quality,
        )


@dataclass(frozen=True)
class FitResultSummary:
    success: bool
    optimizer_message: str
    amplitude: float | None
    amplitude_std: float | None
    ka1_two_theta_deg: float | None
    ka1_two_theta_deg_std: float | None
    fwhm_deg: float | None
    fwhm_deg_std: float | None
    eta: float | None
    eta_std: float | None
    ka1_integral_intensity_counts_deg: float | None
    background_slope: float | None
    background_slope_std: float | None
    background_at_x0: float | None
    background_at_x0_std: float | None
    rmse: float | None
    relative_rmse: float | None
    prefit_flags: tuple[str, ...]
    postfit_flags: tuple[str, ...]
    quality_flags: tuple[str, ...]
    review_required: bool

    @classmethod
    def from_fit_result(cls, fit_result: PeakFitResult) -> "FitResultSummary":
        return cls(
            success=fit_result.success,
            optimizer_message=fit_result.optimizer_message,
            amplitude=fit_result.amplitude if fit_result.success else None,
            amplitude_std=fit_result.amplitude_std if fit_result.success else None,
            ka1_two_theta_deg=fit_result.ka1_two_theta_deg if fit_result.success else None,
            ka1_two_theta_deg_std=fit_result.ka1_two_theta_deg_std if fit_result.success else None,
            fwhm_deg=fit_result.fwhm_deg if fit_result.success else None,
            fwhm_deg_std=fit_result.fwhm_deg_std if fit_result.success else None,
            eta=fit_result.eta if fit_result.success else None,
            eta_std=fit_result.eta_std if fit_result.success else None,
            ka1_integral_intensity_counts_deg=(
                fit_result.ka1_integral_intensity_counts_deg if fit_result.success else None
            ),
            background_slope=fit_result.background_slope if fit_result.success else None,
            background_slope_std=fit_result.background_slope_std if fit_result.success else None,
            background_at_x0=fit_result.background_at_x0 if fit_result.success else None,
            background_at_x0_std=fit_result.background_at_x0_std if fit_result.success else None,
            rmse=fit_result.rmse if fit_result.success else None,
            relative_rmse=fit_result.relative_rmse if fit_result.success else None,
            prefit_flags=fit_result.prefit_flags,
            postfit_flags=fit_result.postfit_flags,
            quality_flags=fit_result.quality_flags,
            review_required=fit_result.review_required,
        )


@dataclass(frozen=True)
class ScanReference:
    scan_id: str
    phi_deg: float
    psi_deg: float
    dat_file: str
    raw_file: str
    csv_file: str
    csv_path: str
    converted: bool
    notes: str | None = None


@dataclass(frozen=True)
class PeakPositionRecord:
    scan_id: str
    phi_deg: float
    psi_deg: float
    csv_path: str
    fit_status: str
    result_source: str
    scan_fit_definition: ScanFitDefinition
    fit_result: FitResultSummary
    updated_at: str


@dataclass(frozen=True)
class RunMetadata:
    data_folder_path: str
    master_files: list[str]
    created_at: str
    updated_at: str
    fit_quality_config: FitQualityConfigSummary
    run_stem: str
    version: str = RUN_STATE_VERSION


@dataclass(frozen=True)
class RunState:
    run_metadata: RunMetadata
    scans: dict[str, ScanReference]
    results: dict[str, PeakPositionRecord]


def build_phi_psi_scan_id(phi: float, psi: float) -> str:
    return f"phi={phi:.3f}|psi={psi:.3f}"


def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def make_json_serializable(obj):
    if isinstance(obj, tuple):
        return [make_json_serializable(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: make_json_serializable(v) for k, v in obj.__dict__.items()}
    if isinstance(obj, dict):
        return {k: make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_serializable(v) for v in obj]
    return obj


def save_run_state(state: RunState, path: str | Path) -> None:
    payload = make_json_serializable(asdict(state))
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _fit_result_summary_from_record(record_data: dict) -> FitResultSummary:
    fit_result_data = record_data["fit_result"]
    return FitResultSummary(
        success=fit_result_data["success"],
        optimizer_message=fit_result_data["optimizer_message"],
        amplitude=fit_result_data["amplitude"],
        amplitude_std=fit_result_data["amplitude_std"],
        ka1_two_theta_deg=fit_result_data["ka1_two_theta_deg"],
        ka1_two_theta_deg_std=fit_result_data["ka1_two_theta_deg_std"],
        fwhm_deg=fit_result_data["fwhm_deg"],
        fwhm_deg_std=fit_result_data["fwhm_deg_std"],
        eta=fit_result_data["eta"],
        eta_std=fit_result_data["eta_std"],
        ka1_integral_intensity_counts_deg=fit_result_data["ka1_integral_intensity_counts_deg"],
        background_slope=fit_result_data["background_slope"],
        background_slope_std=fit_result_data["background_slope_std"],
        background_at_x0=fit_result_data["background_at_x0"],
        background_at_x0_std=fit_result_data["background_at_x0_std"],
        rmse=fit_result_data["rmse"],
        relative_rmse=fit_result_data["relative_rmse"],
        prefit_flags=tuple(fit_result_data.get("prefit_flags", [])),
        postfit_flags=tuple(fit_result_data.get("postfit_flags", [])),
        quality_flags=tuple(fit_result_data.get("quality_flags", [])),
        review_required=fit_result_data["review_required"],
    )


def load_run_state(path: str | Path) -> RunState:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    version = data["run_metadata"].get("version", "")
    if version != RUN_STATE_VERSION:
        raise ValueError(
            f"Unsupported run state version '{version or 'unknown'}'. "
            "The quality-flag schema update removed backward compatibility. "
            "Please rerun the analysis or remove the old state file."
        )

    run_metadata = RunMetadata(
        data_folder_path=data["run_metadata"]["data_folder_path"],
        master_files=list(data["run_metadata"]["master_files"]),
        created_at=data["run_metadata"]["created_at"],
        updated_at=data["run_metadata"]["updated_at"],
        fit_quality_config=FitQualityConfigSummary.from_dict(data["run_metadata"]["fit_quality_config"]),
        run_stem=data["run_metadata"]["run_stem"],
        version=version,
    )

    scans = {
        sid: ScanReference(
            scan_id=sid,
            phi_deg=scan["phi_deg"],
            psi_deg=scan["psi_deg"],
            dat_file=scan["dat_file"],
            raw_file=scan["raw_file"],
            csv_file=scan["csv_file"],
            csv_path=scan["csv_path"],
            converted=scan["converted"],
            notes=scan.get("notes"),
        )
        for sid, scan in data["scans"].items()
    }

    results: dict[str, PeakPositionRecord] = {}
    for sid, rec in data["results"].items():
        results[sid] = PeakPositionRecord(
            scan_id=sid,
            phi_deg=rec["phi_deg"],
            psi_deg=rec["psi_deg"],
            csv_path=rec["csv_path"],
            fit_status=rec["fit_status"],
            result_source=rec["result_source"],
            scan_fit_definition=peak_fitting_engine.scan_fit_definition_from_dict(rec["scan_fit_definition"]),
            fit_result=_fit_result_summary_from_record(rec),
            updated_at=rec["updated_at"],
        )

    return RunState(run_metadata=run_metadata, scans=scans, results=results)


def load_scan_references(
    dat_filenames: list[str] | None,
    data_folder_path: str,
    input_mode: str = "dat",
    raw_file_glob: str = "*.raw",
) -> list[ScanReference]:
    scan_references: list[ScanReference] = []
    seen: set[str] = set()
    resolved_dat_filenames = dat_filenames or []

    if input_mode == "dat":
        parsed_scan_blocks = frm2_data_loader_sin2psi.load_and_prepare_frm2_scans(
            resolved_dat_filenames,
            data_folder_path,
        )
    elif input_mode == "raw_folder":
        parsed_scan_blocks = frm2_data_loader_sin2psi.load_and_prepare_frm2_scans_from_raw_folder(
            data_folder_path=data_folder_path,
            raw_file_glob=raw_file_glob,
        )
    else:
        raise ValueError("input_mode must be 'dat' or 'raw_folder'.")

    for phi, block in parsed_scan_blocks.items():
        for psi, csv_file in zip(block["psi"], block["csv_files"]):
            scan_id = build_phi_psi_scan_id(phi, psi)
            if scan_id in seen:
                raise ValueError(f"Duplicate scan_id {scan_id}")
            seen.add(scan_id)
            csv_path = str(Path(data_folder_path) / csv_file)
            scan_references.append(
                ScanReference(
                    scan_id=scan_id,
                    phi_deg=phi,
                    psi_deg=psi,
                    dat_file=block.get("dat_file", ""),
                    raw_file=csv_file.replace(".csv", ".raw"),
                    csv_file=csv_file,
                    csv_path=csv_path,
                    converted=Path(csv_path).exists(),
                )
            )
    return sorted(scan_references, key=lambda r: (r.phi_deg, r.psi_deg))


def index_references_by_angle(scan_references: Iterable[ScanReference]) -> dict[tuple[float, float], ScanReference]:
    references_by_angle: dict[tuple[float, float], ScanReference] = {}
    for scan_reference in scan_references:
        key = (scan_reference.phi_deg, scan_reference.psi_deg)
        if key in references_by_angle:
            raise ValueError(f"Duplicate angle key {key}")
        references_by_angle[key] = scan_reference
    return references_by_angle


def build_peak_position_record(
    scan_reference: ScanReference,
    scan_fit_definition: ScanFitDefinition,
    fit_result: PeakFitResult,
    source: str,
    status: str,
) -> PeakPositionRecord:
    return PeakPositionRecord(
        scan_id=scan_reference.scan_id,
        phi_deg=scan_reference.phi_deg,
        psi_deg=scan_reference.psi_deg,
        csv_path=scan_reference.csv_path,
        fit_status=status,
        result_source=source,
        scan_fit_definition=scan_fit_definition,
        fit_result=FitResultSummary.from_fit_result(fit_result),
        updated_at=utc_now_iso(),
    )


def build_peak_fit_details_record(
    scan_reference: ScanReference,
    scan_fit_definition: ScanFitDefinition,
    fit_result: PeakFitResult,
    source: str,
    status: str,
) -> peak_fit_details_store.PeakFitDetailsRecord:
    return peak_fit_details_store.build_peak_fit_details_record(
        scan_id=scan_reference.scan_id,
        phi_deg=scan_reference.phi_deg,
        psi_deg=scan_reference.psi_deg,
        csv_path=scan_reference.csv_path,
        scan_fit_definition=scan_fit_definition,
        fit_result=fit_result,
        source=source,
        status=status,
        updated_at=utc_now_iso(),
    )


def _load_or_initialize_peak_fit_details_state(
    details_path: Path,
    resume: bool,
    run_metadata: RunMetadata,
    series_id: str | None,
    peak_label: str | None,
) -> peak_fit_details_store.PeakFitDetailsState:
    if resume and details_path.exists():
        details_state = peak_fit_details_store.load_peak_fit_details_state(details_path)
        metadata = details_state.metadata
        if (
            metadata.run_stem != run_metadata.run_stem
            or metadata.data_folder_path != run_metadata.data_folder_path
            or metadata.run_inputs != run_metadata.master_files
            or metadata.fit_quality_config != asdict(run_metadata.fit_quality_config)
        ):
            raise ValueError(
                "Existing peak-fit-details file belongs to a different input configuration. "
                "Change the run_stem or remove the old file."
            )
        if series_id is not None and metadata.series_id != series_id:
            raise ValueError("Existing peak-fit-details file belongs to a different series_id.")
        if peak_label is not None and metadata.peak_label != peak_label:
            raise ValueError("Existing peak-fit-details file belongs to a different peak_label.")
        return details_state

    if series_id is None or peak_label is None:
        raise ValueError(
            "series_id and peak_label are required when creating a new peak-fit-details artifact."
        )

    return peak_fit_details_store.initialize_peak_fit_details_state(
        series_id=series_id,
        peak_label=peak_label,
        data_folder_path=run_metadata.data_folder_path,
        run_inputs=list(run_metadata.master_files),
        fit_quality_config=asdict(run_metadata.fit_quality_config),
        run_stem=run_metadata.run_stem,
        created_at=run_metadata.created_at,
        updated_at=run_metadata.updated_at,
    )


def run_peak_position_analysis(
    data_folder_path: str,
    run_stem: str,
    dat_filenames: list[str] | None = None,
    input_mode: str = "dat",
    raw_file_glob: str = "*.raw",
    state_file: str | Path | None = None,
    details_file: str | Path | None = None,
    series_id: str | None = None,
    peak_label: str | None = None,
    resume: bool = True,
    review_callback: Callable[[ScanReference, ScanFitDefinition, PeakFitResult], tuple[ScanFitDefinition, PeakFitResult] | None] | None = None,
    fit_quality_config: FitQualityConfig | None = None,
    default_fit_preset: ScanFitPreset | None = None,
    skip_existing_results: bool = True,
    target_scan_ids: Iterable[str] | None = None,
    clear_results_outside_target_scan_ids: bool = False,
) -> RunState:
    resolved_quality_config = fit_quality_config or FitQualityConfig()
    resolved_default_fit_preset = default_fit_preset or ScanFitPreset(default_roi_half_width_deg=1.0)
    state_path = Path(state_file) if state_file else None
    details_path = Path(details_file) if details_file else None
    resolved_dat_filenames = dat_filenames or []
    run_inputs = resolved_dat_filenames if input_mode == "dat" else [f"RAW_FOLDER:{raw_file_glob}"]

    if resume and state_path and state_path.exists():
        state = load_run_state(state_path)
        if state.run_metadata.data_folder_path != data_folder_path or state.run_metadata.master_files != run_inputs:
            raise ValueError(
                "Existing state file belongs to a different input configuration. "
                "Change the run_stem or remove the state file."
            )
    else:
        run_metadata = RunMetadata(
            data_folder_path=data_folder_path,
            master_files=run_inputs,
            created_at=utc_now_iso(),
            updated_at=utc_now_iso(),
            fit_quality_config=FitQualityConfigSummary.from_config(resolved_quality_config),
            run_stem=run_stem,
        )
        state = RunState(run_metadata=run_metadata, scans={}, results={})

    details_state = None
    if details_path is not None:
        details_state = _load_or_initialize_peak_fit_details_state(
            details_path=details_path,
            resume=resume,
            run_metadata=state.run_metadata,
            series_id=series_id,
            peak_label=peak_label,
        )

    scan_references = load_scan_references(
        dat_filenames=resolved_dat_filenames,
        data_folder_path=data_folder_path,
        input_mode=input_mode,
        raw_file_glob=raw_file_glob,
    )
    for scan_reference in scan_references:
        state.scans.setdefault(scan_reference.scan_id, scan_reference)

    target_scan_id_set = None if target_scan_ids is None else set(target_scan_ids)
    available_scan_ids = {scan_reference.scan_id for scan_reference in scan_references}
    if target_scan_id_set is not None:
        unknown_scan_ids = sorted(target_scan_id_set - available_scan_ids)
        if unknown_scan_ids:
            raise KeyError(f"Unknown target_scan_ids: {unknown_scan_ids}")
        if clear_results_outside_target_scan_ids:
            state = replace(
                state,
                results={
                    scan_id: record
                    for scan_id, record in state.results.items()
                    if scan_id in target_scan_id_set
                },
            )
            if details_state is not None:
                details_state = replace(
                    details_state,
                    results={
                        scan_id: record
                        for scan_id, record in details_state.results.items()
                        if scan_id in target_scan_id_set
                    },
                )

    target_scan_references = [
        scan_reference
        for scan_reference in scan_references
        if target_scan_id_set is None or scan_reference.scan_id in target_scan_id_set
    ]
    if target_scan_id_set is not None and not target_scan_references:
        raise ValueError("No target scans selected for this run.")

    for scan_reference in target_scan_references:
        existing = state.results.get(scan_reference.scan_id)
        existing_details = None if details_state is None else details_state.results.get(scan_reference.scan_id)
        if resume and existing and skip_existing_results and (details_state is None or existing_details is not None):
            continue

        scan_fit_definition, result = peak_fitting_engine.fit_peak_file_with_preset(
            scan_reference.csv_path,
            preset=resolved_default_fit_preset,
            quality_config=resolved_quality_config,
        )

        status = "auto_ok"
        source = "auto"
        if not result.success:
            status = "auto_failed"
        elif result.review_required or result.quality_flags:
            status = "auto_flagged"

        record = build_peak_position_record(
            scan_reference,
            scan_fit_definition=scan_fit_definition,
            fit_result=result,
            source=source,
            status=status,
        )
        state.results[scan_reference.scan_id] = record
        if details_state is not None:
            details_state.results[scan_reference.scan_id] = build_peak_fit_details_record(
                scan_reference,
                scan_fit_definition=scan_fit_definition,
                fit_result=result,
                source=source,
                status=status,
            )

        if status == "auto_flagged" and review_callback is not None:
            reviewed = review_callback(scan_reference, scan_fit_definition, result)
            if reviewed is not None:
                reviewed_definition, reviewed_result = reviewed
                status = "manual_review_accepted" if reviewed_result.success else "manual_review_rejected"
                record = build_peak_position_record(
                    scan_reference,
                    scan_fit_definition=reviewed_definition,
                    fit_result=reviewed_result,
                    source="manual_review",
                    status=status,
                )
                state.results[scan_reference.scan_id] = record
                if details_state is not None:
                    details_state.results[scan_reference.scan_id] = build_peak_fit_details_record(
                        scan_reference,
                        scan_fit_definition=reviewed_definition,
                        fit_result=reviewed_result,
                        source="manual_review",
                        status=status,
                    )

        updated_at = utc_now_iso()
        state = replace(
            state,
            run_metadata=replace(state.run_metadata, updated_at=updated_at),
        )
        if state_path:
            save_run_state(state, state_path)
        if details_state is not None and details_path is not None:
            details_state = peak_fit_details_store.save_peak_fit_details_state(
                details_state,
                details_path,
                updated_at=updated_at,
            )

    if state_path:
        save_run_state(state, state_path)
    if details_state is not None and details_path is not None:
        peak_fit_details_store.save_peak_fit_details_state(
            details_state,
            details_path,
            updated_at=state.run_metadata.updated_at,
        )
    return state


def find_scan_reference(
    state: RunState,
    phi_deg: float,
    psi_deg: float,
    angle_tolerance_deg: float = 1e-3,
) -> ScanReference:
    scan_id = build_phi_psi_scan_id(phi_deg, psi_deg)
    ref = state.scans.get(scan_id)
    if ref is not None:
        return ref

    matches = [
        candidate
        for candidate in state.scans.values()
        if abs(candidate.phi_deg - phi_deg) <= angle_tolerance_deg
        and abs(candidate.psi_deg - psi_deg) <= angle_tolerance_deg
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous scan lookup for phi={phi_deg}, psi={psi_deg} with tolerance {angle_tolerance_deg}."
        )
    raise KeyError(f"No scan found for phi={phi_deg}, psi={psi_deg}.")


def sorted_scan_references(state: RunState) -> list[ScanReference]:
    return sorted(state.scans.values(), key=lambda ref: (ref.phi_deg, ref.psi_deg))


def export_peak_positions_csv(
    state: RunState,
    output_path: str | Path,
    series_id: str,
    peak_label: str,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "series_id",
        "run_stem",
        "peak_label",
        "scan_id",
        "phi_deg",
        "psi_deg",
        "csv_path",
        "detector_header_two_theta_deg",
        "amplitude",
        "amplitude_std",
        "ka1_two_theta_deg",
        "ka1_two_theta_deg_std",
        "fwhm_deg",
        "fwhm_deg_std",
        "eta",
        "eta_std",
        "ka1_integral_intensity_counts_deg",
        "background_slope",
        "background_slope_std",
        "background_at_x0",
        "background_at_x0_std",
        "fit_status",
        "result_source",
        "rmse",
        "relative_rmse",
        "quality_flags",
        "review_required",
    ]

    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for ref in sorted_scan_references(state):
            rec = state.results.get(ref.scan_id)
            fit_result = None if rec is None else rec.fit_result
            scan_fit_definition = None if rec is None else rec.scan_fit_definition
            writer.writerow(
                {
                    "series_id": series_id,
                    "run_stem": state.run_metadata.run_stem,
                    "peak_label": peak_label,
                    "scan_id": ref.scan_id,
                    "phi_deg": ref.phi_deg,
                    "psi_deg": ref.psi_deg,
                    "csv_path": ref.csv_path,
                    "detector_header_two_theta_deg": None if scan_fit_definition is None else scan_fit_definition.detector_header_two_theta_deg,
                    "amplitude": None if fit_result is None else fit_result.amplitude,
                    "amplitude_std": None if fit_result is None else fit_result.amplitude_std,
                    "ka1_two_theta_deg": None if fit_result is None else fit_result.ka1_two_theta_deg,
                    "ka1_two_theta_deg_std": None if fit_result is None else fit_result.ka1_two_theta_deg_std,
                    "fwhm_deg": None if fit_result is None else fit_result.fwhm_deg,
                    "fwhm_deg_std": None if fit_result is None else fit_result.fwhm_deg_std,
                    "eta": None if fit_result is None else fit_result.eta,
                    "eta_std": None if fit_result is None else fit_result.eta_std,
                    "ka1_integral_intensity_counts_deg": None if fit_result is None else fit_result.ka1_integral_intensity_counts_deg,
                    "background_slope": None if fit_result is None else fit_result.background_slope,
                    "background_slope_std": None if fit_result is None else fit_result.background_slope_std,
                    "background_at_x0": None if fit_result is None else fit_result.background_at_x0,
                    "background_at_x0_std": None if fit_result is None else fit_result.background_at_x0_std,
                    "fit_status": "" if rec is None else rec.fit_status,
                    "result_source": "" if rec is None else rec.result_source,
                    "rmse": None if fit_result is None else fit_result.rmse,
                    "relative_rmse": None if fit_result is None else fit_result.relative_rmse,
                    "quality_flags": "" if fit_result is None else ";".join(fit_result.quality_flags),
                    "review_required": "" if fit_result is None else fit_result.review_required,
                }
            )
