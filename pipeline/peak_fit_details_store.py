from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import PeakFitResult, ScanFitDefinition

# Increment when detailed fit-result JSON is intentionally incompatible.
PEAK_FIT_DETAILS_VERSION = "peak-fit-details-v3"


@dataclass(frozen=True)
class PeakFitDetailsMetadata:
    series_id: str
    peak_label: str
    data_folder_path: str
    run_inputs: list[str]
    created_at: str
    updated_at: str
    fit_quality_config: dict[str, object]
    run_stem: str
    version: str = PEAK_FIT_DETAILS_VERSION


@dataclass(frozen=True)
class PeakFitDetailsRecord:
    scan_id: str
    phi_deg: float
    psi_deg: float
    csv_path: str
    fit_status: str
    result_source: str
    scan_fit_definition: ScanFitDefinition
    fit_result: PeakFitResult
    updated_at: str


@dataclass(frozen=True)
class PeakFitDetailsState:
    metadata: PeakFitDetailsMetadata
    results: dict[str, PeakFitDetailsRecord]


def initialize_peak_fit_details_state(
    series_id: str,
    peak_label: str,
    data_folder_path: str,
    run_inputs: list[str],
    fit_quality_config: dict[str, object],
    run_stem: str,
    created_at: str,
    updated_at: str,
) -> PeakFitDetailsState:
    return PeakFitDetailsState(
        metadata=PeakFitDetailsMetadata(
            series_id=series_id,
            peak_label=peak_label,
            data_folder_path=data_folder_path,
            run_inputs=list(run_inputs),
            created_at=created_at,
            updated_at=updated_at,
            fit_quality_config=dict(fit_quality_config),
            run_stem=run_stem,
        ),
        results={},
    )


def build_peak_fit_details_record(
    scan_id: str,
    phi_deg: float,
    psi_deg: float,
    csv_path: str,
    scan_fit_definition: ScanFitDefinition,
    fit_result: PeakFitResult,
    source: str,
    status: str,
    updated_at: str,
) -> PeakFitDetailsRecord:
    return PeakFitDetailsRecord(
        scan_id=scan_id,
        phi_deg=phi_deg,
        psi_deg=psi_deg,
        csv_path=csv_path,
        fit_status=status,
        result_source=source,
        scan_fit_definition=scan_fit_definition,
        fit_result=fit_result,
        updated_at=updated_at,
    )


def _peak_fit_details_record_to_dict(record: PeakFitDetailsRecord) -> dict:
    return {
        "scan_id": record.scan_id,
        "phi_deg": record.phi_deg,
        "psi_deg": record.psi_deg,
        "csv_path": record.csv_path,
        "fit_status": record.fit_status,
        "result_source": record.result_source,
        "scan_fit_definition": asdict(record.scan_fit_definition),
        "fit_result": peak_fitting_engine.peak_fit_result_to_dict(record.fit_result),
        "updated_at": record.updated_at,
    }


def _peak_fit_details_record_from_dict(data: dict) -> PeakFitDetailsRecord:
    return PeakFitDetailsRecord(
        scan_id=str(data["scan_id"]),
        phi_deg=float(data["phi_deg"]),
        psi_deg=float(data["psi_deg"]),
        csv_path=str(data["csv_path"]),
        fit_status=str(data["fit_status"]),
        result_source=str(data["result_source"]),
        scan_fit_definition=peak_fitting_engine.scan_fit_definition_from_dict(data["scan_fit_definition"]),
        fit_result=peak_fitting_engine.peak_fit_result_from_dict(data["fit_result"]),
        updated_at=str(data["updated_at"]),
    )


def save_peak_fit_details_state(
    details_state: PeakFitDetailsState,
    path: str | Path,
    updated_at: str,
) -> PeakFitDetailsState:
    persisted_state = replace(
        details_state,
        metadata=replace(details_state.metadata, updated_at=updated_at),
    )
    payload = {
        "metadata": asdict(persisted_state.metadata),
        "results": {
            scan_id: _peak_fit_details_record_to_dict(record)
            for scan_id, record in persisted_state.results.items()
        },
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return persisted_state


def load_peak_fit_details_state(path: str | Path) -> PeakFitDetailsState:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    metadata_data = data["metadata"]
    metadata = PeakFitDetailsMetadata(
        series_id=str(metadata_data["series_id"]),
        peak_label=str(metadata_data["peak_label"]),
        data_folder_path=str(metadata_data["data_folder_path"]),
        run_inputs=list(metadata_data.get("run_inputs", [])),
        created_at=str(metadata_data["created_at"]),
        updated_at=str(metadata_data["updated_at"]),
        fit_quality_config=dict(metadata_data["fit_quality_config"]),
        run_stem=str(metadata_data["run_stem"]),
        version=str(metadata_data.get("version", "")),
    )
    if metadata.version != PEAK_FIT_DETAILS_VERSION:
        raise ValueError(
            f"Unsupported peak-fit-details version '{metadata.version or 'unknown'}'. "
            "Please regenerate the detailed fit artifact with the current code."
        )

    return PeakFitDetailsState(
        metadata=metadata,
        results={
            scan_id: _peak_fit_details_record_from_dict(record_data)
            for scan_id, record_data in data["results"].items()
        },
    )
