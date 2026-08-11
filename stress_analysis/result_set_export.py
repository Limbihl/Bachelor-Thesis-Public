"""Build compact result-set artifacts for residual-stress analyses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


SCHEMA_VERSION = "stress-result-set-v1"
FIT_VARIANTS = ("fixed_offset", "free_phi_offsets")


@dataclass(frozen=True)
class AnalysisCaseResult:
    case_id: str
    config_module: str
    dataset_id: str
    display_name: str
    y_mm: float | None
    is_phi_oscillated: bool
    selection_label: str
    stress_model: str
    peak_positions_csv_path: str
    n_input: int
    n_selected: int
    min_points_per_phi: int
    accepted_fit_statuses: tuple[str, ...]
    filter_settings: dict[str, object]
    selection_settings: dict[str, object]
    material_constants: dict[str, object]
    peak_analysis_with_fit_df: pd.DataFrame
    direct_phi_stress_df: pd.DataFrame
    stress_summary_df: pd.DataFrame
    stress_fit_result: dict[str, object]


@dataclass(frozen=True)
class ResultSetArtifacts:
    result_set_id: str
    output_dir: Path
    result_json: Path
    stress_values_csv: Path
    peak_analysis_rows_csv: Path
    phi_diagnostics_csv: Path


def slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip()).strip("-")
    return cleaned or "unnamed"


def build_result_set_id(label: str | None = None) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return timestamp if not label else f"{timestamp}_{slug(label)}"


def build_case_id(dataset_id: str, selection_label: str, stress_model: str) -> str:
    return "__".join(slug(part) for part in (dataset_id, selection_label, stress_model))


def _prepend_metadata(
    df: pd.DataFrame,
    case: AnalysisCaseResult,
    result_set_id: str,
) -> pd.DataFrame:
    output = df.copy()
    output.insert(0, "result_set_id", result_set_id)
    output.insert(1, "case_id", case.case_id)
    output.insert(2, "dataset_id", case.dataset_id)
    output.insert(3, "display_name", case.display_name)
    output.insert(4, "y_mm", case.y_mm)
    output.insert(5, "is_phi_oscillated", case.is_phi_oscillated)
    output.insert(6, "selection_label", case.selection_label)
    output.insert(7, "stress_model", case.stress_model)
    output.insert(8, "config_module", case.config_module)
    return output


def _ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    output = df.copy()
    for column in columns:
        if column not in output.columns:
            output[column] = np.nan
    return output[columns]


def _to_jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _compact_fit_variant_result(variant_result: dict[str, object]) -> dict[str, object]:
    keys = [
        "d0_angstrom",
        "d0_std_angstrom",
        "d0_std_angstrom_chi_scaled",
        "sigma_MPa",
        "sigma_std_MPa",
        "sigma_std_MPa_chi_scaled",
        "principal_stress_MPa",
        "principal_stress_std_MPa",
        "principal_stress_std_MPa_chi_scaled",
        "principal_angle_deg",
        "chi2_red",
        "rank",
        "singular_values",
        "phi_d_offsets_by_deg",
    ]
    return {key: variant_result[key] for key in keys if key in variant_result}


def _case_payload(case: AnalysisCaseResult) -> dict[str, object]:
    return {
        "case_id": case.case_id,
        "config_module": case.config_module,
        "dataset_id": case.dataset_id,
        "display_name": case.display_name,
        "y_mm": case.y_mm,
        "is_phi_oscillated": case.is_phi_oscillated,
        "selection_label": case.selection_label,
        "stress_model": case.stress_model,
        "peak_positions_csv_path": case.peak_positions_csv_path,
        "n_input": case.n_input,
        "n_selected": case.n_selected,
        "min_points_per_phi": case.min_points_per_phi,
        "accepted_fit_statuses": case.accepted_fit_statuses,
        "filter_settings": case.filter_settings,
        "selection_settings": case.selection_settings,
        "material_constants": case.material_constants,
        "fit_variants": {
            variant: _compact_fit_variant_result(case.stress_fit_result[variant])
            for variant in FIT_VARIANTS
        },
    }


def validate_analysis_cases(cases: list[AnalysisCaseResult]) -> None:
    if not cases:
        raise ValueError("No analysis cases to export.")

    case_ids = [case.case_id for case in cases]
    duplicate_case_ids = sorted({case_id for case_id in case_ids if case_ids.count(case_id) > 1})
    if duplicate_case_ids:
        raise ValueError(f"Duplicate analysis case ids: {duplicate_case_ids}")

    for case in cases:
        missing_variants = [variant for variant in FIT_VARIANTS if variant not in case.stress_fit_result]
        if missing_variants:
            raise ValueError(f"{case.case_id} is missing fit variants: {missing_variants}")


def build_result_set_payload(
    cases: list[AnalysisCaseResult],
    result_set_id: str,
    result_set_label: str,
    source_script: str,
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "result_set_id": result_set_id,
        "result_set_label": result_set_label,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_script": source_script,
        "n_cases": len(cases),
        "config_modules": list(dict.fromkeys(case.config_module for case in cases)),
        "selection_labels": list(dict.fromkeys(case.selection_label for case in cases)),
        "stress_models": list(dict.fromkeys(case.stress_model for case in cases)),
        "cases": [_case_payload(case) for case in cases],
    }


def build_stress_values_df(cases: list[AnalysisCaseResult], result_set_id: str) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for case in cases:
        table = _prepend_metadata(case.stress_summary_df, case, result_set_id)
        table["n_input"] = case.n_input
        table["n_selected"] = case.n_selected
        table["min_points_per_phi"] = case.min_points_per_phi
        table["peak_positions_csv_path"] = case.peak_positions_csv_path
        tables.append(table)

    output = pd.concat(tables, ignore_index=True)
    preferred_columns = [
        "result_set_id",
        "case_id",
        "dataset_id",
        "display_name",
        "y_mm",
        "is_phi_oscillated",
        "selection_label",
        "stress_model",
        "fit_variant",
        "quantity",
        "value",
        "std",
        "std_chi_scaled",
        "unit",
        "chi2_red",
        "n_input",
        "n_selected",
        "min_points_per_phi",
        "config_module",
        "peak_positions_csv_path",
    ]
    return _ensure_columns(output, preferred_columns)


def build_peak_analysis_rows_df(cases: list[AnalysisCaseResult], result_set_id: str) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for case in cases:
        tables.append(_prepend_metadata(case.peak_analysis_with_fit_df, case, result_set_id))

    output = pd.concat(tables, ignore_index=True)
    preferred_columns = [
        "result_set_id",
        "case_id",
        "dataset_id",
        "display_name",
        "y_mm",
        "is_phi_oscillated",
        "selection_label",
        "stress_model",
        "config_module",
        "scan_id",
        "phi_deg",
        "psi_deg",
        "sin2psi",
        "ka1_two_theta_deg",
        "ka1_two_theta_deg_std",
        "d_spacing_angstrom",
        "d_spacing_std_angstrom",
        "fixed_d_fit_angstrom",
        "fixed_d_residual_angstrom",
        "fixed_normalized_residual",
        "free_d_fit_angstrom",
        "free_d_residual_angstrom",
        "free_normalized_residual",
        "fit_status",
        "quality_flags",
        "csv_path",
    ]
    return _ensure_columns(output, preferred_columns)


def build_phi_diagnostics_df(cases: list[AnalysisCaseResult], result_set_id: str) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for case in cases:
        tables.append(_prepend_metadata(case.direct_phi_stress_df, case, result_set_id))

    output = pd.concat(tables, ignore_index=True)
    preferred_columns = [
        "result_set_id",
        "case_id",
        "dataset_id",
        "display_name",
        "y_mm",
        "is_phi_oscillated",
        "selection_label",
        "stress_model",
        "config_module",
        "phi_deg",
        "n_points",
        "d_spacing_slope_angstrom",
        "d_spacing_slope_std_angstrom",
        "d_spacing_intercept_angstrom",
        "d_spacing_intercept_std_angstrom",
        "chi2_red",
        "apparent_d0_angstrom",
        "strain_slope",
        "strain_slope_std",
        "sigma_phi_MPa",
        "sigma_phi_std_MPa",
    ]
    return _ensure_columns(output, preferred_columns)


def write_stress_result_set(
    cases: list[AnalysisCaseResult],
    output_root: str | Path,
    result_set_label: str,
    result_set_id: str | None = None,
    source_script: str = "",
) -> ResultSetArtifacts:
    validate_analysis_cases(cases)

    resolved_result_set_id = result_set_id or build_result_set_id(result_set_label)
    output_dir = Path(output_root) / resolved_result_set_id
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = ResultSetArtifacts(
        result_set_id=resolved_result_set_id,
        output_dir=output_dir,
        result_json=output_dir / "stress_result_set.json",
        stress_values_csv=output_dir / "stress_values.csv",
        peak_analysis_rows_csv=output_dir / "peak_analysis_rows.csv",
        phi_diagnostics_csv=output_dir / "phi_diagnostics.csv",
    )

    payload = build_result_set_payload(
        cases=cases,
        result_set_id=resolved_result_set_id,
        result_set_label=result_set_label,
        source_script=source_script,
    )
    artifacts.result_json.write_text(
        json.dumps(_to_jsonable(payload), indent=2),
        encoding="utf-8",
    )
    build_stress_values_df(cases, resolved_result_set_id).to_csv(
        artifacts.stress_values_csv,
        index=False,
    )
    build_peak_analysis_rows_df(cases, resolved_result_set_id).to_csv(
        artifacts.peak_analysis_rows_csv,
        index=False,
    )
    build_phi_diagnostics_df(cases, resolved_result_set_id).to_csv(
        artifacts.phi_diagnostics_csv,
        index=False,
    )
    return artifacts
