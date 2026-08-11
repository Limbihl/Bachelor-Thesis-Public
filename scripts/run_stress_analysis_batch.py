from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.cu_al10ni5fe4_v3.datasets import STRESS_ANALYSIS_ROOT, get_dataset
from stress_analysis.d_spacing import prepare_peak_analysis_dataframe
from stress_analysis.fit import (
    attach_fit_columns,
    build_stress_summary_rows,
    fit_direct_phi_stresses,
    solve_plane_stress_tensor_from_d_spacing,
)
from stress_analysis import plots as stress_plots
from stress_analysis.result_set_export import (
    AnalysisCaseResult,
    ResultSetArtifacts,
    build_case_id,
    write_stress_result_set,
)
from stress_analysis.selection import SelectionVariant, select_peak_positions


# ---------------------------------------------------------------------------
# Run settings
# ---------------------------------------------------------------------------

STRESS_CONFIG_MODULES = [
    "config.cu_al10ni5fe4_v3.stress_y_m1_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p1_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p3_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p5_static_fixed_roi",
    "config.cu_al10ni5fe4_v3.stress_y_p7_static_fixed_roi",
]

SELECTION_VARIANTS = [
    SelectionVariant("accept_all"),
    SelectionVariant("tths_std_le_0p03", max_ka1_two_theta_std_deg=0.03),
]

RESULT_SET_LABEL = "fixed_roi"
RESULT_SET_ID: str | None = None
RESULT_SET_OUTPUT_ROOT = STRESS_ANALYSIS_ROOT / "result_sets"
WRITE_CASE_PDFS = True


# ---------------------------------------------------------------------------
# Case building
# ---------------------------------------------------------------------------

def _min_points_per_phi(selected_df: pd.DataFrame) -> int:
    if len(selected_df) == 0:
        return 0
    return int(min(selected_df.groupby("phi_deg").size()))


def _resolve_dataset_metadata(config) -> tuple[str, float | None, bool]:
    display_name = getattr(config, "DISPLAY_NAME", None)
    y_mm = getattr(config, "Y_MM", None)
    is_phi_oscillated = getattr(config, "IS_PHI_OSCILLATED", None)

    try:
        dataset = get_dataset(config.DATASET_ID)
    except KeyError:
        dataset = None

    if display_name is None:
        display_name = dataset.display_name if dataset is not None else config.DATASET_ID
    if y_mm is None:
        y_mm = dataset.y_mm if dataset is not None else None
    if is_phi_oscillated is None:
        is_phi_oscillated = dataset.is_phi_oscillated if dataset is not None else False

    return str(display_name), None if y_mm is None else float(y_mm), bool(is_phi_oscillated)


def _filter_settings_from_config(config) -> dict[str, object]:
    return {
        "exclude_by_quality_flags": bool(config.EXCLUDE_BY_QUALITY_FLAGS),
        "exclude_all_quality_flags": bool(config.EXCLUDE_ALL_QUALITY_FLAGS),
        "excluded_quality_flags": sorted(config.EXCLUDED_QUALITY_FLAGS),
        "max_relative_rmse": getattr(config, "MAX_RELATIVE_RMSE", None),
        "min_amplitude_counts": getattr(config, "MIN_AMPLITUDE_COUNTS", None),
        "min_amplitude_over_rmse": getattr(config, "MIN_AMPLITUDE_OVER_RMSE", None),
        "ignored_angle_targets": getattr(config, "IGNORED_ANGLE_TARGETS", []),
        "angle_match_tolerance_deg": getattr(config, "ANGLE_MATCH_TOLERANCE_DEG", None),
    }


def _selection_settings_from_variant(variant: SelectionVariant) -> dict[str, object]:
    return {
        "label": variant.label,
        "max_ka1_two_theta_std_deg": variant.max_ka1_two_theta_std_deg,
    }


def _material_constants_from_config(config) -> dict[str, object]:
    return {
        "s1_hkl": float(config.S1_HKL),
        "half_s2_hkl": float(config.HALF_S2_HKL),
        "stress_free_d_spacing_angstrom": getattr(config, "STRESS_FREE_D_SPACING_ANGSTROM", None),
    }


def build_analysis_case(module_name: str, variant: SelectionVariant) -> AnalysisCaseResult:
    config = importlib.import_module(module_name)
    peak_positions_df = pd.read_csv(config.PEAK_POSITIONS_CSV_PATH)
    peak_positions_df.columns = peak_positions_df.columns.str.strip()

    selected_df = select_peak_positions(peak_positions_df, config, variant)
    peak_analysis_df = prepare_peak_analysis_dataframe(selected_df)
    stress_fit_result = solve_plane_stress_tensor_from_d_spacing(
        peak_analysis_df,
        s1_hkl=float(config.S1_HKL),
        half_s2_hkl=float(config.HALF_S2_HKL),
    )
    _, direct_phi_stress_df, _ = fit_direct_phi_stresses(
        peak_analysis_df,
        half_s2_hkl=float(config.HALF_S2_HKL),
    )
    peak_analysis_with_fit_df = attach_fit_columns(peak_analysis_df, stress_fit_result)
    stress_summary_df = pd.DataFrame(build_stress_summary_rows(stress_fit_result))

    display_name, y_mm, is_phi_oscillated = _resolve_dataset_metadata(config)
    stress_model = str(config.STRESS_MODEL)
    selection_label = variant.label

    return AnalysisCaseResult(
        case_id=build_case_id(config.DATASET_ID, selection_label, stress_model),
        config_module=module_name,
        dataset_id=str(config.DATASET_ID),
        display_name=display_name,
        y_mm=y_mm,
        is_phi_oscillated=is_phi_oscillated,
        selection_label=selection_label,
        stress_model=stress_model,
        peak_positions_csv_path=str(config.PEAK_POSITIONS_CSV_PATH),
        n_input=int(len(peak_positions_df)),
        n_selected=int(len(selected_df)),
        min_points_per_phi=_min_points_per_phi(selected_df),
        accepted_fit_statuses=tuple(sorted(config.ACCEPTED_FIT_STATUSES)),
        filter_settings=_filter_settings_from_config(config),
        selection_settings=_selection_settings_from_variant(variant),
        material_constants=_material_constants_from_config(config),
        peak_analysis_with_fit_df=peak_analysis_with_fit_df,
        direct_phi_stress_df=direct_phi_stress_df,
        stress_summary_df=stress_summary_df,
        stress_fit_result=stress_fit_result,
    )


# ---------------------------------------------------------------------------
# Result-set summary and execution
# ---------------------------------------------------------------------------

def write_case_diagnostics_pdf(case: AnalysisCaseResult, output_dir: Path) -> Path:
    figures = [
        stress_plots.plot_d_space_stress_values(case.stress_fit_result, use_chi_scaled=True),
        stress_plots.plot_d_spacing_model_fit_by_phi(
            case.peak_analysis_with_fit_df,
            case.stress_fit_result,
        ),
        stress_plots.plot_measured_vs_model_d(case.stress_fit_result),
        stress_plots.plot_normalized_residuals_by_phi(case.stress_fit_result),
        stress_plots.plot_direct_phi_stresses(case.direct_phi_stress_df),
    ]
    output_path = output_dir / f"{case.case_id}__stress_diagnostics.pdf"
    with PdfPages(output_path) as pdf:
        for figure in figures:
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
    return output_path


def build_result_set_summary(cases: list[AnalysisCaseResult]) -> pd.DataFrame:
    rows = []
    for case in cases:
        row: dict[str, object] = {
            "case_id": case.case_id,
            "dataset_id": case.dataset_id,
            "display_name": case.display_name,
            "y_mm": case.y_mm,
            "is_phi_oscillated": case.is_phi_oscillated,
            "selection_label": case.selection_label,
            "n_input": case.n_input,
            "n_selected": case.n_selected,
            "min_points_per_phi": case.min_points_per_phi,
        }

        for fit_variant in ("fixed_offset", "free_phi_offsets"):
            fit = case.stress_fit_result[fit_variant]
            sigma = np.asarray(fit["sigma_MPa"], dtype=float)
            sigma_std_chi = np.asarray(fit["sigma_std_MPa_chi_scaled"], dtype=float)
            principal = np.asarray(fit["principal_stress_MPa"], dtype=float)
            principal_std_chi = np.asarray(fit["principal_stress_std_MPa_chi_scaled"], dtype=float)
            prefix = "fixed" if fit_variant == "fixed_offset" else "free"

            row[f"{prefix}_chi2_red"] = fit["chi2_red"]
            row[f"{prefix}_sigma11_MPa"] = sigma[0, 0]
            row[f"{prefix}_sigma22_MPa"] = sigma[1, 1]
            row[f"{prefix}_sigma12_MPa"] = sigma[0, 1]
            row[f"{prefix}_sigma11_std_chi_MPa"] = sigma_std_chi[0]
            row[f"{prefix}_sigma22_std_chi_MPa"] = sigma_std_chi[1]
            row[f"{prefix}_sigma12_std_chi_MPa"] = sigma_std_chi[2]
            row[f"{prefix}_sigma1_MPa"] = principal[0]
            row[f"{prefix}_sigma2_MPa"] = principal[1]
            row[f"{prefix}_sigma1_std_chi_MPa"] = principal_std_chi[0]
            row[f"{prefix}_sigma2_std_chi_MPa"] = principal_std_chi[1]

        rows.append(row)

    return pd.DataFrame(rows)


def run_stress_result_set() -> tuple[ResultSetArtifacts, pd.DataFrame]:
    cases: list[AnalysisCaseResult] = []
    for module_name in STRESS_CONFIG_MODULES:
        for variant in SELECTION_VARIANTS:
            print(f"Running {module_name} / {variant.label}")
            cases.append(build_analysis_case(module_name, variant))

    artifacts = write_stress_result_set(
        cases=cases,
        output_root=RESULT_SET_OUTPUT_ROOT,
        result_set_label=RESULT_SET_LABEL,
        result_set_id=RESULT_SET_ID,
        source_script=str(Path(__file__).relative_to(PROJECT_ROOT)),
    )
    print(f"Wrote result set: {artifacts.output_dir}")
    if WRITE_CASE_PDFS:
        for case in cases:
            pdf_path = write_case_diagnostics_pdf(case, artifacts.output_dir)
            print(f"Wrote stress diagnostics PDF: {pdf_path}")
    return artifacts, build_result_set_summary(cases)


def print_result_set_summary(summary_df: pd.DataFrame) -> None:
    display_columns = [
        "dataset_id",
        "selection_label",
        "n_selected",
        "fixed_chi2_red",
        "free_chi2_red",
        "fixed_sigma11_MPa",
        "fixed_sigma22_MPa",
        "fixed_sigma12_MPa",
        "free_sigma11_MPa",
        "free_sigma22_MPa",
        "free_sigma12_MPa",
    ]
    available_columns = [column for column in display_columns if column in summary_df.columns]
    print(summary_df[available_columns].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    _, summary = run_stress_result_set()
    print_result_set_summary(summary)
