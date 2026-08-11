from __future__ import annotations

"""
Single-scan XRD peak fitting engine.

This module keeps the optimizer-facing model compact while exposing a concrete
per-scan fit definition to the rest of the project. A scan-independent
`ScanFitPreset` describes how to build a fit for a scan. The resulting
`ScanFitDefinition` is fully concrete and is the only input that reaches the
optimizer boundary.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from math_and_physics_models import constants as const, xrd_math_models, physics_models as phys
from data_io import read_raw_to_cvs

PEAK_PARAMETER_FIELD_NAMES = (
    "amplitude",
    "ka1_two_theta_deg",
    "fwhm_deg",
    "eta",
    "background_slope",
    "background_at_x0",
)


@dataclass(frozen=True)
class RoiDefinition:
    min_two_theta_deg: float
    max_two_theta_deg: float
    reference_center_deg: float
    source: str


@dataclass(frozen=True)
class FitParameter:
    value: float
    lower: float
    upper: float
    value_source: str = "auto_default"
    bounds_source: str = "auto_default"


@dataclass(frozen=True)
class PeakParameterSet:
    amplitude: FitParameter
    ka1_two_theta_deg: FitParameter
    fwhm_deg: FitParameter
    eta: FitParameter
    background_slope: FitParameter
    background_at_x0: FitParameter


@dataclass(frozen=True)
class FitParameterPatch:
    value: float | None = None
    lower: float | None = None
    upper: float | None = None
    value_source: str | None = None
    bounds_source: str | None = None


@dataclass(frozen=True)
class PeakParameterPatchSet:
    amplitude: FitParameterPatch | None = None
    ka1_two_theta_deg: FitParameterPatch | None = None
    fwhm_deg: FitParameterPatch | None = None
    eta: FitParameterPatch | None = None
    background_slope: FitParameterPatch | None = None
    background_at_x0: FitParameterPatch | None = None


@dataclass(frozen=True)
class AdaptiveRoiRefitConfig:
    enabled: bool = False
    left_margin_fwhm: float = 2.5
    right_margin_fwhm: float = 2.0


@dataclass(frozen=True)
class ScanFitPreset:
    default_roi_half_width_deg: float = 1.0
    roi_override: tuple[float, float] | None = None
    parameter_updates: PeakParameterPatchSet | None = None
    adaptive_refit: AdaptiveRoiRefitConfig | None = None


@dataclass(frozen=True)
class ScanFitDefinition:
    detector_header_two_theta_deg: float
    roi: RoiDefinition
    parameters: PeakParameterSet


@dataclass(frozen=True)
class ParameterQualityRule:
    """Optional quality limits for one fitted parameter."""

    bound_margin_fraction: float | None = None
    absolute_std_max: float | None = None
    relative_std_max: float | None = None


@dataclass(frozen=True)
class PeakParameterQualityConfig:
    """Per-parameter quality rules; default rules disable all parameter checks."""

    amplitude: ParameterQualityRule = field(default_factory=ParameterQualityRule)
    ka1_two_theta_deg: ParameterQualityRule = field(default_factory=ParameterQualityRule)
    fwhm_deg: ParameterQualityRule = field(default_factory=ParameterQualityRule)
    eta: ParameterQualityRule = field(default_factory=ParameterQualityRule)
    background_slope: ParameterQualityRule = field(default_factory=ParameterQualityRule)
    background_at_x0: ParameterQualityRule = field(default_factory=ParameterQualityRule)


@dataclass(frozen=True)
class FitQualityConfig:
    """Thresholds that decide whether a fit result needs manual review."""

    relative_rmse_threshold: float = 0.15
    absolute_rmse_threshold: float | None = None
    ka1_roi_edge_margin_fraction: float = 0.05
    ka1_roi_edge_margin_deg_min: float = 0.02
    ka1_roi_reference_offset_fraction: float = 0.35
    parameter_quality: PeakParameterQualityConfig = field(default_factory=PeakParameterQualityConfig)


@dataclass(frozen=True)
class PeakFitResult:
    csv_file_path: str
    success: bool
    optimizer_message: str
    amplitude: float
    amplitude_std: float
    ka1_two_theta_deg: float
    ka1_two_theta_deg_std: float
    fwhm_deg: float
    fwhm_deg_std: float
    eta: float
    eta_std: float
    ka1_integral_intensity_counts_deg: float
    background_slope: float
    background_slope_std: float
    background_at_x0: float
    background_at_x0_std: float
    parameter_names: tuple[str, ...]
    parameter_covariance: np.ndarray | None
    rmse: float
    relative_rmse: float
    roi_two_theta_deg: np.ndarray
    roi_intensity_counts: np.ndarray
    fitted_intensity_counts: np.ndarray
    ka1_component_intensity_counts: np.ndarray
    ka2_component_intensity_counts: np.ndarray
    residuals: np.ndarray
    prefit_flags: tuple[str, ...]
    postfit_flags: tuple[str, ...]
    quality_flags: tuple[str, ...]
    review_required: bool


def load_scan_csv(csv_file_path: str) -> tuple[np.ndarray, np.ndarray]:
    two_theta_deg, intensity_counts = np.loadtxt(csv_file_path, delimiter=",", unpack=True, skiprows=1)
    return two_theta_deg, intensity_counts


def load_detector_header_two_theta_deg(csv_file_path: str) -> float:
    raw_file_path = str(Path(csv_file_path).with_suffix(".raw"))
    _, detector_header_two_theta_deg, _ = read_raw_to_cvs.load_raw_scan_and_metadata(raw_file_path)
    return float(detector_header_two_theta_deg)


def format_roi_source_label(roi_source: str) -> str:
    labels = {
        "reference_center_from_header": "reference center from header",
        "manual_override": "manual ROI midpoint",
        "adaptive_doublet_refit": "adaptive doublet refit",
    }
    return labels.get(roi_source, roi_source.replace("_", " "))


def roi_definition_from_dict(data: dict) -> RoiDefinition:
    return RoiDefinition(
        min_two_theta_deg=float(data["min_two_theta_deg"]),
        max_two_theta_deg=float(data["max_two_theta_deg"]),
        reference_center_deg=float(data["reference_center_deg"]),
        source=data["source"],
    )


def fit_parameter_from_dict(data: dict) -> FitParameter:
    return FitParameter(
        value=float(data["value"]),
        lower=float(data["lower"]),
        upper=float(data["upper"]),
        value_source=data.get("value_source", "auto_default"),
        bounds_source=data.get("bounds_source", "auto_default"),
    )


def peak_parameter_set_from_dict(data: dict) -> PeakParameterSet:
    return PeakParameterSet(
        amplitude=fit_parameter_from_dict(data["amplitude"]),
        ka1_two_theta_deg=fit_parameter_from_dict(data["ka1_two_theta_deg"]),
        fwhm_deg=fit_parameter_from_dict(data["fwhm_deg"]),
        eta=fit_parameter_from_dict(data["eta"]),
        background_slope=fit_parameter_from_dict(data["background_slope"]),
        background_at_x0=fit_parameter_from_dict(data["background_at_x0"]),
    )


def scan_fit_definition_from_dict(data: dict) -> ScanFitDefinition:
    return ScanFitDefinition(
        detector_header_two_theta_deg=float(data["detector_header_two_theta_deg"]),
        roi=roi_definition_from_dict(data["roi"]),
        parameters=peak_parameter_set_from_dict(data["parameters"]),
    )


def parameter_quality_rule_from_dict(data: dict | ParameterQualityRule | None) -> ParameterQualityRule:
    """Restore one parameter quality rule from persisted JSON data."""

    if isinstance(data, ParameterQualityRule):
        return data
    if data is None:
        return ParameterQualityRule()
    return ParameterQualityRule(
        bound_margin_fraction=(
            None if data.get("bound_margin_fraction") is None else float(data["bound_margin_fraction"])
        ),
        absolute_std_max=None if data.get("absolute_std_max") is None else float(data["absolute_std_max"]),
        relative_std_max=None if data.get("relative_std_max") is None else float(data["relative_std_max"]),
    )


def peak_parameter_quality_config_from_dict(
    data: dict | PeakParameterQualityConfig | None,
) -> PeakParameterQualityConfig:
    """Restore all parameter quality rules from persisted JSON data."""

    if isinstance(data, PeakParameterQualityConfig):
        return data
    resolved_data = data or {}
    return PeakParameterQualityConfig(
        **{
            field_name: parameter_quality_rule_from_dict(resolved_data.get(field_name))
            for field_name in PEAK_PARAMETER_FIELD_NAMES
        }
    )


def peak_fit_result_to_dict(result: PeakFitResult) -> dict:
    return {
        "csv_file_path": result.csv_file_path,
        "success": result.success,
        "optimizer_message": result.optimizer_message,
        "amplitude": result.amplitude,
        "amplitude_std": result.amplitude_std,
        "ka1_two_theta_deg": result.ka1_two_theta_deg,
        "ka1_two_theta_deg_std": result.ka1_two_theta_deg_std,
        "fwhm_deg": result.fwhm_deg,
        "fwhm_deg_std": result.fwhm_deg_std,
        "eta": result.eta,
        "eta_std": result.eta_std,
        "ka1_integral_intensity_counts_deg": result.ka1_integral_intensity_counts_deg,
        "background_slope": result.background_slope,
        "background_slope_std": result.background_slope_std,
        "background_at_x0": result.background_at_x0,
        "background_at_x0_std": result.background_at_x0_std,
        "parameter_names": list(result.parameter_names),
        "parameter_covariance": (
            None if result.parameter_covariance is None else np.asarray(result.parameter_covariance, dtype=float).tolist()
        ),
        "rmse": result.rmse,
        "relative_rmse": result.relative_rmse,
        "roi_two_theta_deg": np.asarray(result.roi_two_theta_deg, dtype=float).tolist(),
        "roi_intensity_counts": np.asarray(result.roi_intensity_counts, dtype=float).tolist(),
        "fitted_intensity_counts": np.asarray(result.fitted_intensity_counts, dtype=float).tolist(),
        "ka1_component_intensity_counts": np.asarray(result.ka1_component_intensity_counts, dtype=float).tolist(),
        "ka2_component_intensity_counts": np.asarray(result.ka2_component_intensity_counts, dtype=float).tolist(),
        "residuals": np.asarray(result.residuals, dtype=float).tolist(),
        "prefit_flags": list(result.prefit_flags),
        "postfit_flags": list(result.postfit_flags),
        "quality_flags": list(result.quality_flags),
        "review_required": result.review_required,
    }


def peak_fit_result_from_dict(data: dict) -> PeakFitResult:
    parameter_covariance_data = data.get("parameter_covariance")
    return PeakFitResult(
        csv_file_path=str(data["csv_file_path"]),
        success=bool(data["success"]),
        optimizer_message=str(data["optimizer_message"]),
        amplitude=float(data["amplitude"]),
        amplitude_std=float(data["amplitude_std"]),
        ka1_two_theta_deg=float(data["ka1_two_theta_deg"]),
        ka1_two_theta_deg_std=float(data["ka1_two_theta_deg_std"]),
        fwhm_deg=float(data["fwhm_deg"]),
        fwhm_deg_std=float(data["fwhm_deg_std"]),
        eta=float(data["eta"]),
        eta_std=float(data["eta_std"]),
        ka1_integral_intensity_counts_deg=float(data["ka1_integral_intensity_counts_deg"]),
        background_slope=float(data["background_slope"]),
        background_slope_std=float(data["background_slope_std"]),
        background_at_x0=float(data["background_at_x0"]),
        background_at_x0_std=float(data["background_at_x0_std"]),
        parameter_names=tuple(data.get("parameter_names", PEAK_PARAMETER_FIELD_NAMES)),
        parameter_covariance=(
            None
            if parameter_covariance_data is None
            else np.asarray(parameter_covariance_data, dtype=float)
        ),
        rmse=float(data["rmse"]),
        relative_rmse=float(data["relative_rmse"]),
        roi_two_theta_deg=np.asarray(data["roi_two_theta_deg"], dtype=float),
        roi_intensity_counts=np.asarray(data["roi_intensity_counts"], dtype=float),
        fitted_intensity_counts=np.asarray(data["fitted_intensity_counts"], dtype=float),
        ka1_component_intensity_counts=np.asarray(data["ka1_component_intensity_counts"], dtype=float),
        ka2_component_intensity_counts=np.asarray(data["ka2_component_intensity_counts"], dtype=float),
        residuals=np.asarray(data["residuals"], dtype=float),
        prefit_flags=tuple(data.get("prefit_flags", [])),
        postfit_flags=tuple(data.get("postfit_flags", [])),
        quality_flags=tuple(data.get("quality_flags", [])),
        review_required=bool(data["review_required"]),
    )


def _iter_peak_parameters(parameters: PeakParameterSet):
    for field_name in PEAK_PARAMETER_FIELD_NAMES:
        yield field_name, getattr(parameters, field_name)


def _median_step_size_deg(two_theta_deg: np.ndarray) -> float:
    if len(two_theta_deg) < 2:
        return 0.0
    return float(np.median(np.diff(two_theta_deg)))


def determine_default_roi_from_header_center(
    detector_header_two_theta_deg: float,
    default_roi_half_width_deg: float,
) -> RoiDefinition:
    return RoiDefinition(
        min_two_theta_deg=float(detector_header_two_theta_deg - default_roi_half_width_deg),
        max_two_theta_deg=float(detector_header_two_theta_deg + default_roi_half_width_deg),
        reference_center_deg=float(detector_header_two_theta_deg),
        source="reference_center_from_header",
    )


def resolve_roi(
    detector_header_two_theta_deg: float,
    default_roi_half_width_deg: float,
    roi_override: tuple[float, float] | None = None,
    roi_override_source: str = "manual_override",
) -> RoiDefinition:
    if roi_override is not None:
        roi_min_deg, roi_max_deg = sorted(float(value) for value in roi_override)
        if roi_min_deg == roi_max_deg:
            raise ValueError("Manual ROI requires two distinct bounds.")
        return RoiDefinition(
            min_two_theta_deg=roi_min_deg,
            max_two_theta_deg=roi_max_deg,
            reference_center_deg=0.5 * (roi_min_deg + roi_max_deg),
            source=roi_override_source,
        )

    return determine_default_roi_from_header_center(
        detector_header_two_theta_deg=detector_header_two_theta_deg,
        default_roi_half_width_deg=default_roi_half_width_deg,
    )


def extract_roi_data(
    csv_file_path: str,
    scan_two_theta_deg: np.ndarray,
    scan_intensity_counts: np.ndarray,
    roi: RoiDefinition,
) -> tuple[np.ndarray, np.ndarray]:
    roi_mask = (scan_two_theta_deg >= roi.min_two_theta_deg) & (scan_two_theta_deg <= roi.max_two_theta_deg)
    roi_two_theta_deg = scan_two_theta_deg[roi_mask]
    roi_intensity_counts = scan_intensity_counts[roi_mask]
    if len(roi_two_theta_deg) == 0:
        raise ValueError(
            f"No data points found in ROI [{roi.min_two_theta_deg:.3f}, {roi.max_two_theta_deg:.3f}] "
            f"for file {csv_file_path}."
        )
    return roi_two_theta_deg, roi_intensity_counts


def collect_prefit_roi_flags(roi_two_theta_deg: np.ndarray, roi_intensity_counts: np.ndarray) -> tuple[str, ...]:
    flags: list[str] = []

    if len(roi_two_theta_deg) < 10:
        flags.append("roi_low_point_count")
        return tuple(flags)

    peak_index = int(np.argmax(roi_intensity_counts))
    edge_margin_points = min(3, max(len(roi_two_theta_deg) // 10, 1))
    if peak_index <= edge_margin_points:
        flags.append("roi_raw_max_near_left_edge")
    if peak_index >= len(roi_two_theta_deg) - 1 - edge_margin_points:
        flags.append("roi_raw_max_near_right_edge")

    return tuple(flags)


def build_default_peak_parameter_set(
    roi_two_theta_deg: np.ndarray,
    roi_intensity_counts: np.ndarray,
    roi_reference_center_deg: float,
) -> PeakParameterSet:
    step_size_deg = _median_step_size_deg(roi_two_theta_deg)
    background_at_x0_guess = float(np.percentile(roi_intensity_counts, 10))
    amplitude_guess = max(float(np.max(roi_intensity_counts) - background_at_x0_guess), 1.0)
    fwhm_guess_deg = max(0.2, 8.0 * step_size_deg)
    minimum_fwhm_deg = max(3.0 * step_size_deg, np.finfo(float).eps)

    return PeakParameterSet(
        amplitude=FitParameter(
            value=amplitude_guess,
            lower=0.0,
            upper=max(amplitude_guess * 3.0, amplitude_guess + 1.0),
        ),
        ka1_two_theta_deg=FitParameter(
            value=float(roi_reference_center_deg),
            lower=float(np.min(roi_two_theta_deg)),
            upper=float(np.max(roi_two_theta_deg)),
        ),
        fwhm_deg=FitParameter(
            value=fwhm_guess_deg,
            lower=minimum_fwhm_deg,
            upper=2.0,
        ),
        eta=FitParameter(value=0.5, lower=0.0, upper=1.0),
        background_slope=FitParameter(value=0.0, lower=-np.inf, upper=np.inf),
        background_at_x0=FitParameter(
            value=background_at_x0_guess,
            lower=0.0,
            upper=np.inf,
        ),
    )


def _apply_fit_parameter_patch(
    parameter: FitParameter,
    patch: FitParameterPatch,
    default_value_source: str,
    default_bounds_source: str,
) -> FitParameter:
    value = parameter.value if patch.value is None else float(patch.value)
    lower = parameter.lower if patch.lower is None else float(patch.lower)
    upper = parameter.upper if patch.upper is None else float(patch.upper)
    value_source = parameter.value_source if patch.value is None else (patch.value_source or default_value_source)
    bounds_changed = patch.lower is not None or patch.upper is not None
    bounds_source = parameter.bounds_source if not bounds_changed else (patch.bounds_source or default_bounds_source)
    return FitParameter(
        value=value,
        lower=lower,
        upper=upper,
        value_source=value_source,
        bounds_source=bounds_source,
    )


def patch_scan_fit_definition(
    definition: ScanFitDefinition,
    roi_bounds_deg: tuple[float, float] | None = None,
    parameter_updates: PeakParameterPatchSet | None = None,
    roi_source: str = "manual_override",
    default_value_source: str = "manual_override",
    default_bounds_source: str = "manual_override",
) -> ScanFitDefinition:
    updated_definition = definition

    if roi_bounds_deg is not None:
        roi_min_deg, roi_max_deg = sorted(float(value) for value in roi_bounds_deg)
        if roi_min_deg == roi_max_deg:
            raise ValueError("Manual ROI requires two distinct bounds.")
        updated_definition = replace(
            updated_definition,
            roi=RoiDefinition(
                min_two_theta_deg=roi_min_deg,
                max_two_theta_deg=roi_max_deg,
                reference_center_deg=0.5 * (roi_min_deg + roi_max_deg),
                source=roi_source,
            ),
        )

    if parameter_updates is None:
        return updated_definition

    updated_parameters = updated_definition.parameters
    for field_name in PEAK_PARAMETER_FIELD_NAMES:
        parameter_patch = getattr(parameter_updates, field_name)
        if parameter_patch is None:
            continue
        updated_parameters = replace(
            updated_parameters,
            **{
                field_name: _apply_fit_parameter_patch(
                    getattr(updated_parameters, field_name),
                    parameter_patch,
                    default_value_source=default_value_source,
                    default_bounds_source=default_bounds_source,
                )
            },
        )

    return replace(updated_definition, parameters=updated_parameters)


def build_scan_fit_definition_from_preset(
    csv_file_path: str,
    preset: ScanFitPreset,
    scan_two_theta_deg: np.ndarray | None = None,
    scan_intensity_counts: np.ndarray | None = None,
    roi_override_source: str = "manual_override",
    parameter_value_source: str = "manual_override",
    parameter_bounds_source: str = "manual_override",
) -> ScanFitDefinition:
    resolved_two_theta_deg, resolved_intensity_counts = (
        load_scan_csv(csv_file_path) if scan_two_theta_deg is None or scan_intensity_counts is None
        else (scan_two_theta_deg, scan_intensity_counts)
    )
    detector_header_two_theta_deg = load_detector_header_two_theta_deg(csv_file_path)
    roi = resolve_roi(
        detector_header_two_theta_deg=detector_header_two_theta_deg,
        default_roi_half_width_deg=preset.default_roi_half_width_deg,
        roi_override=preset.roi_override,
        roi_override_source=roi_override_source,
    )
    roi_two_theta_deg, roi_intensity_counts = extract_roi_data(
        csv_file_path,
        resolved_two_theta_deg,
        resolved_intensity_counts,
        roi,
    )
    definition = ScanFitDefinition(
        detector_header_two_theta_deg=detector_header_two_theta_deg,
        roi=roi,
        parameters=build_default_peak_parameter_set(
            roi_two_theta_deg,
            roi_intensity_counts,
            roi_reference_center_deg=roi.reference_center_deg,
        ),
    )
    if preset.parameter_updates is not None:
        definition = patch_scan_fit_definition(
            definition,
            parameter_updates=preset.parameter_updates,
            default_value_source=parameter_value_source,
            default_bounds_source=parameter_bounds_source,
        )
    validate_scan_fit_definition(definition, roi_two_theta_deg)
    return definition


def validate_scan_fit_definition(definition: ScanFitDefinition, roi_two_theta_deg: np.ndarray) -> None:
    roi = definition.roi
    if roi.min_two_theta_deg >= roi.max_two_theta_deg:
        raise ValueError("ROI bounds are invalid: lower >= upper.")
    if not roi.min_two_theta_deg <= roi.reference_center_deg <= roi.max_two_theta_deg:
        raise ValueError("ROI reference center must lie inside the ROI.")

    ka1_two_theta_parameter = definition.parameters.ka1_two_theta_deg
    if not float(np.min(roi_two_theta_deg)) <= ka1_two_theta_parameter.value <= float(np.max(roi_two_theta_deg)):
        raise ValueError("Initial Kalpha1 2theta must lie inside the selected ROI.")

    for field_name, parameter in _iter_peak_parameters(definition.parameters):
        if parameter.lower >= parameter.upper:
            raise ValueError(f"Bounds for {field_name} are invalid: lower >= upper.")
        if not parameter.lower <= parameter.value <= parameter.upper:
            raise ValueError(f"Initial value for {field_name} must lie inside its bounds.")

    if definition.parameters.amplitude.value < 0.0:
        raise ValueError("Initial amplitude must not be negative.")
    if definition.parameters.fwhm_deg.value <= 0.0:
        raise ValueError("Initial FWHM must be positive.")
    if not 0.0 <= definition.parameters.eta.value <= 1.0:
        raise ValueError("Initial eta must lie between 0 and 1.")


def parameter_values_to_list(parameters: PeakParameterSet) -> list[float]:
    return [getattr(parameters, field_name).value for field_name in PEAK_PARAMETER_FIELD_NAMES]


def parameter_bounds_to_optimizer_bounds(parameters: PeakParameterSet) -> list[tuple[float, float]]:
    return [
        (getattr(parameters, field_name).lower, getattr(parameters, field_name).upper)
        for field_name in PEAK_PARAMETER_FIELD_NAMES
    ]


def summarize_parameter_value_sources(parameters: PeakParameterSet) -> str:
    return _summarize_sources(getattr(parameters, field_name).value_source for field_name in PEAK_PARAMETER_FIELD_NAMES)


def summarize_parameter_bounds_sources(parameters: PeakParameterSet) -> str:
    return _summarize_sources(getattr(parameters, field_name).bounds_source for field_name in PEAK_PARAMETER_FIELD_NAMES)


def _summarize_sources(sources) -> str:
    unique_sources = tuple(dict.fromkeys(sources))
    if len(unique_sources) == 1:
        return unique_sources[0]
    return "mixed"


def _check_bound_proximity(
    value: float,
    bound: tuple[float, float],
    margin_fraction: float,
) -> tuple[bool, bool]:
    lower_bound, upper_bound = bound
    if not np.isfinite(lower_bound) and not np.isfinite(upper_bound):
        return False, False

    finite_values = [candidate for candidate in (lower_bound, upper_bound) if np.isfinite(candidate)]
    scale = max(abs(candidate) for candidate in finite_values) if finite_values else 1.0
    span = upper_bound - lower_bound if np.isfinite(lower_bound) and np.isfinite(upper_bound) else scale
    margin = max(margin_fraction * max(span, scale, 1.0), 1e-9)

    near_lower_bound = np.isfinite(lower_bound) and abs(value - lower_bound) <= margin
    near_upper_bound = np.isfinite(upper_bound) and abs(upper_bound - value) <= margin
    return near_lower_bound, near_upper_bound


def collect_postfit_roi_flags(
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    quality_config: FitQualityConfig,
) -> tuple[str, ...]:
    flags: list[str] = []

    roi_lower_bound_deg = fit_definition.roi.min_two_theta_deg
    roi_upper_bound_deg = fit_definition.roi.max_two_theta_deg
    roi_width_deg = roi_upper_bound_deg - roi_lower_bound_deg
    edge_margin_deg = max(
        quality_config.ka1_roi_edge_margin_fraction * roi_width_deg,
        quality_config.ka1_roi_edge_margin_deg_min,
    )

    if result.ka1_two_theta_deg - roi_lower_bound_deg <= edge_margin_deg:
        flags.append("fit_ka1_two_theta_near_left_roi_edge")
    if roi_upper_bound_deg - result.ka1_two_theta_deg <= edge_margin_deg:
        flags.append("fit_ka1_two_theta_near_right_roi_edge")
    if abs(result.ka1_two_theta_deg - fit_definition.roi.reference_center_deg) >= quality_config.ka1_roi_reference_offset_fraction * roi_width_deg:
        flags.append("fit_ka1_two_theta_far_from_roi_reference")

    return tuple(flags)


def _deduplicate_flags(flags: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(flags))


def collect_roi_quality_flags(result: PeakFitResult) -> tuple[str, ...]:
    """Return ROI-related flags collected before and after fitting."""

    return result.prefit_flags + result.postfit_flags


def collect_optimizer_quality_flags(result: PeakFitResult) -> tuple[str, ...]:
    """Flag failed optimizer results."""

    if result.success:
        return tuple()
    return ("optimizer_failed",)


def collect_residual_quality_flags(
    result: PeakFitResult,
    quality_config: FitQualityConfig,
) -> tuple[str, ...]:
    """Flag fits with RMSE above the configured residual limits."""

    flags: list[str] = []

    if quality_config.absolute_rmse_threshold is not None and result.rmse > quality_config.absolute_rmse_threshold:
        flags.append("fit_rmse_high_absolute")
    if result.relative_rmse > quality_config.relative_rmse_threshold:
        flags.append("fit_rmse_high_relative")

    return tuple(flags)


def collect_parameter_bound_quality_flags(
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    quality_config: FitQualityConfig,
) -> tuple[str, ...]:
    """Flag fitted parameters that ended close to configured optimizer bounds."""

    if not result.success:
        return tuple()

    flags: list[str] = []
    for field_name in PEAK_PARAMETER_FIELD_NAMES:
        rule = getattr(quality_config.parameter_quality, field_name)
        if rule.bound_margin_fraction is None:
            continue

        parameter = getattr(fit_definition.parameters, field_name)
        value = float(getattr(result, field_name))
        near_lower_bound, near_upper_bound = _check_bound_proximity(
            value,
            (parameter.lower, parameter.upper),
            rule.bound_margin_fraction,
        )
        if near_lower_bound:
            flags.append(f"fit_parameter_{field_name}_near_lower_bound")
        if near_upper_bound:
            flags.append(f"fit_parameter_{field_name}_near_upper_bound")

    return tuple(flags)


def collect_parameter_uncertainty_quality_flags(
    result: PeakFitResult,
    quality_config: FitQualityConfig,
) -> tuple[str, ...]:
    """Flag fitted parameters with too large absolute or relative 1-sigma errors."""

    if not result.success:
        return tuple()

    flags: list[str] = []
    for field_name in PEAK_PARAMETER_FIELD_NAMES:
        rule = getattr(quality_config.parameter_quality, field_name)
        if rule.absolute_std_max is None and rule.relative_std_max is None:
            continue

        value = float(getattr(result, field_name))
        std = float(getattr(result, f"{field_name}_std"))
        if not np.isfinite(std):
            flags.append(f"fit_parameter_{field_name}_std_not_finite")
            continue

        if rule.absolute_std_max is not None and std > rule.absolute_std_max:
            flags.append(f"fit_parameter_{field_name}_std_high_absolute")

        if rule.relative_std_max is None:
            continue
        if not np.isfinite(value) or abs(value) <= np.finfo(float).eps:
            flags.append(f"fit_parameter_{field_name}_relative_std_not_evaluable")
            continue
        if std / abs(value) > rule.relative_std_max:
            flags.append(f"fit_parameter_{field_name}_std_high_relative")

    return tuple(flags)


def evaluate_fit_quality(
    fit_definition: ScanFitDefinition,
    result: PeakFitResult,
    quality_config: FitQualityConfig,
) -> tuple[tuple[str, ...], bool]:
    """Collect all quality flags and return whether manual review is required."""

    flags = (
        collect_roi_quality_flags(result)
        + collect_optimizer_quality_flags(result)
        + collect_residual_quality_flags(result, quality_config)
        + collect_parameter_bound_quality_flags(fit_definition, result, quality_config)
        + collect_parameter_uncertainty_quality_flags(result, quality_config)
    )

    quality_flags = _deduplicate_flags(flags)
    return quality_flags, bool(quality_flags)


def _build_adaptive_doublet_roi(
    first_pass_result: PeakFitResult,
    scan_two_theta_deg: np.ndarray,
    adaptive_refit: AdaptiveRoiRefitConfig,
) -> tuple[float, float]:
    ka1_center_deg = first_pass_result.ka1_two_theta_deg
    ka2_center_deg = phys.calculate_kalpha2_two_theta_from_kalpha1(ka1_center_deg)
    left_bound_deg = ka1_center_deg - adaptive_refit.left_margin_fwhm * first_pass_result.fwhm_deg
    right_bound_deg = ka2_center_deg + adaptive_refit.right_margin_fwhm * first_pass_result.fwhm_deg
    scan_min_deg = float(np.min(scan_two_theta_deg))
    scan_max_deg = float(np.max(scan_two_theta_deg))
    return (
        max(left_bound_deg, scan_min_deg),
        min(right_bound_deg, scan_max_deg),
    )


def _build_parameter_value_patch_from_result(result: PeakFitResult) -> PeakParameterPatchSet:
    return PeakParameterPatchSet(
        amplitude=FitParameterPatch(value=result.amplitude, value_source="adaptive_refit_from_first_pass"),
        ka1_two_theta_deg=FitParameterPatch(
            value=result.ka1_two_theta_deg,
            value_source="adaptive_refit_from_first_pass",
        ),
        fwhm_deg=FitParameterPatch(value=result.fwhm_deg, value_source="adaptive_refit_from_first_pass"),
        eta=FitParameterPatch(value=result.eta, value_source="adaptive_refit_from_first_pass"),
        background_slope=FitParameterPatch(
            value=result.background_slope,
            value_source="adaptive_refit_from_first_pass",
        ),
        background_at_x0=FitParameterPatch(
            value=result.background_at_x0,
            value_source="adaptive_refit_from_first_pass",
        ),
    )


def build_adaptive_refit_definition(
    csv_file_path: str,
    first_pass_definition: ScanFitDefinition,
    first_pass_result: PeakFitResult,
    scan_two_theta_deg: np.ndarray,
    scan_intensity_counts: np.ndarray,
    adaptive_refit: AdaptiveRoiRefitConfig,
) -> ScanFitDefinition:
    adaptive_roi_bounds = _build_adaptive_doublet_roi(first_pass_result, scan_two_theta_deg, adaptive_refit)
    adaptive_roi = resolve_roi(
        detector_header_two_theta_deg=first_pass_definition.detector_header_two_theta_deg,
        default_roi_half_width_deg=0.0,
        roi_override=adaptive_roi_bounds,
        roi_override_source="adaptive_doublet_refit",
    )
    roi_two_theta_deg, roi_intensity_counts = extract_roi_data(
        csv_file_path,
        scan_two_theta_deg,
        scan_intensity_counts,
        adaptive_roi,
    )
    definition = ScanFitDefinition(
        detector_header_two_theta_deg=first_pass_definition.detector_header_two_theta_deg,
        roi=adaptive_roi,
        parameters=build_default_peak_parameter_set(
            roi_two_theta_deg,
            roi_intensity_counts,
            roi_reference_center_deg=adaptive_roi.reference_center_deg,
        ),
    )
    definition = patch_scan_fit_definition(
        definition,
        parameter_updates=_build_parameter_value_patch_from_result(first_pass_result),
        default_value_source="adaptive_refit_from_first_pass",
        default_bounds_source="auto_default",
    )
    validate_scan_fit_definition(definition, roi_two_theta_deg)
    return definition


def _fit_single_pass_with_definition(
    csv_file_path: str,
    scan_two_theta_deg: np.ndarray,
    scan_intensity_counts: np.ndarray,
    fit_definition: ScanFitDefinition,
    quality_config: FitQualityConfig,
) -> PeakFitResult:
    roi_two_theta_deg, roi_intensity_counts = extract_roi_data(
        csv_file_path,
        scan_two_theta_deg,
        scan_intensity_counts,
        fit_definition.roi,
    )
    validate_scan_fit_definition(fit_definition, roi_two_theta_deg)
    prefit_flags = collect_prefit_roi_flags(roi_two_theta_deg, roi_intensity_counts)

    optimization_result = xrd_math_models.fit_doublet_peaks(
        roi_two_theta_deg,
        roi_intensity_counts,
        const.LAM_K1,
        const.LAM_K2,
        const.INTENSITY_RATIO,
        parameter_values_to_list(fit_definition.parameters),
        parameter_bounds_to_optimizer_bounds(fit_definition.parameters),
        fit_definition.detector_header_two_theta_deg,
    )
    amplitude, ka1_center_deg, fwhm_deg, eta, background_slope, background_at_x0 = optimization_result.x
    parameter_covariance = xrd_math_models.covariance_matrix_from_least_squares_result(optimization_result)
    parameter_uncertainties = xrd_math_models.parameter_uncertainties_from_least_squares_result(optimization_result)
    (
        amplitude_std,
        ka1_two_theta_deg_std,
        fwhm_deg_std,
        eta_std,
        background_slope_std,
        background_at_x0_std,
    ) = (float(value) for value in parameter_uncertainties)
    fitted_intensity_counts = xrd_math_models.doublet_model_f(
        optimization_result.x,
        roi_two_theta_deg,
        const.LAM_K1,
        const.LAM_K2,
        const.INTENSITY_RATIO,
        fit_definition.detector_header_two_theta_deg,
    )
    residuals = xrd_math_models.residuals_f(roi_intensity_counts, fitted_intensity_counts)

    ka2_center_deg = phys.calculate_kalpha2_two_theta_from_kalpha1(ka1_center_deg)
    background_counts = xrd_math_models.background_f(
        roi_two_theta_deg,
        background_slope,
        background_at_x0,
        fit_definition.detector_header_two_theta_deg,
    )
    ka1_component_intensity_counts = (
            xrd_math_models.pseudo_voigt_f(roi_two_theta_deg, amplitude, ka1_center_deg, fwhm_deg, eta)
            + background_counts
    )
    ka2_component_intensity_counts = (
            xrd_math_models.pseudo_voigt_f(
            roi_two_theta_deg,
            amplitude * const.INTENSITY_RATIO,
            ka2_center_deg,
            fwhm_deg,
            eta,
        )
            + background_counts
    )
    rmse = xrd_math_models.root_mean_square_error_f(residuals)
    relative_rmse = float(
        rmse / max(float(np.max(roi_intensity_counts) - np.min(roi_intensity_counts)), 1.0)
    )
    ka1_integral_intensity_counts_deg = xrd_math_models.integral_intensity_of_peak_k1(
        amplitude=amplitude,
        fwhm=fwhm_deg,
        eta=eta,
    )

    result = PeakFitResult(
        csv_file_path=csv_file_path,
        success=bool(optimization_result.success),
        optimizer_message=str(optimization_result.message),
        amplitude=float(amplitude),
        amplitude_std=amplitude_std,
        ka1_two_theta_deg=float(ka1_center_deg),
        ka1_two_theta_deg_std=ka1_two_theta_deg_std,
        fwhm_deg=float(fwhm_deg),
        fwhm_deg_std=fwhm_deg_std,
        eta=float(eta),
        eta_std=eta_std,
        ka1_integral_intensity_counts_deg=ka1_integral_intensity_counts_deg,
        background_slope=float(background_slope),
        background_slope_std=background_slope_std,
        background_at_x0=float(background_at_x0),
        background_at_x0_std=background_at_x0_std,
        parameter_names=PEAK_PARAMETER_FIELD_NAMES,
        parameter_covariance=parameter_covariance,
        rmse=rmse,
        relative_rmse=relative_rmse,
        roi_two_theta_deg=roi_two_theta_deg,
        roi_intensity_counts=roi_intensity_counts,
        fitted_intensity_counts=fitted_intensity_counts,
        ka1_component_intensity_counts=ka1_component_intensity_counts,
        ka2_component_intensity_counts=ka2_component_intensity_counts,
        residuals=residuals,
        prefit_flags=prefit_flags,
        postfit_flags=tuple(),
        quality_flags=tuple(),
        review_required=False,
    )
    postfit_flags = collect_postfit_roi_flags(fit_definition, result, quality_config)
    result = replace(result, postfit_flags=postfit_flags)
    quality_flags, review_required = evaluate_fit_quality(fit_definition, result, quality_config)
    return replace(result, quality_flags=quality_flags, review_required=review_required)


def fit_peak_file_with_definition(
    csv_file_path: str,
    definition: ScanFitDefinition,
    quality_config: FitQualityConfig | None = None,
) -> PeakFitResult:
    quality_config = quality_config or FitQualityConfig()
    scan_two_theta_deg, scan_intensity_counts = load_scan_csv(csv_file_path)
    return _fit_single_pass_with_definition(
        csv_file_path,
        scan_two_theta_deg,
        scan_intensity_counts,
        definition,
        quality_config,
    )


def fit_peak_file_with_preset(
    csv_file_path: str,
    preset: ScanFitPreset,
    quality_config: FitQualityConfig | None = None,
) -> tuple[ScanFitDefinition, PeakFitResult]:
    quality_config = quality_config or FitQualityConfig()
    scan_two_theta_deg, scan_intensity_counts = load_scan_csv(csv_file_path)
    first_pass_definition = build_scan_fit_definition_from_preset(
        csv_file_path,
        preset,
        scan_two_theta_deg=scan_two_theta_deg,
        scan_intensity_counts=scan_intensity_counts,
    )
    first_pass_result = _fit_single_pass_with_definition(
        csv_file_path,
        scan_two_theta_deg,
        scan_intensity_counts,
        first_pass_definition,
        quality_config,
    )

    adaptive_refit = preset.adaptive_refit
    if adaptive_refit is None or not adaptive_refit.enabled or preset.roi_override is not None or not first_pass_result.success:
        return first_pass_definition, first_pass_result

    second_pass_definition = build_adaptive_refit_definition(
        csv_file_path=csv_file_path,
        first_pass_definition=first_pass_definition,
        first_pass_result=first_pass_result,
        scan_two_theta_deg=scan_two_theta_deg,
        scan_intensity_counts=scan_intensity_counts,
        adaptive_refit=adaptive_refit,
    )
    second_pass_result = _fit_single_pass_with_definition(
        csv_file_path,
        scan_two_theta_deg,
        scan_intensity_counts,
        second_pass_definition,
        quality_config,
    )
    return second_pass_definition, second_pass_result


def fit_peak_file(
    csv_file_path: str,
    preset: ScanFitPreset | None = None,
    quality_config: FitQualityConfig | None = None,
) -> PeakFitResult:
    _, result = fit_peak_file_with_preset(
        csv_file_path,
        preset or ScanFitPreset(),
        quality_config=quality_config,
    )
    return result


def get_peak_position(csv_file_path: str, default_roi_half_width_deg: float = 1.0) -> float | None:
    result = fit_peak_file(
        csv_file_path,
        preset=ScanFitPreset(default_roi_half_width_deg=default_roi_half_width_deg),
    )
    if not result.success:
        return None
    return result.ka1_two_theta_deg


def _format_peak_parameter_set(parameters: PeakParameterSet) -> str:
    return (
        f"A={parameters.amplitude.value:.3f}, "
        f"2Theta_Ka1={parameters.ka1_two_theta_deg.value:.4f}, "
        f"FWHM={parameters.fwhm_deg.value:.4f}, "
        f"eta={parameters.eta.value:.3f}, "
        f"slope={parameters.background_slope.value:.3f}, "
        f"background_at_header={parameters.background_at_x0.value:.3f}"
    )


