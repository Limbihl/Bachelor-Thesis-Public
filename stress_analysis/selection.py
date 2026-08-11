"""Selection of peak-position rows for residual-stress analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pipeline import quality_flag_filtering


@dataclass(frozen=True)
class SelectionVariant:
    label: str
    max_ka1_two_theta_std_deg: float | None = None


def select_peak_positions(
    peak_positions_df: pd.DataFrame,
    config,
    variant: SelectionVariant,
) -> pd.DataFrame:
    accept_mask = peak_positions_df["fit_status"].astype(str).isin(set(config.ACCEPTED_FIT_STATUSES))

    if config.EXCLUDE_BY_QUALITY_FLAGS:
        excluded_flag_mask = peak_positions_df["quality_flags"].apply(
            lambda value: quality_flag_filtering.row_has_excluded_quality_flag(
                value,
                config.EXCLUDED_QUALITY_FLAGS,
                exclude_all_quality_flags=config.EXCLUDE_ALL_QUALITY_FLAGS,
            )
        )
        accept_mask &= ~excluded_flag_mask

    if variant.max_ka1_two_theta_std_deg is not None:
        ka1_std = pd.to_numeric(peak_positions_df["ka1_two_theta_deg_std"], errors="coerce")
        accept_mask &= ka1_std.notna() & (ka1_std <= variant.max_ka1_two_theta_std_deg)

    max_relative_rmse = getattr(config, "MAX_RELATIVE_RMSE", None)
    if max_relative_rmse is not None:
        relative_rmse = pd.to_numeric(peak_positions_df["relative_rmse"], errors="coerce")
        accept_mask &= relative_rmse.notna() & (relative_rmse <= float(max_relative_rmse))

    min_amplitude_counts = getattr(config, "MIN_AMPLITUDE_COUNTS", None)
    if min_amplitude_counts is not None:
        amplitude = pd.to_numeric(peak_positions_df["amplitude"], errors="coerce")
        accept_mask &= amplitude.notna() & (amplitude >= float(min_amplitude_counts))

    min_amplitude_over_rmse = getattr(config, "MIN_AMPLITUDE_OVER_RMSE", None)
    if min_amplitude_over_rmse is not None:
        amplitude = pd.to_numeric(peak_positions_df["amplitude"], errors="coerce")
        rmse = pd.to_numeric(peak_positions_df["rmse"], errors="coerce")
        with np.errstate(divide="ignore", invalid="ignore"):
            amplitude_over_rmse = amplitude / rmse
        accept_mask &= np.isfinite(amplitude_over_rmse) & (
            amplitude_over_rmse >= float(min_amplitude_over_rmse)
        )

    angle_match_tolerance_deg = float(config.ANGLE_MATCH_TOLERANCE_DEG)
    for ignored_angle_target in config.IGNORED_ANGLE_TARGETS:
        target_phi_deg, target_psi_deg = ignored_angle_target[:2]
        ignored_angle_mask = (
            peak_positions_df["phi_deg"].astype(float).sub(float(target_phi_deg)).abs()
            <= angle_match_tolerance_deg
        ) & (
            peak_positions_df["psi_deg"].astype(float).sub(float(target_psi_deg)).abs()
            <= angle_match_tolerance_deg
        )
        accept_mask &= ~ignored_angle_mask

    return peak_positions_df.loc[accept_mask].copy()
