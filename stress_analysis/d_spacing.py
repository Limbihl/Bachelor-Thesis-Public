"""Conversion from fitted peak positions to d-spacing values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from math_and_physics_models import physics_models as phys


def calculate_d_spacing_std_from_two_theta_std(two_theta_deg, two_theta_std_deg):
    two_theta_deg = np.asarray(two_theta_deg, dtype=float)
    two_theta_std_deg = np.asarray(two_theta_std_deg, dtype=float)
    theta_rad = np.deg2rad(two_theta_deg / 2.0)
    d_spacing_angstrom = phys.calculate_d_from_theta(two_theta_deg)

    with np.errstate(divide="ignore", invalid="ignore"):
        d_spacing_gradient = -d_spacing_angstrom * (1.0 / np.tan(theta_rad)) * (np.pi / 360.0)

    return np.abs(d_spacing_gradient) * two_theta_std_deg


def prepare_peak_analysis_dataframe(peak_positions_df: pd.DataFrame) -> pd.DataFrame:
    peak_analysis_df = peak_positions_df.copy()
    peak_analysis_df["phi_deg"] = pd.to_numeric(peak_analysis_df["phi_deg"], errors="coerce")
    peak_analysis_df["psi_deg"] = pd.to_numeric(peak_analysis_df["psi_deg"], errors="coerce")
    peak_analysis_df["ka1_two_theta_deg"] = pd.to_numeric(
        peak_analysis_df["ka1_two_theta_deg"],
        errors="coerce",
    )
    peak_analysis_df["ka1_two_theta_deg_std"] = pd.to_numeric(
        peak_analysis_df["ka1_two_theta_deg_std"],
        errors="coerce",
    )
    peak_analysis_df["phi_rad"] = np.deg2rad(peak_analysis_df["phi_deg"])
    peak_analysis_df["psi_rad"] = np.deg2rad(peak_analysis_df["psi_deg"])
    peak_analysis_df["sin2psi"] = np.sin(peak_analysis_df["psi_rad"]) ** 2
    peak_analysis_df["d_spacing_angstrom"] = phys.calculate_d_from_theta(
        peak_analysis_df["ka1_two_theta_deg"].to_numpy(dtype=float)
    )
    peak_analysis_df["d_spacing_std_angstrom"] = calculate_d_spacing_std_from_two_theta_std(
        peak_analysis_df["ka1_two_theta_deg"].to_numpy(dtype=float),
        peak_analysis_df["ka1_two_theta_deg_std"].to_numpy(dtype=float),
    )
    return peak_analysis_df
