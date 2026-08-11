"""Global weighted d-space plane-stress fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.linalg


def fit_weighted_linear_model(x, y, y_std) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    y_std = np.asarray(y_std, dtype=float)

    design = np.column_stack([x, np.ones_like(x)])
    weighted_design = design / y_std[:, None]
    weighted_y = y / y_std
    solution, *_ = scipy.linalg.lstsq(weighted_design, weighted_y)
    slope, intercept = solution

    y_fit = design @ solution
    residual = y - y_fit
    dof = len(y) - design.shape[1]
    chi2_red = float(np.sum((residual / y_std) ** 2) / dof) if dof > 0 else np.nan

    covariance = np.linalg.pinv(weighted_design.T @ weighted_design)
    parameter_std = np.sqrt(np.clip(np.diag(covariance), 0.0, None))

    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "slope_std": float(parameter_std[0]),
        "intercept_std": float(parameter_std[1]),
        "chi2_red": chi2_red,
    }


def fit_direct_phi_stresses(
    peak_analysis_df: pd.DataFrame,
    half_s2_hkl: float,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    fit_rows = []
    for phi_deg, phi_group_df in peak_analysis_df.groupby("phi_deg"):
        phi_group_df = phi_group_df.sort_values("sin2psi")
        fit_result = fit_weighted_linear_model(
            x=phi_group_df["sin2psi"].to_numpy(dtype=float),
            y=phi_group_df["d_spacing_angstrom"].to_numpy(dtype=float),
            y_std=phi_group_df["d_spacing_std_angstrom"].to_numpy(dtype=float),
        )
        fit_rows.append(
            {
                "phi_deg": float(phi_deg),
                "n_points": int(len(phi_group_df)),
                "d_spacing_slope_angstrom": fit_result["slope"],
                "d_spacing_slope_std_angstrom": fit_result["slope_std"],
                "d_spacing_intercept_angstrom": fit_result["intercept"],
                "d_spacing_intercept_std_angstrom": fit_result["intercept_std"],
                "chi2_red": fit_result["chi2_red"],
            }
        )

    phi_fit_df = pd.DataFrame(fit_rows).sort_values("phi_deg").reset_index(drop=True)
    intercept = phi_fit_df["d_spacing_intercept_angstrom"].to_numpy(dtype=float)
    intercept_std = phi_fit_df["d_spacing_intercept_std_angstrom"].to_numpy(dtype=float)
    weights = 1.0 / intercept_std**2
    apparent_d0_angstrom = float(np.average(intercept, weights=weights))

    phi_stress_df = phi_fit_df.copy()
    phi_stress_df["apparent_d0_angstrom"] = apparent_d0_angstrom
    phi_stress_df["strain_slope"] = (
        phi_stress_df["d_spacing_slope_angstrom"] / apparent_d0_angstrom
    )
    phi_stress_df["strain_slope_std"] = (
        phi_stress_df["d_spacing_slope_std_angstrom"] / apparent_d0_angstrom
    )
    phi_stress_df["sigma_phi_MPa"] = phi_stress_df["strain_slope"] / half_s2_hkl
    phi_stress_df["sigma_phi_std_MPa"] = (
        phi_stress_df["strain_slope_std"] / abs(half_s2_hkl)
    )

    return phi_fit_df, phi_stress_df, apparent_d0_angstrom


def fixed_offset_jacobian(a, b11, b22, b12, s1_hkl, half_s2_hkl):
    h = float(half_s2_hkl)
    ratio = float(s1_hkl / half_s2_hkl)
    d0 = a - ratio * (b11 + b22)

    dd0_dp = np.array([1.0, -ratio, -ratio, 0.0], dtype=float)
    jacobian = np.zeros((4, 4), dtype=float)
    jacobian[0, :] = dd0_dp
    jacobian[1, :] = -b11 / (h * d0**2) * dd0_dp
    jacobian[1, 1] += 1.0 / (h * d0)
    jacobian[2, :] = -b22 / (h * d0**2) * dd0_dp
    jacobian[2, 2] += 1.0 / (h * d0)
    jacobian[3, :] = -b12 / (h * d0**2) * dd0_dp
    jacobian[3, 3] += 1.0 / (h * d0)
    return jacobian


def free_offset_jacobian(b11, b22, b12, phi_offsets, s1_hkl, half_s2_hkl):
    h = float(half_s2_hkl)
    ratio = float(s1_hkl / half_s2_hkl)
    phi_offsets = np.asarray(phi_offsets, dtype=float)
    n_offsets = len(phi_offsets)
    d0 = float(np.mean(phi_offsets) - ratio * (b11 + b22))

    n_params = 3 + n_offsets
    dd0_dp = np.zeros(n_params, dtype=float)
    dd0_dp[0] = -ratio
    dd0_dp[1] = -ratio
    dd0_dp[3:] = 1.0 / n_offsets

    jacobian = np.zeros((4, n_params), dtype=float)
    jacobian[0, :] = dd0_dp
    jacobian[1, :] = -b11 / (h * d0**2) * dd0_dp
    jacobian[1, 0] += 1.0 / (h * d0)
    jacobian[2, :] = -b22 / (h * d0**2) * dd0_dp
    jacobian[2, 1] += 1.0 / (h * d0)
    jacobian[3, :] = -b12 / (h * d0**2) * dd0_dp
    jacobian[3, 2] += 1.0 / (h * d0)
    return jacobian


def principal_stress_from_sigma_covariance(sigma_matrix, sigma_covariance):
    values, vectors = np.linalg.eigh(np.asarray(sigma_matrix, dtype=float))
    order = np.argsort(values)[::-1]
    values = values[order]
    vectors = vectors[:, order]

    principal_jacobian = np.vstack(
        [
            np.array([v[0] ** 2, v[1] ** 2, 2.0 * v[0] * v[1]], dtype=float)
            for v in vectors.T
        ]
    )
    covariance = principal_jacobian @ sigma_covariance @ principal_jacobian.T
    std = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    angles_deg = np.rad2deg(np.arctan2(vectors[1], vectors[0]))
    return values, std, angles_deg


def solve_plane_stress_tensor_from_d_spacing(
    peak_analysis_df: pd.DataFrame,
    s1_hkl: float,
    half_s2_hkl: float,
) -> dict[str, object]:
    phi_rad = peak_analysis_df["phi_rad"].to_numpy(dtype=float)
    sin2psi = peak_analysis_df["sin2psi"].to_numpy(dtype=float)
    d_spacing = peak_analysis_df["d_spacing_angstrom"].to_numpy(dtype=float)
    d_spacing_std = peak_analysis_df["d_spacing_std_angstrom"].to_numpy(dtype=float)

    valid = (
        np.isfinite(phi_rad)
        & np.isfinite(sin2psi)
        & np.isfinite(d_spacing)
        & np.isfinite(d_spacing_std)
        & (d_spacing_std > 0.0)
    )
    phi_rad = phi_rad[valid]
    sin2psi = sin2psi[valid]
    d_spacing = d_spacing[valid]
    d_spacing_std = d_spacing_std[valid]
    phi_deg = peak_analysis_df["phi_deg"].to_numpy(dtype=float)[valid]

    cos_phi = np.cos(phi_rad)
    sin_phi = np.sin(phi_rad)

    fixed_design = np.column_stack(
        [
            np.ones_like(d_spacing),
            cos_phi**2 * sin2psi,
            sin_phi**2 * sin2psi,
            np.sin(2.0 * phi_rad) * sin2psi,
        ]
    )
    fixed_weighted_design = fixed_design / d_spacing_std[:, None]
    fixed_solution, fixed_lstsq_residuals, fixed_rank, fixed_singular_values = scipy.linalg.lstsq(
        fixed_weighted_design,
        d_spacing / d_spacing_std,
    )
    a_fixed, b11_fixed, b22_fixed, b12_fixed = fixed_solution
    d0_fixed = float(a_fixed - (s1_hkl / half_s2_hkl) * (b11_fixed + b22_fixed))
    sigma_fixed_vector = np.array([b11_fixed, b22_fixed, b12_fixed]) / (
        d0_fixed * half_s2_hkl
    )
    sigma_fixed = np.array(
        [
            [float(sigma_fixed_vector[0]), float(sigma_fixed_vector[2])],
            [float(sigma_fixed_vector[2]), float(sigma_fixed_vector[1])],
        ],
        dtype=float,
    )
    d_fit_fixed = fixed_design @ fixed_solution
    d_residual_fixed = d_spacing - d_fit_fixed
    fixed_dof = len(d_spacing) - fixed_design.shape[1]
    fixed_chi2_red = (
        float(np.sum((d_residual_fixed / d_spacing_std) ** 2) / fixed_dof)
        if fixed_dof > 0
        else np.nan
    )
    p_fixed_cov = np.linalg.pinv(fixed_weighted_design.T @ fixed_weighted_design)
    p_fixed_cov_chi_scaled = p_fixed_cov * fixed_chi2_red
    q_fixed_jacobian = fixed_offset_jacobian(
        a_fixed,
        b11_fixed,
        b22_fixed,
        b12_fixed,
        s1_hkl,
        half_s2_hkl,
    )
    q_fixed_cov = q_fixed_jacobian @ p_fixed_cov @ q_fixed_jacobian.T
    q_fixed_cov_chi_scaled = q_fixed_jacobian @ p_fixed_cov_chi_scaled @ q_fixed_jacobian.T
    fixed_principal, fixed_principal_std, fixed_principal_angles = (
        principal_stress_from_sigma_covariance(sigma_fixed, q_fixed_cov[1:, 1:])
    )
    _, fixed_principal_std_chi, _ = principal_stress_from_sigma_covariance(
        sigma_fixed,
        q_fixed_cov_chi_scaled[1:, 1:],
    )

    phi_group_values, phi_group_index = np.unique(np.round(phi_rad, decimals=12), return_inverse=True)
    offset_matrix = np.zeros((len(d_spacing), len(phi_group_values)))
    offset_matrix[np.arange(len(d_spacing)), phi_group_index] = 1.0
    free_design = np.column_stack(
        [
            cos_phi**2 * sin2psi,
            sin_phi**2 * sin2psi,
            np.sin(2.0 * phi_rad) * sin2psi,
            offset_matrix,
        ]
    )
    free_weighted_design = free_design / d_spacing_std[:, None]
    free_solution, free_lstsq_residuals, free_rank, free_singular_values = scipy.linalg.lstsq(
        free_weighted_design,
        d_spacing / d_spacing_std,
    )
    b11_free, b22_free, b12_free = free_solution[:3]
    phi_offsets = free_solution[3:]
    d0_free = float(np.mean(phi_offsets) - (s1_hkl / half_s2_hkl) * (b11_free + b22_free))
    sigma_free_vector = np.array([b11_free, b22_free, b12_free]) / (d0_free * half_s2_hkl)
    sigma_free = np.array(
        [
            [float(sigma_free_vector[0]), float(sigma_free_vector[2])],
            [float(sigma_free_vector[2]), float(sigma_free_vector[1])],
        ],
        dtype=float,
    )
    d_fit_free = free_design @ free_solution
    d_residual_free = d_spacing - d_fit_free
    free_dof = len(d_spacing) - free_design.shape[1]
    free_chi2_red = (
        float(np.sum((d_residual_free / d_spacing_std) ** 2) / free_dof)
        if free_dof > 0
        else np.nan
    )
    p_free_cov = np.linalg.pinv(free_weighted_design.T @ free_weighted_design)
    p_free_cov_chi_scaled = p_free_cov * free_chi2_red
    q_free_jacobian = free_offset_jacobian(
        b11_free,
        b22_free,
        b12_free,
        phi_offsets,
        s1_hkl,
        half_s2_hkl,
    )
    q_free_cov = q_free_jacobian @ p_free_cov @ q_free_jacobian.T
    q_free_cov_chi_scaled = q_free_jacobian @ p_free_cov_chi_scaled @ q_free_jacobian.T
    free_principal, free_principal_std, free_principal_angles = (
        principal_stress_from_sigma_covariance(sigma_free, q_free_cov[1:, 1:])
    )
    _, free_principal_std_chi, _ = principal_stress_from_sigma_covariance(
        sigma_free,
        q_free_cov_chi_scaled[1:, 1:],
    )

    return {
        "fixed_offset": {
            "d0_angstrom": d0_fixed,
            "d0_std_angstrom": float(np.sqrt(max(q_fixed_cov[0, 0], 0.0))),
            "d0_std_angstrom_chi_scaled": float(np.sqrt(max(q_fixed_cov_chi_scaled[0, 0], 0.0))),
            "sigma_MPa": sigma_fixed,
            "sigma_std_MPa": np.sqrt(np.clip(np.diag(q_fixed_cov[1:, 1:]), 0.0, None)),
            "sigma_std_MPa_chi_scaled": np.sqrt(
                np.clip(np.diag(q_fixed_cov_chi_scaled[1:, 1:]), 0.0, None)
            ),
            "principal_stress_MPa": fixed_principal,
            "principal_stress_std_MPa": fixed_principal_std,
            "principal_stress_std_MPa_chi_scaled": fixed_principal_std_chi,
            "principal_angle_deg": fixed_principal_angles,
            "chi2_red": fixed_chi2_red,
            "d_fit_angstrom": d_fit_fixed,
            "d_residual_angstrom": d_residual_fixed,
            "normalized_residual": d_residual_fixed / d_spacing_std,
            "rank": int(fixed_rank),
            "singular_values": fixed_singular_values,
            "lstsq_residuals": fixed_lstsq_residuals,
            "linear_solution": fixed_solution,
        },
        "free_phi_offsets": {
            "d0_angstrom": d0_free,
            "d0_std_angstrom": float(np.sqrt(max(q_free_cov[0, 0], 0.0))),
            "d0_std_angstrom_chi_scaled": float(np.sqrt(max(q_free_cov_chi_scaled[0, 0], 0.0))),
            "sigma_MPa": sigma_free,
            "sigma_std_MPa": np.sqrt(np.clip(np.diag(q_free_cov[1:, 1:]), 0.0, None)),
            "sigma_std_MPa_chi_scaled": np.sqrt(
                np.clip(np.diag(q_free_cov_chi_scaled[1:, 1:]), 0.0, None)
            ),
            "principal_stress_MPa": free_principal,
            "principal_stress_std_MPa": free_principal_std,
            "principal_stress_std_MPa_chi_scaled": free_principal_std_chi,
            "principal_angle_deg": free_principal_angles,
            "chi2_red": free_chi2_red,
            "phi_d_offsets_by_deg": {
                str(float(np.rad2deg(phi_value))): float(offset_value)
                for phi_value, offset_value in zip(phi_group_values, phi_offsets)
            },
            "d_fit_angstrom": d_fit_free,
            "d_residual_angstrom": d_residual_free,
            "normalized_residual": d_residual_free / d_spacing_std,
            "rank": int(free_rank),
            "singular_values": free_singular_values,
            "lstsq_residuals": free_lstsq_residuals,
            "linear_solution": free_solution,
        },
        "valid_row_mask": valid,
        "valid_phi_deg": phi_deg,
        "valid_sin2psi": sin2psi,
        "valid_d_spacing_angstrom": d_spacing,
        "valid_d_spacing_std_angstrom": d_spacing_std,
    }


def build_stress_summary_rows(result: dict[str, object]) -> list[dict[str, object]]:
    rows = []
    for variant_key in ["fixed_offset", "free_phi_offsets"]:
        variant = result[variant_key]
        sigma = np.asarray(variant["sigma_MPa"], dtype=float)
        sigma_std = np.asarray(variant["sigma_std_MPa"], dtype=float)
        sigma_std_chi = np.asarray(variant["sigma_std_MPa_chi_scaled"], dtype=float)
        principal = np.asarray(variant["principal_stress_MPa"], dtype=float)
        principal_std = np.asarray(variant["principal_stress_std_MPa"], dtype=float)
        principal_std_chi = np.asarray(variant["principal_stress_std_MPa_chi_scaled"], dtype=float)
        principal_angles = np.asarray(variant["principal_angle_deg"], dtype=float)

        rows.append(
            {
                "fit_variant": variant_key,
                "quantity": "d0",
                "value": variant["d0_angstrom"],
                "std": variant["d0_std_angstrom"],
                "std_chi_scaled": variant["d0_std_angstrom_chi_scaled"],
                "unit": "angstrom",
                "chi2_red": variant["chi2_red"],
            }
        )
        for label, value, std, std_chi in [
            ("sigma11", sigma[0, 0], sigma_std[0], sigma_std_chi[0]),
            ("sigma22", sigma[1, 1], sigma_std[1], sigma_std_chi[1]),
            ("sigma12", sigma[0, 1], sigma_std[2], sigma_std_chi[2]),
            ("sigma1", principal[0], principal_std[0], principal_std_chi[0]),
            ("sigma2", principal[1], principal_std[1], principal_std_chi[1]),
        ]:
            rows.append(
                {
                    "fit_variant": variant_key,
                    "quantity": label,
                    "value": float(value),
                    "std": float(std),
                    "std_chi_scaled": float(std_chi),
                    "unit": "MPa",
                    "chi2_red": variant["chi2_red"],
                }
            )
        rows.append(
            {
                "fit_variant": variant_key,
                "quantity": "sigma1_angle",
                "value": float(principal_angles[0]),
                "std": np.nan,
                "std_chi_scaled": np.nan,
                "unit": "deg",
                "chi2_red": variant["chi2_red"],
            }
        )
    return rows


def attach_fit_columns(peak_analysis_df: pd.DataFrame, result: dict[str, object]) -> pd.DataFrame:
    output_df = peak_analysis_df.copy()
    valid = np.asarray(result["valid_row_mask"], dtype=bool)
    for variant_key in ["fixed_offset", "free_phi_offsets"]:
        prefix = "fixed" if variant_key == "fixed_offset" else "free"
        output_df[f"{prefix}_d_fit_angstrom"] = np.nan
        output_df[f"{prefix}_d_residual_angstrom"] = np.nan
        output_df[f"{prefix}_normalized_residual"] = np.nan
        output_df.loc[valid, f"{prefix}_d_fit_angstrom"] = result[variant_key]["d_fit_angstrom"]
        output_df.loc[valid, f"{prefix}_d_residual_angstrom"] = result[variant_key][
            "d_residual_angstrom"
        ]
        output_df.loc[valid, f"{prefix}_normalized_residual"] = result[variant_key][
            "normalized_residual"
        ]
    return output_df
