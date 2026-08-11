"""Diagnostic plots for residual-stress fit results."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def plot_direct_phi_stresses(phi_stress_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    ax.errorbar(
        phi_stress_df["phi_deg"].to_numpy(dtype=float),
        phi_stress_df["sigma_phi_MPa"].to_numpy(dtype=float),
        yerr=phi_stress_df["sigma_phi_std_MPa"].to_numpy(dtype=float),
        fmt="o",
        capsize=4,
    )
    ax.axhline(0.0, color="black", linewidth=1, alpha=0.7)
    ax.set_xlabel(r"$\phi$ [deg]")
    ax.set_ylabel(r"direct $\sigma_\phi$ [MPa]")
    ax.set_title(r"Direct per-$\phi$ stress estimate")
    ax.grid(True, alpha=0.3)
    return fig


def plot_d_space_stress_values(result: dict[str, object], use_chi_scaled: bool = True):
    std_key = "sigma_std_MPa_chi_scaled" if use_chi_scaled else "sigma_std_MPa"
    principal_std_key = (
        "principal_stress_std_MPa_chi_scaled"
        if use_chi_scaled
        else "principal_stress_std_MPa"
    )
    uncertainty_label = r"$\chi^2_\mathrm{red}$-scaled" if use_chi_scaled else "unscaled"

    variants = [
        ("fixed_offset", "fixed-offset", -0.08, "o"),
        ("free_phi_offsets", "free-phi-offset", 0.08, "s"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), constrained_layout=True)

    component_labels = [r"$\sigma_{11}$", r"$\sigma_{22}$", r"$\sigma_{12}$"]
    component_x = np.arange(len(component_labels), dtype=float)
    principal_labels = [r"$\sigma_1$", r"$\sigma_2$"]
    principal_x = np.arange(len(principal_labels), dtype=float)

    for variant_key, label, x_offset, marker in variants:
        variant = result[variant_key]
        sigma = np.asarray(variant["sigma_MPa"], dtype=float)
        sigma_values = np.array([sigma[0, 0], sigma[1, 1], sigma[0, 1]], dtype=float)
        sigma_std = np.asarray(variant[std_key], dtype=float)

        axes[0].errorbar(
            component_x + x_offset,
            sigma_values,
            yerr=sigma_std,
            fmt=marker,
            capsize=4,
            label=label,
        )

        principal_values = np.asarray(variant["principal_stress_MPa"], dtype=float)
        principal_std = np.asarray(variant[principal_std_key], dtype=float)
        axes[1].errorbar(
            principal_x + x_offset,
            principal_values,
            yerr=principal_std,
            fmt=marker,
            capsize=4,
            label=label,
        )

    for ax in axes:
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.7)
        ax.set_ylabel("stress [MPa]")
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[0].set_xticks(component_x)
    axes[0].set_xticklabels(component_labels)
    axes[0].set_title("d-space fit stress tensor components")
    axes[1].set_xticks(principal_x)
    axes[1].set_xticklabels(principal_labels)
    axes[1].set_title("d-space fit principal stresses")
    fig.suptitle(f"d-space stress fit values with {uncertainty_label} uncertainties")
    return fig


def plot_d_spacing_model_fit_by_phi(peak_analysis_df: pd.DataFrame, result: dict[str, object]):
    measured_d = np.asarray(result["valid_d_spacing_angstrom"], dtype=float)
    measured_d_std = np.asarray(result["valid_d_spacing_std_angstrom"], dtype=float)
    sin2psi = np.asarray(result["valid_sin2psi"], dtype=float)
    phi_deg = np.asarray(result["valid_phi_deg"], dtype=float)
    fixed_d_fit = np.asarray(result["fixed_offset"]["d_fit_angstrom"], dtype=float)
    free_d_fit = np.asarray(result["free_phi_offsets"]["d_fit_angstrom"], dtype=float)

    phi_values = sorted(np.unique(phi_deg))
    n_cols = 3
    n_rows = int(np.ceil(len(phi_values) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    axes = axes.ravel()

    for ax, phi_value in zip(axes, phi_values):
        mask = np.isclose(phi_deg, phi_value)
        order = np.argsort(sin2psi[mask])
        x = sin2psi[mask][order]
        ax.errorbar(
            x,
            measured_d[mask][order],
            yerr=measured_d_std[mask][order],
            fmt="o",
            capsize=3,
            label="measured d",
        )
        ax.plot(x, fixed_d_fit[mask][order], "-", label="fixed-offset")
        ax.plot(x, free_d_fit[mask][order], "--", label="free-phi-offset")
        ax.set_title(f"phi = {phi_value:.0f} deg")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(phi_values) :]:
        ax.set_visible(False)
    for ax in axes[-n_cols:]:
        ax.set_xlabel(r"$\sin^2\psi$")
    for ax in axes[::n_cols]:
        ax.set_ylabel(r"$d_{\phi\psi}^{hkl}$ [$\AA$]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Measured d-spacing and d-space stress-fit model", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    return fig


def plot_measured_vs_model_d(result: dict[str, object]):
    measured_d = np.asarray(result["valid_d_spacing_angstrom"], dtype=float)
    measured_d_std = np.asarray(result["valid_d_spacing_std_angstrom"], dtype=float)
    phi_deg = np.asarray(result["valid_phi_deg"], dtype=float)
    fixed_d_fit = np.asarray(result["fixed_offset"]["d_fit_angstrom"], dtype=float)
    free_d_fit = np.asarray(result["free_phi_offsets"]["d_fit_angstrom"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    all_values = np.concatenate([measured_d, fixed_d_fit, free_d_fit])
    finite_values = all_values[np.isfinite(all_values)]
    value_min = float(np.min(finite_values))
    value_max = float(np.max(finite_values))
    padding = 0.04 * (value_max - value_min) if value_max > value_min else 1.0e-4
    axis_min = value_min - padding
    axis_max = value_max + padding

    for ax, model_d, title in [
        (axes[0], fixed_d_fit, "fixed-offset model"),
        (axes[1], free_d_fit, "free-phi-offset model"),
    ]:
        for phi_value in sorted(np.unique(phi_deg)):
            mask = np.isclose(phi_deg, phi_value)
            ax.errorbar(
                measured_d[mask],
                model_d[mask],
                xerr=measured_d_std[mask],
                fmt="o",
                capsize=2,
                label=f"phi = {phi_value:.0f} deg",
                alpha=0.85,
            )
        ax.plot([axis_min, axis_max], [axis_min, axis_max], "k--", linewidth=1, label="ideal")
        ax.set_title(title)
        ax.set_xlabel(r"measured $d_{\phi\psi}^{hkl}$ [$\AA$]")
        ax.grid(True, alpha=0.3)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)
    axes[0].set_ylabel(r"model $d_{\phi\psi}^{hkl}$ [$\AA$]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(4, len(labels)),
        bbox_to_anchor=(0.5, 0.91),
    )
    fig.suptitle("Measured vs modelled d-spacing", y=0.99)
    fig.subplots_adjust(top=0.70, bottom=0.13, wspace=0.25)
    return fig


def plot_normalized_residuals_by_phi(result: dict[str, object]):
    sin2psi = np.asarray(result["valid_sin2psi"], dtype=float)
    phi_deg = np.asarray(result["valid_phi_deg"], dtype=float)
    fixed_residual = np.asarray(result["fixed_offset"]["normalized_residual"], dtype=float)
    free_residual = np.asarray(result["free_phi_offsets"]["normalized_residual"], dtype=float)

    phi_values = sorted(np.unique(phi_deg))
    n_cols = 3
    n_rows = int(np.ceil(len(phi_values) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), squeeze=False)
    axes = axes.ravel()

    for ax, phi_value in zip(axes, phi_values):
        mask = np.isclose(phi_deg, phi_value)
        order = np.argsort(sin2psi[mask])
        x = sin2psi[mask][order]
        ax.axhline(0.0, linestyle="--", linewidth=1)
        ax.plot(x, fixed_residual[mask][order], "o-", label="fixed-offset")
        ax.plot(x, free_residual[mask][order], "s--", label="free-phi-offset")
        ax.set_title(f"phi = {phi_value:.0f} deg")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(phi_values) :]:
        ax.set_visible(False)
    for ax in axes[-n_cols:]:
        ax.set_xlabel(r"$\sin^2\psi$")
    for ax in axes[::n_cols]:
        ax.set_ylabel("normalized d residual")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Normalized d-spacing residuals", y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.88))
    return fig
