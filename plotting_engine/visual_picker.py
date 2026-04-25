from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

from fit_logic import peak_fitting_engine
from fit_logic.peak_fitting_engine import (
    FitParameterPatch,
    FitQualityConfig,
    PeakFitResult,
    PeakParameterPatchSet,
    ScanFitDefinition,
    ScanFitPreset,
)
from plotting_engine import plot_visualization_engine

PickerMode = Literal["view", "roi", "center", "fwhm", "background"]


@dataclass
class VisualPickerState:
    csv_file_path: str
    scan_two_theta_deg: np.ndarray
    scan_intensity_counts: np.ndarray
    plot_title: str
    initial_definition: ScanFitDefinition
    initial_result: PeakFitResult
    quality_config: FitQualityConfig
    current_definition: ScanFitDefinition
    current_result: PeakFitResult
    picked_roi: tuple[float, float] | None = None
    picked_center_x: float | None = None
    selected_fwhm_x_positions: tuple[float, float] | None = None
    picked_background_points: tuple[tuple[float, float], tuple[float, float]] | None = None
    pending_clicks: list[tuple[float, float]] | None = None
    active_mode: PickerMode = "view"
    status_message: str = "Ready"
    accepted: bool = False
    cancelled: bool = False
    button_widgets: dict[str, Button] | None = None
    callback_ids: tuple[int, ...] = ()


def _build_initial_picker_state(
    csv_file_path: str,
    quality_config: FitQualityConfig,
    initial_definition: ScanFitDefinition | None = None,
    initial_preset: ScanFitPreset | None = None,
    plot_title: str | None = None,
) -> VisualPickerState:
    scan_two_theta_deg, scan_intensity_counts = peak_fitting_engine.load_scan_csv(csv_file_path)
    if initial_definition is not None:
        resolved_initial_definition = initial_definition
        resolved_initial_result = peak_fitting_engine.fit_peak_file_with_definition(
            csv_file_path,
            definition=resolved_initial_definition,
            quality_config=quality_config,
        )
    else:
        resolved_initial_definition, resolved_initial_result = peak_fitting_engine.fit_peak_file_with_preset(
            csv_file_path,
            preset=initial_preset or ScanFitPreset(),
            quality_config=quality_config,
        )
    return VisualPickerState(
        csv_file_path=csv_file_path,
        scan_two_theta_deg=scan_two_theta_deg,
        scan_intensity_counts=scan_intensity_counts,
        plot_title=plot_title or Path(csv_file_path).name,
        initial_definition=resolved_initial_definition,
        initial_result=resolved_initial_result,
        quality_config=quality_config,
        current_definition=resolved_initial_definition,
        current_result=resolved_initial_result,
        pending_clicks=[],
    )


def _set_status_message(state: VisualPickerState, text: str) -> None:
    state.status_message = text


def _reset_pending_clicks(state: VisualPickerState) -> None:
    state.pending_clicks = []


def _format_picker_mode_label(mode: PickerMode) -> str:
    labels = {
        "view": "view",
        "roi": "ROI",
        "center": "peak guess",
        "fwhm": "FWHM",
        "background": "background",
    }
    return labels.get(mode, mode)


def _apply_roi_override(state: VisualPickerState, roi_bounds_deg: tuple[float, float]) -> None:
    state.picked_roi = roi_bounds_deg
    state.current_definition = peak_fitting_engine.patch_scan_fit_definition(
        state.current_definition,
        roi_bounds_deg=roi_bounds_deg,
        roi_source="manual_override",
    )
    _set_status_message(state, f"ROI set to {roi_bounds_deg}. Press Refit.")


def _apply_center_guess_override(state: VisualPickerState, center_two_theta_deg: float) -> None:
    state.picked_center_x = center_two_theta_deg
    state.current_definition = peak_fitting_engine.patch_scan_fit_definition(
        state.current_definition,
        parameter_updates=PeakParameterPatchSet(
            center_two_theta_deg=FitParameterPatch(value=center_two_theta_deg),
        ),
    )
    _set_status_message(state, f"2Theta_Ka1 guess set to {center_two_theta_deg:.4f}. Press Refit.")


def _apply_fwhm_guess_override(state: VisualPickerState, x1: float, x2: float) -> None:
    fwhm_deg = abs(x2 - x1)
    center_two_theta_deg = 0.5 * (x1 + x2)
    state.selected_fwhm_x_positions = (x1, x2)
    state.current_definition = peak_fitting_engine.patch_scan_fit_definition(
        state.current_definition,
        parameter_updates=PeakParameterPatchSet(
            fwhm_deg=FitParameterPatch(value=fwhm_deg),
            center_two_theta_deg=FitParameterPatch(value=center_two_theta_deg),
        ),
    )
    _set_status_message(
        state,
        f"FWHM guess {fwhm_deg:.4f} (2Theta_Ka1 {center_two_theta_deg:.4f}). Press Refit.",
    )


def _apply_background_guess_override(
    state: VisualPickerState,
    left_point: tuple[float, float],
    right_point: tuple[float, float],
) -> None:
    (x1, y1), (x2, y2) = left_point, right_point
    background_slope = (y2 - y1) / (x2 - x1) if x2 != x1 else 0.0
    background_at_x0 = y1 - background_slope * (x1 - state.current_definition.detector_header_two_theta_deg)
    state.picked_background_points = (left_point, right_point)
    state.current_definition = peak_fitting_engine.patch_scan_fit_definition(
        state.current_definition,
        parameter_updates=PeakParameterPatchSet(
            background_slope=FitParameterPatch(value=background_slope),
            background_at_x0=FitParameterPatch(value=background_at_x0),
        ),
    )
    _set_status_message(state, "Background guess set. Press Refit.")


def _set_picker_mode(state: VisualPickerState, mode: PickerMode) -> None:
    state.active_mode = mode
    _reset_pending_clicks(state)
    prompts = {
        "view": "View mode.",
        "roi": "ROI mode: click left and right boundaries.",
        "center": "Peak guess mode: click expected peak center.",
        "fwhm": "FWHM mode: click left and right half-max points.",
        "background": "Background mode: click two baseline points.",
    }
    _set_status_message(state, prompts.get(mode, ""))


def _handle_plot_click(state: VisualPickerState, event) -> None:
    if event.inaxes is None or state.cancelled or state.accepted:
        return
    if event.xdata is None or event.ydata is None:
        return

    click_x = float(event.xdata)
    click_y = float(event.ydata)
    if state.active_mode == "view":
        return

    pending_clicks = state.pending_clicks or []
    pending_clicks.append((click_x, click_y))

    if state.active_mode == "roi" and len(pending_clicks) >= 2:
        _apply_roi_override(state, tuple(sorted((pending_clicks[0][0], pending_clicks[1][0]))))
        _reset_pending_clicks(state)
    elif state.active_mode == "center":
        _apply_center_guess_override(state, click_x)
        _reset_pending_clicks(state)
    elif state.active_mode == "fwhm" and len(pending_clicks) >= 2:
        _apply_fwhm_guess_override(state, pending_clicks[0][0], pending_clicks[1][0])
        _reset_pending_clicks(state)
    elif state.active_mode == "background" and len(pending_clicks) >= 2:
        _apply_background_guess_override(state, pending_clicks[0], pending_clicks[1])
        _reset_pending_clicks(state)
    else:
        state.pending_clicks = pending_clicks
        _set_status_message(state, f"{_format_picker_mode_label(state.active_mode)}: waiting for next click.")


def _refit_current_scan(state: VisualPickerState) -> None:
    try:
        state.current_result = peak_fitting_engine.fit_peak_file_with_definition(
            state.csv_file_path,
            definition=state.current_definition,
            quality_config=state.quality_config,
        )
        _set_status_message(
            state,
            f"Refit done. RMSE={state.current_result.rmse:.4f}, "
            f"Flags={','.join(state.current_result.quality_flags) or 'none'}.",
        )
    except Exception as exc:  # noqa: BLE001
        _set_status_message(state, f"Refit failed: {exc}")


def _reset_to_initial_fit(state: VisualPickerState) -> None:
    state.current_definition = state.initial_definition
    state.current_result = state.initial_result
    state.picked_roi = None
    state.picked_center_x = None
    state.selected_fwhm_x_positions = None
    state.picked_background_points = None
    _reset_pending_clicks(state)
    _set_status_message(state, "Reset to initial fit.")


def _accept_current_result(state: VisualPickerState) -> None:
    state.accepted = True
    _set_status_message(state, "Accepted current result.")


def _cancel_picker(state: VisualPickerState) -> None:
    state.cancelled = True
    _set_status_message(state, "Cancelled.")


def _render_picker_view(state: VisualPickerState, ax_main, ax_residual, ax_status) -> None:
    ax_main.clear()
    ax_main.scatter(state.scan_two_theta_deg, state.scan_intensity_counts, s=8, color="black", alpha=0.35, label="full scan")

    ax_main.plot(
        state.initial_result.roi_two_theta_deg,
        state.initial_result.fitted_intensity_counts,
        color="gray",
        alpha=0.6,
        label="initial fit",
    )

    current_result = state.current_result
    current_definition = state.current_definition
    roi_bounds_deg = (
        current_definition.roi.min_two_theta_deg,
        current_definition.roi.max_two_theta_deg,
    )
    ax_main.axvspan(roi_bounds_deg[0], roi_bounds_deg[1], color="orange", alpha=0.08)
    ax_main.scatter(current_result.roi_two_theta_deg, current_result.roi_intensity_counts, s=10, color="black", alpha=0.85, label="ROI data")
    ax_main.plot(current_result.roi_two_theta_deg, current_result.fitted_intensity_counts, color="red", lw=2, label="current fit")
    ax_main.plot(current_result.roi_two_theta_deg, current_result.ka1_component_intensity_counts, color="green", ls="--", alpha=0.7, label="Kalpha1")
    ax_main.plot(current_result.roi_two_theta_deg, current_result.ka2_component_intensity_counts, color="blue", ls="--", alpha=0.7, label="Kalpha2")
    ax_main.axvline(current_result.center_two_theta_deg, color="red", ls=":", lw=1, alpha=0.8, label="fit 2Theta_Ka1")
    ax_main.axvline(
        current_definition.roi.reference_center_deg,
        color="purple",
        ls=":",
        lw=1,
        alpha=0.8,
        label=f"ROI ref ({peak_fitting_engine.format_roi_source_label(current_definition.roi.source)})",
    )
    ax_main.axvline(roi_bounds_deg[0], color="orange", ls="--", lw=1, alpha=0.8, label="ROI min")
    ax_main.axvline(roi_bounds_deg[1], color="orange", ls="--", lw=1, alpha=0.8, label="ROI max")

    if state.picked_center_x is not None:
        ax_main.axvline(state.picked_center_x, color="brown", ls="-.", lw=1, alpha=0.9, label="manual 2Theta_Ka1 guess")

    if state.selected_fwhm_x_positions is not None:
        x1, x2 = state.selected_fwhm_x_positions
        ax_main.axvline(x1, color="teal", ls="-.", lw=1, alpha=0.8, label="FWHM left")
        ax_main.axvline(x2, color="teal", ls="-.", lw=1, alpha=0.8, label="FWHM right")

    if state.picked_background_points is not None:
        (bx1, by1), (bx2, by2) = state.picked_background_points
        ax_main.scatter([bx1, bx2], [by1, by2], color="magenta", s=30, label="background pts")
        if bx2 != bx1:
            background_slope = (by2 - by1) / (bx2 - bx1)
            background_at_x0 = by1 - background_slope * (bx1 - current_definition.detector_header_two_theta_deg)
            x_span = np.array([min(state.scan_two_theta_deg), max(state.scan_two_theta_deg)])
            ax_main.plot(
                x_span,
                background_slope * (x_span - current_definition.detector_header_two_theta_deg) + background_at_x0,
                color="magenta",
                ls=":",
                lw=1,
                alpha=0.8,
                label="background line",
            )

    ax_main.legend(loc="best", fontsize=8)
    ax_main.set_xlabel("2Theta [deg]")
    ax_main.set_ylabel("Intensity [counts]")
    ax_main.set_title(state.plot_title)
    ax_main.grid(True, alpha=0.3)
    ax_main.set_xlim(float(np.min(state.scan_two_theta_deg)), float(np.max(state.scan_two_theta_deg)))

    ax_residual.clear()
    plot_visualization_engine.plot_residual_axis(
        ax_residual,
        current_definition,
        current_result,
        show_xlabel=True,
        x_padding_deg=0.0,
    )
    ax_residual.set_title("Residual vs 2Theta (ROI)")

    residual_mean = float(np.mean(current_result.residuals)) if current_result.residuals.size else 0.0
    residual_std = float(np.std(current_result.residuals)) if current_result.residuals.size else 0.0

    ax_status.clear()
    status_lines = [
        f"Mode: {_format_picker_mode_label(state.active_mode)}",
        f"Status: {state.status_message}",
        (
            f"RMSE={current_result.rmse:.4f} "
            f"relRMSE={current_result.relative_rmse:.3f} "
            f"Flags={','.join(current_result.quality_flags) or 'none'}"
        ),
        f"Residual mean={residual_mean:.4f}, std={residual_std:.4f}",
    ]
    ax_status.text(0.01, 0.9, "\n".join(status_lines), va="top", ha="left")
    ax_status.axis("off")
    ax_main.figure.canvas.draw_idle()


def _bind_picker_controls(fig, state: VisualPickerState, redraw: Callable[[], None], ax_main):
    buttons: dict[str, Button] = {}
    button_actions: list[tuple[str, str, Callable[[], None], bool]] = [
        ("ROI", "roi", lambda: _set_picker_mode(state, "roi"), False),
        ("2Theta_Ka1", "center", lambda: _set_picker_mode(state, "center"), False),
        ("FWHM", "fwhm", lambda: _set_picker_mode(state, "fwhm"), False),
        ("Bg", "background", lambda: _set_picker_mode(state, "background"), False),
        ("Refit", "refit", lambda: _refit_current_scan(state), False),
        ("Reset", "reset", lambda: _reset_to_initial_fit(state), False),
        ("Accept", "accept", lambda: (_accept_current_result(state), plt.close(fig)), True),
        ("Cancel", "cancel", lambda: (_cancel_picker(state), plt.close(fig)), True),
    ]

    for button_index, (label, key, action, closes_figure) in enumerate(button_actions):
        button_axis = fig.add_axes([0.01 + button_index * 0.09, 0.01, 0.08, 0.04])
        button = Button(button_axis, label)

        def _handle_button(_, current_action=action, should_close=closes_figure):
            current_action()
            if not should_close:
                redraw()

        button.on_clicked(_handle_button)
        buttons[key] = button

    def _on_click(event):
        if event.inaxes is not ax_main:
            return
        _handle_plot_click(state, event)
        redraw()

    def _on_key(event):
        if state.cancelled or state.accepted:
            return
        key = (event.key or "").lower()
        key_actions: dict[str, Callable[[], None]] = {
            "v": lambda: _set_picker_mode(state, "view"),
            "r": lambda: _set_picker_mode(state, "roi"),
            "c": lambda: _set_picker_mode(state, "center"),
            "f": lambda: _set_picker_mode(state, "fwhm"),
            "b": lambda: _set_picker_mode(state, "background"),
            "enter": lambda: _refit_current_scan(state),
            "a": lambda: (_accept_current_result(state), plt.close(fig)),
            "escape": lambda: (_cancel_picker(state), plt.close(fig)),
            "x": lambda: _reset_to_initial_fit(state),
        }
        action = key_actions.get(key)
        if action is None:
            return
        action()
        redraw()

    click_callback_id = fig.canvas.mpl_connect("button_press_event", _on_click)
    key_callback_id = fig.canvas.mpl_connect("key_press_event", _on_key)
    return buttons, (click_callback_id, key_callback_id)


def run_visual_picker(
    csv_file_path: str,
    quality_config: FitQualityConfig | None = None,
    initial_definition: ScanFitDefinition | None = None,
    initial_preset: ScanFitPreset | None = None,
    plot_title: str | None = None,
) -> VisualPickerState:
    quality_config = quality_config or FitQualityConfig()
    state = _build_initial_picker_state(
        csv_file_path,
        quality_config=quality_config,
        initial_definition=initial_definition,
        initial_preset=initial_preset,
        plot_title=plot_title,
    )

    fig, (ax_main, ax_residual, ax_status) = plt.subplots(
        3,
        1,
        gridspec_kw={"height_ratios": [4, 1.3, 1]},
        figsize=(10, 8.5),
    )
    plt.subplots_adjust(bottom=0.1, hspace=0.3)
    try:
        fig.canvas.manager.set_window_title(state.plot_title)
    except Exception:  # noqa: BLE001
        pass

    def redraw() -> None:
        _render_picker_view(state, ax_main, ax_residual, ax_status)

    button_widgets, callback_ids = _bind_picker_controls(fig, state, redraw, ax_main)
    state.button_widgets = button_widgets
    state.callback_ids = callback_ids
    redraw()
    plt.show(block=True)
    return state


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive visual picker for single XRD scan.")
    parser.add_argument("csv_file", help="Path to the converted CSV scan.")
    parser.add_argument("--relative-rmse-threshold", type=float, default=0.15)
    parser.add_argument("--absolute-rmse-threshold", type=float)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    quality_config = FitQualityConfig(
        relative_rmse_threshold=args.relative_rmse_threshold,
        absolute_rmse_threshold=args.absolute_rmse_threshold,
    )
    state = run_visual_picker(args.csv_file, quality_config=quality_config)
    print(f"Accepted: {state.accepted}")
    if state.accepted and state.current_result is not None:
        result = state.current_result
        print(f"Final 2Theta_Ka1: {result.center_two_theta_deg:.6f}")
        print(f"Final FWHM: {result.fwhm_deg:.6f}")
        print(f"RMSE: {result.rmse:.6f}")
        print(f"Flags: {', '.join(result.quality_flags) or 'none'}")


if __name__ == "__main__":
    main()
