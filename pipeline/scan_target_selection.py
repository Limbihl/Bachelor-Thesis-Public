from __future__ import annotations

from pipeline import core_pipeline_manager


def angle_matches_any_target(
    angle_deg: float,
    target_angles_deg: list[float],
    angle_tolerance_deg: float = 1e-3,
) -> bool:
    return any(abs(angle_deg - target_angle_deg) <= angle_tolerance_deg for target_angle_deg in target_angles_deg)


def _find_scan_reference_in_collection(
    scan_references: list[core_pipeline_manager.ScanReference],
    phi_deg: float,
    psi_deg: float,
    angle_tolerance_deg: float,
) -> core_pipeline_manager.ScanReference:
    matches = [
        scan_reference
        for scan_reference in scan_references
        if abs(scan_reference.phi_deg - phi_deg) <= angle_tolerance_deg
        and abs(scan_reference.psi_deg - psi_deg) <= angle_tolerance_deg
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous scan lookup for phi={phi_deg}, psi={psi_deg} with tolerance {angle_tolerance_deg}."
        )
    raise KeyError(f"No scan found for phi={phi_deg}, psi={psi_deg}.")


def select_scan_references_by_scope(
    scan_references: list[core_pipeline_manager.ScanReference],
    target_scope: str,
    selected_angle_targets: list[tuple[float, float]] | None = None,
    filter_phi_values: list[float] | None = None,
    filter_psi_values: list[float] | None = None,
    filter_psi_range_deg: tuple[float, float] | None = None,
    angle_tolerance_deg: float = 1e-3,
) -> list[core_pipeline_manager.ScanReference]:
    sorted_scan_references = sorted(scan_references, key=lambda ref: (ref.phi_deg, ref.psi_deg))
    if target_scope == "all":
        return sorted_scan_references

    if target_scope == "selected":
        return [
            _find_scan_reference_in_collection(
                sorted_scan_references,
                phi_deg=phi_deg,
                psi_deg=psi_deg,
                angle_tolerance_deg=angle_tolerance_deg,
            )
            for phi_deg, psi_deg in selected_angle_targets or []
        ]

    if target_scope != "filtered":
        raise ValueError("Target scope must be 'all', 'selected', or 'filtered'.")

    filtered_targets: list[core_pipeline_manager.ScanReference] = []
    psi_bounds_deg = None if filter_psi_range_deg is None else tuple(sorted(filter_psi_range_deg))
    for scan_reference in sorted_scan_references:
        if filter_phi_values and not angle_matches_any_target(
            scan_reference.phi_deg,
            filter_phi_values,
            angle_tolerance_deg=angle_tolerance_deg,
        ):
            continue
        if filter_psi_values and not angle_matches_any_target(
            scan_reference.psi_deg,
            filter_psi_values,
            angle_tolerance_deg=angle_tolerance_deg,
        ):
            continue
        if psi_bounds_deg is not None and not (psi_bounds_deg[0] <= scan_reference.psi_deg <= psi_bounds_deg[1]):
            continue
        filtered_targets.append(scan_reference)
    return filtered_targets


def select_scan_targets_by_scope(
    state: core_pipeline_manager.RunState,
    target_scope: str,
    selected_angle_targets: list[tuple[float, float]] | None = None,
    filter_phi_values: list[float] | None = None,
    filter_psi_values: list[float] | None = None,
    filter_psi_range_deg: tuple[float, float] | None = None,
    angle_tolerance_deg: float = 1e-3,
) -> list[core_pipeline_manager.ScanReference]:
    return select_scan_references_by_scope(
        scan_references=core_pipeline_manager.sorted_scan_references(state),
        target_scope=target_scope,
        selected_angle_targets=selected_angle_targets,
        filter_phi_values=filter_phi_values,
        filter_psi_values=filter_psi_values,
        filter_psi_range_deg=filter_psi_range_deg,
        angle_tolerance_deg=angle_tolerance_deg,
    )


def select_scan_targets_by_status(
    state: core_pipeline_manager.RunState,
    target_statuses: set[str],
) -> list[core_pipeline_manager.ScanReference]:
    targets: list[core_pipeline_manager.ScanReference] = []
    for scan_reference in core_pipeline_manager.sorted_scan_references(state):
        existing_record = state.results.get(scan_reference.scan_id)
        if existing_record is None:
            continue
        if existing_record.fit_status in target_statuses:
            targets.append(scan_reference)
    return targets
