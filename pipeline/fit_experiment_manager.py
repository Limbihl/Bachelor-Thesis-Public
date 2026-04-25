from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from pipeline import core_pipeline_manager, project_run_config
from fit_logic.peak_fitting_engine import FitQualityConfig, ScanFitPreset


@dataclass(frozen=True)
class FitVariantDefinition:
    variant_id: str
    fit_preset: ScanFitPreset
    description: str = ""
    run_label: str | None = None


@dataclass(frozen=True)
class ExperimentVariantSummary:
    variant_id: str
    description: str
    run_label: str
    run_stem: str
    state_file: str
    output_csv: str
    scan_fit_preset: dict[str, object]
    target_scan_count: int
    processed_scan_count: int
    missing_result_count: int
    successful_fit_count: int
    failed_fit_count: int
    flagged_or_review_count: int
    mean_relative_rmse: float | None
    median_relative_rmse: float | None


@dataclass(frozen=True)
class ExperimentManifest:
    experiment_id: str
    baseline_variant_id: str | None
    created_at: str
    updated_at: str
    series_id: str
    peak_label: str
    data_folder_path: str
    input_mode: str
    master_files: list[str]
    raw_file_glob: str
    target_scan_ids: list[str]
    variants: list[ExperimentVariantSummary]
    version: str = "fit-experiment-v2"


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.fmean(values)


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def _save_manifest(manifest: ExperimentManifest, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(asdict(manifest), indent=2), encoding="utf-8")


def load_experiment_manifest(path: str | Path) -> ExperimentManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    version = data.get("version", "")
    if version != "fit-experiment-v2":
        raise ValueError(
            f"Unsupported experiment manifest version '{version or 'unknown'}'. "
            "The scan-fit-preset refactor removed backward compatibility. "
            "Please rerun the experiment or remove the old manifest."
        )
    variant_summaries = []
    for variant_data in data["variants"]:
        variant_summaries.append(ExperimentVariantSummary(**variant_data))
    return ExperimentManifest(
        experiment_id=data["experiment_id"],
        baseline_variant_id=data.get("baseline_variant_id"),
        created_at=data["created_at"],
        updated_at=data["updated_at"],
        series_id=data["series_id"],
        peak_label=data["peak_label"],
        data_folder_path=data["data_folder_path"],
        input_mode=data["input_mode"],
        master_files=list(data["master_files"]),
        raw_file_glob=data["raw_file_glob"],
        target_scan_ids=list(data["target_scan_ids"]),
        variants=variant_summaries,
        version=version,
    )


def _resolve_target_scan_ids(
    scan_references: list[core_pipeline_manager.ScanReference],
    target_scan_ids: list[str] | None,
) -> list[str]:
    available_scan_ids = {scan_reference.scan_id for scan_reference in scan_references}
    if target_scan_ids is None:
        return [scan_reference.scan_id for scan_reference in scan_references]

    resolved_target_scan_ids: list[str] = []
    seen_scan_ids: set[str] = set()
    for scan_id in target_scan_ids:
        if scan_id not in available_scan_ids:
            raise KeyError(f"Unknown target_scan_id: {scan_id}")
        if scan_id in seen_scan_ids:
            continue
        seen_scan_ids.add(scan_id)
        resolved_target_scan_ids.append(scan_id)

    if not resolved_target_scan_ids:
        raise ValueError("No target_scan_ids configured for the experiment.")
    return resolved_target_scan_ids


def _build_variant_summary(
    variant: FitVariantDefinition,
    run_artifacts: project_run_config.PeakPositionRunArtifacts,
    state: core_pipeline_manager.RunState,
    target_scan_ids: list[str],
) -> ExperimentVariantSummary:
    relative_rmses: list[float] = []
    processed_scan_count = 0
    successful_fit_count = 0
    failed_fit_count = 0
    flagged_or_review_count = 0

    for scan_id in target_scan_ids:
        record = state.results.get(scan_id)
        if record is None:
            continue

        processed_scan_count += 1
        fit_summary = record.fit_result
        if fit_summary.success:
            successful_fit_count += 1
        else:
            failed_fit_count += 1

        if fit_summary.review_required or fit_summary.quality_flags:
            flagged_or_review_count += 1

        if fit_summary.relative_rmse is not None:
            relative_rmses.append(fit_summary.relative_rmse)

    return ExperimentVariantSummary(
        variant_id=variant.variant_id,
        description=variant.description,
        run_label=run_artifacts.run_label,
        run_stem=run_artifacts.run_stem,
        state_file=str(run_artifacts.state_file),
        output_csv=str(run_artifacts.output_csv),
        scan_fit_preset=asdict(variant.fit_preset),
        target_scan_count=len(target_scan_ids),
        processed_scan_count=processed_scan_count,
        missing_result_count=len(target_scan_ids) - processed_scan_count,
        successful_fit_count=successful_fit_count,
        failed_fit_count=failed_fit_count,
        flagged_or_review_count=flagged_or_review_count,
        mean_relative_rmse=_mean_or_none(relative_rmses),
        median_relative_rmse=_median_or_none(relative_rmses),
    )


def run_fit_experiment(
    project_config: project_run_config.XrdMeasurementSeriesConfig,
    experiment_id: str,
    variants: list[FitVariantDefinition],
    fit_quality_config: FitQualityConfig,
    target_scan_ids: list[str] | None = None,
    baseline_variant_id: str | None = None,
    experiment_output_dir: str | Path | None = None,
    resume: bool = True,
    skip_existing_results: bool = True,
    export_results: bool = True,
) -> tuple[ExperimentManifest, Path]:
    if not variants:
        raise ValueError("Please configure at least one fit variant.")

    variant_ids = [variant.variant_id for variant in variants]
    if len(variant_ids) != len(set(variant_ids)):
        raise ValueError("variant_id values must be unique.")

    resolved_baseline_variant_id = baseline_variant_id or variants[0].variant_id
    if resolved_baseline_variant_id not in set(variant_ids):
        raise ValueError("baseline_variant_id must reference one of the configured variants.")

    experiment_dir = (
        project_config.output_dir_path() / "experiments" / project_run_config.slug(experiment_id)
        if experiment_output_dir is None
        else Path(experiment_output_dir)
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = experiment_dir / f"{project_run_config.slug(experiment_id)}__manifest.json"

    created_at = core_pipeline_manager.utc_now_iso()
    if manifest_path.exists():
        created_at = load_experiment_manifest(manifest_path).created_at

    scan_references = project_config.load_scan_references()
    resolved_target_scan_ids = _resolve_target_scan_ids(scan_references, target_scan_ids)

    variant_summaries: list[ExperimentVariantSummary] = []
    resolved_run_labels: set[str] = set()
    for variant in variants:
        run_label = variant.run_label or f"{experiment_id}__{variant.variant_id}"
        if run_label in resolved_run_labels:
            raise ValueError(f"Duplicate run_label detected after resolution: {run_label}")
        resolved_run_labels.add(run_label)

        run_artifacts = project_config.build_run_artifacts(run_label, output_dir=experiment_dir)
        state = core_pipeline_manager.run_peak_position_analysis(
            data_folder_path=project_config.data_folder_path,
            run_stem=run_artifacts.run_stem,
            dat_filenames=list(project_config.master_files),
            input_mode=project_config.input_mode,
            raw_file_glob=project_config.raw_file_glob,
            state_file=run_artifacts.state_file,
            resume=resume,
            fit_quality_config=fit_quality_config,
            default_fit_preset=variant.fit_preset,
            skip_existing_results=skip_existing_results,
            target_scan_ids=resolved_target_scan_ids,
            clear_results_outside_target_scan_ids=True,
        )

        if export_results:
            core_pipeline_manager.export_peak_positions_csv(
                state=state,
                output_path=run_artifacts.output_csv,
                series_id=project_config.series_id,
                peak_label=project_config.peak_label,
            )

        variant_summaries.append(
            _build_variant_summary(
                variant=variant,
                run_artifacts=run_artifacts,
                state=state,
                target_scan_ids=resolved_target_scan_ids,
            )
        )

        manifest = ExperimentManifest(
            experiment_id=experiment_id,
            baseline_variant_id=resolved_baseline_variant_id,
            created_at=created_at,
            updated_at=core_pipeline_manager.utc_now_iso(),
            series_id=project_config.series_id,
            peak_label=project_config.peak_label,
            data_folder_path=project_config.data_folder_path,
            input_mode=project_config.input_mode,
            master_files=list(project_config.master_files),
            raw_file_glob=project_config.raw_file_glob,
            target_scan_ids=resolved_target_scan_ids,
            variants=variant_summaries,
        )
        _save_manifest(manifest, manifest_path)

    return manifest, manifest_path


def print_experiment_summary(
    manifest: ExperimentManifest,
    manifest_path: str | Path,
) -> None:
    print(f"Experiment ID: {manifest.experiment_id}")
    print(f"Manifest: {manifest_path}")
    print(f"Variants: {len(manifest.variants)}")
    print(f"Target scans: {len(manifest.target_scan_ids)}")

    for variant in manifest.variants:
        print()
        print(f"Variant: {variant.variant_id}")
        print(f"  Run stem: {variant.run_stem}")
        print(f"  State file: {variant.state_file}")
        print(f"  Successful fits: {variant.successful_fit_count}/{variant.target_scan_count}")
        print(f"  Failed fits: {variant.failed_fit_count}")
        print(f"  Missing results: {variant.missing_result_count}")
        print(f"  Flagged or review: {variant.flagged_or_review_count}")
        print(f"  Mean relRMSE: {'n/a' if variant.mean_relative_rmse is None else f'{variant.mean_relative_rmse:.5f}'}")
        print(f"  Median relRMSE: {'n/a' if variant.median_relative_rmse is None else f'{variant.median_relative_rmse:.5f}'}")
