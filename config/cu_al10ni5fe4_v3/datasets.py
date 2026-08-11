from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEASUREMENT_ROOT = Path(
    os.environ.get(
        "XRD_MEASUREMENT_ROOT",
        str(PROJECT_ROOT / "data" / "CuAl10Ni5Fe4" / "Messung_V3"),
    )
).expanduser()

ANALYSIS_ROOT = MEASUREMENT_ROOT / "analysis_results"
PEAK_ANALYSIS_ROOT = ANALYSIS_ROOT / "peak_positions"
STRESS_ANALYSIS_ROOT = ANALYSIS_ROOT / "stress"


@dataclass(frozen=True)
class MeasurementDataset:
    dataset_id: str
    display_name: str
    y_mm: float
    data_folder: Path
    is_phi_oscillated: bool
    notes: str = ""


DATASETS: dict[str, MeasurementDataset] = {
    "y_m1_static": MeasurementDataset(
        dataset_id="y_m1_static",
        display_name="y=-1 mm, static phi",
        y_mm=-1.0,
        data_folder=MEASUREMENT_ROOT / "y_m1_static",
        is_phi_oscillated=False,
    ),
    "y_p1_static": MeasurementDataset(
        dataset_id="y_p1_static",
        display_name="y=+1 mm, static phi",
        y_mm=1.0,
        data_folder=MEASUREMENT_ROOT / "y_p1_static",
        is_phi_oscillated=False,
    ),
    "y_p3_static": MeasurementDataset(
        dataset_id="y_p3_static",
        display_name="y=+3 mm, static phi",
        y_mm=3.0,
        data_folder=MEASUREMENT_ROOT / "y_p3_static",
        is_phi_oscillated=False,
    ),
    "y_p5_static": MeasurementDataset(
        dataset_id="y_p5_static",
        display_name="y=+5 mm, static phi",
        y_mm=5.0,
        data_folder=MEASUREMENT_ROOT / "y_p5_static",
        is_phi_oscillated=False,
        notes="This folder currently contains fewer RAW scans than the other static y positions.",
    ),
    "y_p7_static": MeasurementDataset(
        dataset_id="y_p7_static",
        display_name="y=+7 mm, static phi",
        y_mm=7.0,
        data_folder=MEASUREMENT_ROOT / "y_p7_static",
        is_phi_oscillated=False,
    ),
    "y_m1_phi_osc_xsum": MeasurementDataset(
        dataset_id="y_m1_phi_osc_xsum",
        display_name="y=-1 mm, phi oscillated, x-summed",
        y_mm=-1.0,
        data_folder=MEASUREMENT_ROOT / "phi_osc_xsum" / "y_m1_phi_osc_xsum",
        is_phi_oscillated=True,
    ),
    "y_p1_phi_osc_xsum": MeasurementDataset(
        dataset_id="y_p1_phi_osc_xsum",
        display_name="y=+1 mm, phi oscillated, x-summed",
        y_mm=1.0,
        data_folder=MEASUREMENT_ROOT / "phi_osc_xsum" / "y_p1_phi_osc_xsum",
        is_phi_oscillated=True,
    ),
}


def get_dataset(dataset_id: str) -> MeasurementDataset:
    try:
        return DATASETS[dataset_id]
    except KeyError as exc:
        available = ", ".join(sorted(DATASETS))
        raise KeyError(f"Unknown dataset_id {dataset_id!r}. Available: {available}") from exc
