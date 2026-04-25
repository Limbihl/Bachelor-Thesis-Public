import os
from pathlib import Path

from data_io import read_raw_to_cvs


def _ensure_csv_exists(raw_file_path: str, csv_file_path: str, raw_filename: str) -> bool:
    if os.path.exists(csv_file_path):
        return True

    if not os.path.exists(raw_file_path):
        print(f"ERROR: Missing raw file {raw_filename}")
        return False

    print(f"Converting on the fly: {raw_filename} -> {os.path.basename(csv_file_path)}")
    conversion_success = read_raw_to_cvs.convert_raw_scan_to_csv(raw_file_path, csv_file_path)
    if not conversion_success:
        print(f"ERROR: Conversion failed for {raw_filename}")
        return False
    return True


def _merge_phi_block(scans_grouped_by_phi: dict, phi_deg: float, dat_file: str, psi_deg: float, csv_filename: str) -> None:
    existing_block = scans_grouped_by_phi.get(
        phi_deg,
        {"phi": phi_deg, "dat_file": dat_file, "psi": [], "csv_files": []},
    )
    existing_block["psi"].append(psi_deg)
    existing_block["csv_files"].append(csv_filename)

    sorted_existing_pairs = sorted(zip(existing_block["psi"], existing_block["csv_files"]), key=lambda item: item[0])
    scans_grouped_by_phi[phi_deg] = {
        "phi": phi_deg,
        "dat_file": dat_file if existing_block.get("dat_file", "") == "" else existing_block["dat_file"],
        "psi": [psi_value for psi_value, _ in sorted_existing_pairs],
        "csv_files": [csv_file for _, csv_file in sorted_existing_pairs],
    }


def load_and_prepare_frm2_scans(dat_filenames, data_folder_path):
    """
    Parse FRM2 .dat files, extract phi/psi scan references, and convert missing
    .raw scans to .csv on demand.

    Returns:
        dict: scan blocks grouped by phi value with psi angles and csv filenames.
    """
    scans_grouped_by_phi = {}

    for dat_filename in dat_filenames:
        dat_file_path = os.path.join(data_folder_path, dat_filename)

        if not os.path.exists(dat_file_path):
            print(f"WARNING: File not found - {dat_file_path}")
            continue

        phi_deg = None
        inside_scan_table = False
        pending_measurements: list[tuple[float, str]] = []

        with open(dat_file_path, "r", encoding="utf-8", errors="ignore") as dat_file_handle:
            for raw_line in dat_file_handle:
                line = raw_line.strip()

                if line.startswith("#") and "phis_value" in line:
                    parts = line.split(":")
                    if len(parts) == 2:
                        phi_deg = float(parts[1].strip().split()[0])

                if line.startswith("# chis") and "file1" in line:
                    inside_scan_table = True
                    continue

                if inside_scan_table and line.startswith("# deg"):
                    continue

                if inside_scan_table and not line.startswith("#") and line:
                    columns = line.split(";")
                    if len(columns) < 2:
                        continue

                    chi_deg = float(columns[0].strip())
                    psi_deg = 90.0 - chi_deg  # True psi offset: chi=90 aligns with the sample surface normal
                    raw_filename = columns[1].split()[-1].strip()
                    csv_filename = raw_filename.replace(".raw", ".csv")

                    raw_file_path = os.path.join(data_folder_path, raw_filename)
                    csv_file_path = os.path.join(data_folder_path, csv_filename)

                    if not _ensure_csv_exists(raw_file_path, csv_file_path, raw_filename):
                        continue
                    pending_measurements.append((psi_deg, csv_filename))

        if phi_deg is None:
            continue

        for psi_deg, csv_filename in pending_measurements:
            _merge_phi_block(scans_grouped_by_phi, phi_deg, dat_filename, psi_deg, csv_filename)

    return scans_grouped_by_phi


def load_and_prepare_frm2_scans_from_raw_folder(data_folder_path: str, raw_file_glob: str = "*.raw"):
    """
    Parse FRM2 .raw files directly, extract phi/psi from header, and convert
    missing scans to .csv on demand.

    Returns:
        dict: scan blocks grouped by phi value with psi angles and csv filenames.
    """
    scans_grouped_by_phi = {}
    data_folder = Path(data_folder_path)
    raw_paths = sorted(data_folder.glob(raw_file_glob))

    for raw_path in raw_paths:
        raw_filename = raw_path.name
        csv_filename = raw_path.with_suffix(".csv").name
        csv_file_path = str(raw_path.with_suffix(".csv"))

        try:
            metadata = read_raw_to_cvs.load_raw_header_metadata(str(raw_path))
        except ValueError as exc:
            print(f"WARNING: Skipping raw file {raw_filename} ({exc})")
            continue

        phi_deg = metadata.get("phi_deg")
        psi_deg = metadata.get("psi_deg")
        if phi_deg is None or psi_deg is None:
            print(f"WARNING: Missing phi/psi in raw header for {raw_filename}")
            continue

        if not _ensure_csv_exists(str(raw_path), csv_file_path, raw_filename):
            continue

        _merge_phi_block(scans_grouped_by_phi, float(phi_deg), "", float(psi_deg), csv_filename)

    return scans_grouped_by_phi


if __name__ == "__main__":
    folder_path = r"C:\Users\ludig\OneDrive - TUM\Dokumente\Desktop\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\FOPRA NaCl XRD Daten\NaCl Peaks (111) (200) (220) (311)"
    master_files = ["2052_00009202.dat", "2052_00009204.dat", "2052_00009207.dat"]

    data_dict = load_and_prepare_frm2_scans(master_files, folder_path)

    print("\n--- Data Loading Complete ---")
    for phi, data in data_dict.items():
        print(f"Phi: {phi}Â° -> Found {len(data['psi'])} measurements.")
