import os
import re

import numpy as np


class ArrayDesc:
    """Defines the properties of an array detector result."""

    def __init__(self, name, shape, dtype, dimnames=None):
        self.name = name
        self.shape = shape
        self.dtype = np.dtype(dtype)
        if dimnames is None:
            dimnames = ["X", "Y", "Z", "T", "E", "U", "V", "W"][: len(shape)]
        self.dimnames = dimnames

    def __repr__(self):
        return "ArrayDesc(%r, %r, %r, %r)" % (self.name, self.shape, self.dtype, self.dimnames)

    def copy(self):
        return ArrayDesc(self.name, self.shape, self.dtype, self.dimnames)


def _extract_raw_header_text(raw_file_path):
    with open(raw_file_path, "rb") as raw_file_handle:
        raw_bytes = raw_file_handle.read()
        header_start = raw_bytes.find(b"\n### NICOS Device snapshot")
        if header_start < 0:
            raise ValueError(f"Could not locate NICOS header in raw file: {raw_file_path}")
        return raw_bytes[header_start:].decode("utf_8", errors="ignore")


def _parse_first_float_after_colon(header_line):
    if ":" not in header_line:
        return None
    try:
        return float(header_line.split(":", maxsplit=1)[1].strip().split()[0])
    except (IndexError, ValueError):
        return None


def _parse_raw_header_metadata(header_text):
    metadata = {
        "phi_deg": None,
        "psi_deg": None,
        "detector_header_two_theta_deg": 0.0,
        "sample_detector_distance_mm": 305.0,
    }

    for header_line in header_text.split("\n"):
        if "phis_value" in header_line:
            parsed_value = _parse_first_float_after_colon(header_line)
            if parsed_value is not None:
                metadata["phi_deg"] = parsed_value
        elif "chis_value" in header_line:
            parsed_value = _parse_first_float_after_colon(header_line)
            if parsed_value is not None:
                metadata["psi_deg"] = 90-parsed_value # True psi offset: chi=90 aligns with the sample surface normal
        elif "tths_value" in header_line:
            parsed_value = _parse_first_float_after_colon(header_line)
            if parsed_value is not None:
                metadata["detector_header_two_theta_deg"] = parsed_value
        elif "ysd_value" in header_line:
            parsed_value = _parse_first_float_after_colon(header_line)
            if parsed_value is not None:
                metadata["sample_detector_distance_mm"] = parsed_value

    return metadata


def load_raw_header_metadata(raw_file_path):
    """
    Read only the textual header metadata from a FRM2 .raw file.

    Returns:
        dict with phi_deg, psi_deg, detector_header_two_theta_deg,
        sample_detector_distance_mm.
    """
    header_text = _extract_raw_header_text(raw_file_path)
    return _parse_raw_header_metadata(header_text)


def load_raw_scan_and_metadata(raw_file_path):
    """
    Read a binary FRM2 .raw file and extract the detector counts plus metadata.

    Returns:
        tuple:
            data_array: 1D detector counts
            detector_header_two_theta_deg: detector start position in degrees
            sample_detector_distance_mm: sample-detector distance in mm
    """
    header_text = _extract_raw_header_text(raw_file_path)
    metadata = _parse_raw_header_metadata(header_text)
    detector_header_two_theta_deg = metadata["detector_header_two_theta_deg"]
    sample_detector_distance_mm = metadata["sample_detector_distance_mm"]

    for header_line in header_text.split("\n"):
        stripped_line = header_line.strip()
        if not stripped_line or "ArrayDesc" not in stripped_line:
            continue

        if stripped_line.startswith("ArrayDesc"):
            safe_globals = {
                "ArrayDesc": ArrayDesc,
                "dtype": np.dtype,
                "np": np,
                "numpy": np,
            }
            array_descriptor = eval(stripped_line, safe_globals, {})
        # Newer FRM2 exports use a human-readable ArrayDesc header instead.
        elif stripped_line.startswith("<ArrayDesc"):
            dtype_match = re.search(r"type:\s*([A-Za-z0-9_]+)", stripped_line)
            shape_tokens = re.findall(r"(\d+)\s*\(([^)]+)\)", stripped_line)
            if dtype_match is None or not shape_tokens:
                continue
            array_descriptor = ArrayDesc(
                "image",
                tuple(int(size) for size, _ in shape_tokens),
                dtype_match.group(1),
                [dim_name for _, dim_name in shape_tokens],
            )
        else:
            continue

        data_array = np.fromfile(
            raw_file_path,
            array_descriptor.dtype,
            np.prod(array_descriptor.shape),
        ).reshape(array_descriptor.shape)
        return data_array, detector_header_two_theta_deg, sample_detector_distance_mm

    return None, 0.0, 305.0


def write_scan_csv(csv_file_path, data_array, two_theta_deg_array):
    """Write converted scan data to a CSV file."""
    with open(csv_file_path, "w") as csv_file_handle:
        csv_file_handle.write("TwoTheta_deg,Counts\n")
        for two_theta_deg, counts in zip(two_theta_deg_array, data_array):
            csv_file_handle.write(f"{two_theta_deg:.5f},{counts}\n")


def convert_raw_scan_to_csv(raw_file_path, csv_file_path):
    """
    Convert a single FRM2 .raw scan into a corrected 2Theta CSV file.
    """
    pixel_width_mm = 0.05
    detector_center_pixel_index = 639

    data_array, detector_header_two_theta_deg, sample_detector_distance_mm = load_raw_scan_and_metadata(raw_file_path)

    if data_array is None:
        return False

    print(
        f"Processing file: Center={detector_header_two_theta_deg}Â°, "
        f"Distance={sample_detector_distance_mm}mm"
    )

    pixel_indices = np.arange(len(data_array))
    detector_shift_mm = (pixel_indices - 0.5 - detector_center_pixel_index) * pixel_width_mm
    angle_offset_rad = np.arctan(detector_shift_mm / sample_detector_distance_mm)
    angle_offset_deg = np.degrees(angle_offset_rad)
    corrected_two_theta_deg = detector_header_two_theta_deg + angle_offset_deg

    write_scan_csv(csv_file_path, data_array, corrected_two_theta_deg)
    return True


def convert_all_raw_scans_to_csv(folder_path):
    """Convert all .raw files in a folder to CSV."""
    raw_filenames = [filename for filename in os.listdir(folder_path) if filename.endswith(".raw")]

    for raw_filename in raw_filenames:
        raw_file_path = os.path.join(folder_path, raw_filename)
        csv_file_path = os.path.join(folder_path, raw_filename.replace(".raw", ".csv"))
        convert_raw_scan_to_csv(raw_file_path, csv_file_path)


if __name__ == "__main__":
    folder_path = r"C:\Users\ludig\OneDrive - TUM\Dokumente\Desktop\Studium\7 Semester\BA Arbeit\FRM 2 Dateien\FOPRA NaCl XRD Daten\NaCl Peaks (111) (200) (220) (311)"
    convert_all_raw_scans_to_csv(folder_path)
