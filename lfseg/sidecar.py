"""Read JSON/DICOM-style sidecars keeping only acquisition fields (spec: data-management).

Non-allowlisted keys (patient name, ID, birth date, institution, operator...) are dropped while the file is parsed,
never returned, printed or logged. Values that are DICOM-tag style ({"value": ...}) are unwrapped.
"""
import json

# BIDS keys
ALLOWED = {
    "MagneticFieldStrength", "ImagingFrequency", "Manufacturer", "ManufacturersModelName", "DeviceSerialNumber",
    "MRAcquisitionType", "PulseSequenceName", "ScanningSequence", "SequenceVariant", "SequenceName",
    "SeriesDescription", "ProtocolName", "SliceThickness", "SpacingBetweenSlices", "EchoTime", "RepetitionTime",
    "InversionTime", "FlipAngle", "NumberOfAverages", "PixelBandwidth", "PhaseEncodingDirection",
    "InPlanePhaseEncodingDirectionDICOM", "AcquisitionMatrixPE", "ReconMatrixPE", "PercentPhaseFOV",
    "PercentSampling", "AcquisitionDuration", "CoilString", "ReceiveCoilName", "ImageType", "Modality",
}
# DICOM tags -> readable names
DICOM_TAGS = {
    "(0018, 0087)": "MagneticFieldStrength", "(0018, 0084)": "ImagingFrequency", "(0008, 0070)": "Manufacturer",
    "(0008, 1090)": "ManufacturersModelName", "(0018, 1000)": "DeviceSerialNumber",
    "(0018, 0024)": "SequenceName", "(0018, 0020)": "ScanningSequence", "(0018, 0050)": "SliceThickness",
    "(0018, 0088)": "SpacingBetweenSlices", "(0018, 0081)": "EchoTime", "(0018, 0080)": "RepetitionTime",
    "(0018, 0082)": "InversionTime", "(0018, 1314)": "FlipAngle", "(0028, 0030)": "PixelSpacing",
    "(0018, 0083)": "NumberOfAverages", "(0008, 0060)": "Modality", "(0008, 103e)": "SeriesDescription",
}


def _norm_tag(k):
    """'(0018,0087)', '(0018, 0087)', '(0008, 103E)' -> '(0018, 0087)' style, lower-case hex."""
    g, e = k.strip("() ").replace(" ", "").lower().split(",")
    return f"({g}, {e})"


def _filter(pairs):
    out = {}
    for k, v in pairs:
        if k.startswith("("):
            try:
                name = DICOM_TAGS.get(_norm_tag(k))
            except ValueError:
                name = None
            if name:
                out[name] = v.get("value", v.get("Value")) if isinstance(v, dict) else v
        elif k in ALLOWED:
            out[k] = v
        elif k in ("value", "Value", "vr", "VR"):     # inner part of a DICOM-tag entry; filtered by its parent
            out[k] = v
    return out


def read_sidecar(path):
    """Acquisition fields only. Nested objects are filtered by the same allowlist as they are parsed."""
    with open(path) as f:
        d = json.load(f, object_pairs_hook=_filter)
    return {k: v for k, v in d.items() if k not in ("value", "Value", "vr", "VR")}
