"""Scanner profile: one versioned JSON per scanner (spec: Scanner profile format)."""
import json
from pathlib import Path

from lfseg import LfsegError

TISSUES = ("csf", "gm", "wm", "other")

# dotted paths that must exist (and their meaning / units)
REQUIRED = {
    "profile": "profile name",
    "version": "profile version",
    "scanner": "scanner",
    "sequence": "sequence",
    "voxel_mm.in_plane": "[mm, mm]",
    "voxel_mm.slice": "mm",
    "noise.fraction_of_brightness": "noise SD / local brightness, per tissue (csf, gm, wm, other)",
    "noise.background_sd": "complex-noise SD outside the head, in units of the white-matter median",
    "noise.kernel_sigma_px": "Gaussian smoothing of white noise, px along in_plane_0, in_plane_1, slice (2-D spectrum)",
    "noise.distribution": "family (gaussian | student_t) and parameters",
    "resolution.psf_sigma_in_plane_mm": "in-plane Gaussian PSF sigma, mm",
    "resolution.slice_fwhm_mm": "through-plane slice profile FWHM, mm",
    "contrast.status": "fitted | not_fitted",
    "contrast.relative_to_wm": "tissue median / white-matter median at low field (null if not fitted)",
    "provenance": "datasets, people, split hash, git commit, date",
    "units": "description of units",
}


def _get(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            raise KeyError(dotted)
        d = d[k]
    return d


def validate(p, where="profile"):
    missing = []
    for key in REQUIRED:
        try:
            _get(p, key)
        except KeyError:
            missing.append(key)
    if missing:
        raise LfsegError(f"{where} is missing field(s): {', '.join(missing)}")
    fam = p["noise"]["distribution"].get("family")
    if fam not in ("gaussian", "student_t"):
        raise LfsegError(f"{where}: noise.distribution.family must be gaussian or student_t, not {fam}")
    if p["contrast"]["status"] not in ("fitted", "not_fitted"):
        raise LfsegError(f"{where}: contrast.status must be fitted or not_fitted")
    return p


def value(x):
    """Fitted scalars are stored as {"value": v, "ci": [lo, hi], ...}; plain numbers are accepted too."""
    return x["value"] if isinstance(x, dict) else x


def load_profile(path_or_name):
    p = Path(path_or_name)
    if not p.suffix:
        from lfseg import REPO
        p = REPO / "scanner_profiles" / f"{path_or_name}.json"
    if not p.exists():
        raise LfsegError(f"profile {p} not found")
    return validate(json.loads(p.read_text()), str(p))


def save_profile(profile, path):
    validate(profile, str(path))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(profile, indent=1) + "\n")


def nominal(name="nominal", voxel=(1.5, 1.5, 5.0), noise_fraction=0.15, kernel_px=(0.0, 0.0, 0.0)):
    """A hand-written profile (for tests and as a template); nothing fitted."""
    return validate({
        "profile": name, "version": "0", "scanner": "nominal", "sequence": "nominal",
        "voxel_mm": {"in_plane": list(voxel[:2]), "slice": voxel[2]}, "slice_orientation": "axial",
        "units": "brightness in units of the white-matter median; distances in mm unless _px",
        "noise": {"fraction_of_brightness": {t: noise_fraction for t in TISSUES},
                  "background_sd": noise_fraction / 2,
                  "kernel_sigma_px": {"in_plane_0": kernel_px[0], "in_plane_1": kernel_px[1], "slice": kernel_px[2]},
                  "distribution": {"family": "gaussian"}},
        "resolution": {"psf_sigma_in_plane_mm": voxel[0] / 2.355, "slice_fwhm_mm": voxel[2], "status": "nominal"},
        "contrast": {"status": "not_fitted", "relative_to_wm": None},
        "provenance": {"datasets": [], "people": [], "note": "hand-written"},
    })
