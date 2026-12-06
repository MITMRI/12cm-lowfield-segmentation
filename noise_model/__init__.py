"""Noise generation model: make 3 T scans (and their labels) look like a given low-field scanner.

Spec: openspec/changes/add-noise-generation-model/specs/noise-generation/spec.md
    fit      measure a scanner's noise, resolution and contrast from real scans -> scanner_profiles/<name>.json
    apply    3 T image + labels -> low-field-like image + labels on the profile's grid
    augment  the same on the fly, with jittered parameters, for segmentation training
    check    generated vs real held-out scans, per tissue
"""
from .profile import load_profile, save_profile  # noqa: F401
from .apply import generate, Stages  # noqa: F401
