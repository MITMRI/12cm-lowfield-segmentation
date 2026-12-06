"""Brain ventricle segmentation on low-field MRI: entry point for the `brainseg` package.

    python brain_segmentation.py reference --dataset ds006557     (same as `python -m brainseg ...`)

See docs/brain_segmentation.md and openspec/changes/add-brain-ventricle-segmentation.
"""
import sys

from brainseg.cli import main

if __name__ == "__main__":
    sys.exit(main())
