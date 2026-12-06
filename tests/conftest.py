import numpy as np
import nibabel as nib
import pytest


@pytest.fixture
def nifti(tmp_path):
    def make(name, arr, spacing=(1.0, 1.0, 1.0), affine=None):
        aff = np.diag([*spacing, 1.0]) if affine is None else affine
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(np.asarray(arr, np.int16), aff), str(p))
        return p
    return make
