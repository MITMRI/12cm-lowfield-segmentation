"""Grids: which input axis is the slice axis, the output grid for a voxel size, and resampling of images, label maps
and fractions onto another grid (all via voxel-to-voxel affine maps)."""
import numpy as np
from scipy import ndimage

from lfseg import LfsegError


def slice_axis(affine, orientation="axial"):
    """Input voxel axis most aligned with the world axis the slices are stacked along (axial: S-I)."""
    world = {"axial": 2, "coronal": 1, "sagittal": 0}[orientation]
    cols = np.abs(affine[:3, :3]) / np.linalg.norm(affine[:3, :3], axis=0)
    return int(np.argmax(cols[world]))


def spacing(affine):
    return np.linalg.norm(affine[:3, :3], axis=0)


def axis_voxel_mm(profile, affine):
    """Profile voxel size mapped onto the input's axes (slice size on the slice axis)."""
    s = slice_axis(affine, profile.get("slice_orientation", "axial"))
    ip = list(profile["voxel_mm"]["in_plane"])
    out = []
    for ax in range(3):
        out.append(profile["voxel_mm"]["slice"] if ax == s else ip.pop(0))
    return np.array(out, float), s


def output_grid(shape, affine, voxel_mm):
    """Same field of view, new voxel size; voxel corners aligned at the origin corner."""
    sp = spacing(affine)
    n = np.maximum(1, np.round(np.asarray(shape) * sp / voxel_mm)).astype(int)
    scale = voxel_mm / sp
    m = np.eye(4)
    m[:3, :3] = np.diag(scale)
    m[:3, 3] = (scale - 1) / 2            # out voxel j centre = in index (j + 0.5) * scale - 0.5
    return tuple(int(x) for x in n), affine @ m


def vox_map(in_affine, out_affine):
    """Matrix taking output voxel indices to input voxel indices."""
    return np.linalg.inv(in_affine) @ out_affine


def resample(arr, in_affine, out_shape, out_affine, order=1, cval=0.0):
    m = vox_map(in_affine, out_affine)
    return ndimage.affine_transform(arr, m[:3, :3], offset=m[:3, 3], output_shape=out_shape, order=order,
                                    mode="constant", cval=cval, prefilter=False)


def footprint(in_affine, out_affine):
    """Per-input-axis size (in input voxels) of one output voxel."""
    m = vox_map(in_affine, out_affine)
    return np.maximum(1.0, np.abs(np.diag(m[:3, :3])))


def footprint_samples(arr, in_affine, out_shape, out_affine, max_per_axis=3):
    """Nearest-neighbour samples of `arr` at sub-points spread over each output voxel's footprint.

    `arr` may be a tuple of same-shape arrays: the sub-point indices are then computed once and a tuple of sample
    lists is returned (labels and tissue map share one pass).
    """
    arrs = arr if isinstance(arr, tuple) else (arr,)
    m = vox_map(in_affine, out_affine)
    size = footprint(in_affine, out_affine)
    n = [int(min(max_per_axis, max(1, np.ceil(s - 1e-6)))) for s in size]
    offs = [((np.arange(k) + 0.5) / k - 0.5) for k in n]          # in output-voxel units
    aligned = np.allclose(m[:3, :3] - np.diag(np.diag(m[:3, :3])), 0, atol=1e-6)
    in_shape = arrs[0].shape
    outs = [[] for _ in arrs]
    for o0 in offs[0]:
        for o1 in offs[1]:
            for o2 in offs[2]:
                off = m[:3, 3] + m[:3, :3] @ np.array([o0, o1, o2])
                if aligned:     # axis-aligned grids: plain indexing (much faster than affine_transform)
                    idx, ok = [], []
                    for ax in range(3):
                        i = np.rint(m[ax, ax] * np.arange(out_shape[ax]) + off[ax]).astype(np.int64)
                        ok.append((i >= 0) & (i < in_shape[ax]))
                        idx.append(np.clip(i, 0, in_shape[ax] - 1))
                    ix = np.ix_(*idx)
                    inside = (None if all(o.all() for o in ok)
                              else ok[0][:, None, None] & ok[1][None, :, None] & ok[2][None, None, :])
                    for a, out in zip(arrs, outs):
                        smp = a[ix]
                        out.append(smp if inside is None else np.where(inside, smp, 0))
                else:
                    for a, out in zip(arrs, outs):
                        out.append(ndimage.affine_transform(a, m[:3, :3], offset=off, output_shape=out_shape,
                                                            order=0, mode="constant", cval=0, prefilter=False))
    return tuple(outs) if isinstance(arr, tuple) else outs[0]


def fractions_from_samples(samples, values):
    f = np.zeros((len(values),) + samples[0].shape, np.float32)
    for smp in samples:
        for i, v in enumerate(values):
            f[i] += smp == v
    return f / len(samples)


def resample_fractions_int(classmap, values, in_affine, out_shape, out_affine):
    """Fractions of each class value over each output voxel's footprint (from an integer class map)."""
    return fractions_from_samples(footprint_samples(classmap, in_affine, out_shape, out_affine), values)


def resample_fractions(onehot, in_affine, out_shape, out_affine):
    """Soft class fractions on the output grid from a one-hot stack (channel i = class i)."""
    classmap = np.argmax(onehot, axis=0).astype(np.uint8)
    return resample_fractions_int(classmap, list(range(onehot.shape[0])), in_affine, out_shape, out_affine)


def label_values(labels):
    if np.issubdtype(labels.dtype, np.integer) and labels.min() >= 0 and labels.max() < 1 << 16:
        return np.flatnonzero(np.bincount(labels.ravel())).astype(labels.dtype)
    return np.unique(labels)


def resample_labels(labels, in_affine, out_shape, out_affine, values=None, samples=None):
    """Majority vote over each output voxel's footprint. Only values present in the input can come out."""
    values = label_values(labels) if values is None else values
    if len(values) > 255:
        raise LfsegError(f"label map has {len(values)} values; expected a categorical map")
    samples = footprint_samples(labels, in_affine, out_shape, out_affine) if samples is None else samples
    f = fractions_from_samples(samples, values)
    return values[np.argmax(f, axis=0)].astype(labels.dtype)
