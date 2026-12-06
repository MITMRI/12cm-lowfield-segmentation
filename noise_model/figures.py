"""Registration overlay figures, written outside the repo (they show people's scans: local only, never committed).

For each person: three slices of scanner C with the registered 3 T brain outline (red) and the registered scanner E
head outline (green), side by side with the registered 3 T. PNGs are written with zlib, so no imaging library is needed.
"""
import struct
import zlib
from pathlib import Path

import numpy as np

from lfseg import LfsegError
from lfseg.config import inside_repo
from . import grid, io
from .fit import head_mask


def write_png(path, rgb):
    """rgb: uint8 array (H, W, 3)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def _gray(x, mask=None):
    v = x[mask] if mask is not None and mask.any() else x
    lo, hi = np.percentile(v, [1, 99.5])
    g = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=-1)


def _edge(m):
    e = np.zeros_like(m)
    e[1:-1, 1:-1] = m[1:-1, 1:-1] & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])
    return e


def _upsample(img, fy, fx):
    return np.repeat(np.repeat(img, fy, axis=0), fx, axis=1)


def overlay_person(person, files, cache, out_dir):
    import SimpleITK as sitk
    out_dir = Path(out_dir)
    if inside_repo(out_dir):
        raise LfsegError(f"figures show people's scans and must stay outside the repo: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(cache)
    C, E, T = io.read(files["C"]), io.read(files["E"]), io.read(files["T"])
    S = io.read(files["S"], sitk.sitkInt16)
    tE = sitk.ReadTransform(str(cache / "E_to_C.tfm"))
    tT = sitk.ReadTransform(str(cache / "T_to_C.tfm"))
    aC, aE, aT = io.affine(C), io.affine(E), io.affine(T)
    c, e, t, s = io.arr(C), io.arr(E), io.arr(T), io.arr(S)
    s_ax = grid.slice_axis(aC)
    aC_inE, aC_inT = io.transform_matrix(tE) @ aC, io.transform_matrix(tT) @ aC
    t_on_c = grid.resample(t.astype(np.float32), aT, c.shape, aC_inT, order=1)
    brain = grid.resample((s > 0).astype(np.float32), aT, c.shape, aC_inT, order=1) > 0.5
    he = grid.resample(head_mask(e, s_ax).astype(np.float32), aE, c.shape, aC_inE, order=1) > 0.5
    idx = np.where(brain.any(axis=tuple(a for a in range(3) if a != s_ax)))[0]
    if len(idx) == 0:
        raise LfsegError(f"{person}: registered brain does not overlap C")
    picks = [int(idx[len(idx) * k // 4]) for k in (1, 2, 3)]
    # upsample in-plane so 1.5 mm voxels are visible; keep aspect from the voxel size
    vox = grid.spacing(aC)
    inplane = [a for a in range(3) if a != s_ax]
    fy, fx = [max(1, int(round(3 * vox[a] / min(vox[i] for i in inplane)))) for a in inplane]
    rows = []
    for i in picks:
        sl = [slice(None)] * 3; sl[s_ax] = i; sl = tuple(sl)
        left = _gray(c[sl], brain[sl])
        left[_edge(brain[sl])] = (255, 40, 40)
        left[_edge(he[sl])] = (40, 220, 40)
        right = _gray(t_on_c[sl], brain[sl])
        right[_edge(brain[sl])] = (255, 40, 40)
        rows.append(np.concatenate([_upsample(left, fy, fx), np.zeros((left.shape[0] * fy, 4, 3), np.uint8),
                                    _upsample(right, fy, fx)], axis=1))
    sep = np.zeros((4, rows[0].shape[1], 3), np.uint8)
    img = np.concatenate([x for r in rows for x in (r, sep)][:-1], axis=0)
    out = out_dir / f"{person}_registration.png"
    write_png(out, np.ascontiguousarray(img[::-1]))   # flip so anterior is up in the usual radiological view
    return out
