"""Reading scans with SimpleITK (for registration) as numpy arrays in (x, y, z) order plus a 4x4 voxel->LPS affine,
and turning SimpleITK transforms into 4x4 physical-space matrices."""
import numpy as np
import SimpleITK as sitk


def read(path, pixel=sitk.sitkFloat32):
    return sitk.ReadImage(str(path), pixel)


def arr(img):
    return sitk.GetArrayFromImage(img).transpose(2, 1, 0)


def affine(img):
    d = np.array(img.GetDirection()).reshape(3, 3)
    a = np.eye(4)
    a[:3, :3] = d @ np.diag(img.GetSpacing())
    a[:3, 3] = img.GetOrigin()
    return a


def transform_matrix(t):
    """4x4 M with p_moving = M p_fixed, for Euler / affine / composite-of-those transforms."""
    if isinstance(t, sitk.CompositeTransform) or t.GetName() == "CompositeTransform":
        t = sitk.CompositeTransform(t)
        m = np.eye(4)
        for i in range(t.GetNumberOfTransforms()):   # applied last-added first
            m = m @ transform_matrix(t.GetNthTransform(i))
        return m
    if t.GetName() == "TranslationTransform":
        m = np.eye(4); m[:3, 3] = t.GetOffset(); return m
    t = sitk.AffineTransform(t) if t.GetName() == "AffineTransform" else t
    R = np.array(t.GetMatrix()).reshape(3, 3)
    c = np.array(t.GetCenter())
    tr = np.array(t.GetTranslation())
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = c + tr - R @ c
    return m


def register(fixed, moving, kind="rigid", init=None, seed=7):
    """Mattes mutual information, 3 levels. kind: rigid | affine (initialized from `init` if given)."""
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, seed)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 300, relaxationFactor=0.6)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    if kind == "rigid":
        t0 = sitk.CenteredTransformInitializer(fixed, moving, sitk.Euler3DTransform(),
                                               sitk.CenteredTransformInitializerFilter.GEOMETRY)
    else:
        t0 = sitk.AffineTransform(3)
        if init is not None:
            e = flatten(init)
            t0.SetMatrix(e.GetMatrix()); t0.SetCenter(e.GetCenter()); t0.SetTranslation(e.GetTranslation())
    reg.SetInitialTransform(t0, inPlace=False)
    t = flatten(reg.Execute(fixed, moving))
    return t, -reg.GetMetricValue()


def register_rigid_multistart(fixed, moving, moving_mask=None, smooth_mm=(0.6, 0.6, 2.0), seed=7):
    """Rigid MI registration of a sharp scan (3 T) onto a blurry thick-slice one (64 mT).

    The moving scan is smoothed towards the fixed one's resolution, the metric is restricted to `moving_mask`
    (the dilated brain, so neck and shoulders, which are cut differently on each scanner, don't pull), and six
    starts (moments or geometry centring x pitch 0, +-0.15 rad) are run; the one with the best metric wins.
    Without this a single start lands in a wrong minimum for about two thirds of ds006557 (RMS up to 24 mm).
    """
    if smooth_mm is not None:
        moving = sitk.SmoothingRecursiveGaussian(moving, list(smooth_mm))
    best = None
    for centring in ("MOMENTS", "GEOMETRY"):
        for pitch in (0.0, 0.15, -0.15):
            reg = sitk.ImageRegistrationMethod()
            reg.SetMetricAsMattesMutualInformation(32)
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetMetricSamplingPercentage(0.5, seed)
            if moving_mask is not None:
                reg.SetMetricMovingMask(moving_mask)
            reg.SetInterpolator(sitk.sitkLinear)
            reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-4, 400, relaxationFactor=0.6)
            reg.SetOptimizerScalesFromPhysicalShift()
            reg.SetShrinkFactorsPerLevel([4, 2, 1])
            reg.SetSmoothingSigmasPerLevel([2, 1, 0])
            t0 = sitk.Euler3DTransform(sitk.CenteredTransformInitializer(
                fixed, moving, sitk.Euler3DTransform(), getattr(sitk.CenteredTransformInitializerFilter, centring)))
            t0.SetRotation(pitch, 0, 0)
            reg.SetInitialTransform(t0, inPlace=False)
            try:
                t = flatten(reg.Execute(fixed, moving))
            except RuntimeError:
                continue
            m = -reg.GetMetricValue()
            if best is None or m > best[1]:
                best = (t, m)
    if best is None:
        raise RuntimeError("all registration starts failed")
    return best


def flatten(t):
    """A composite holding one transform -> that transform, as its concrete type."""
    if t.GetName() == "CompositeTransform":
        c = sitk.CompositeTransform(t)
        if c.GetNumberOfTransforms() == 1:
            t = c.GetNthTransform(0)
    return t.Downcast() if hasattr(t, "Downcast") else t
