# Design: noise generation model

## Context

See proposal.md (Why). Measurements so far (`image-reconstruction/results/summary_3T_plus_noise.md`): 64 mT noise is
13–16 % of brightness in WM/GM, 10–12 % in CSF, Rician, smoothed ~1 px and direction-dependent; the giveaway between
3 T + noise and real 64 mT was fine texture and resolution, and CSF contrast on T2. The hand side has no paired data
and no scans from our scanner yet.

## Goals / Non-Goals

**Goals:**
- One model, parameterized per scanner, that the brain and hand pipelines share.
- Fast enough to run on the fly inside nnU-Net training (target: < 1 s per 3-D volume on CPU).
- Each stage switchable, so the segmentation ablations can attribute gains.

**Non-Goals:**
- Simulating k-space acquisition or the Bloch equations (that is `jemris-sim/sim6480`, used only as a comparison arm).
- Matching vendor reconstruction filters unless our scanner applies them.

## Decisions

1. **Image-domain model, not k-space.** The paired 64 mT data is magnitude DICOM; we cannot fit k-space effects.
   Noise is added as complex Gaussian with a shaped spectrum, then the magnitude is taken, which gives Rician
   statistics and correct behaviour in dark regions. Alternative: magnitude-domain Gaussian; rejected because it
   gives negative values and wrong statistics in CSF/bone.
2. **Noise from repeat scans, not from 64 mT − 3 T.** C − E (÷ √2) after registration isolates noise; 64 mT − 3 T
   mixes noise with contrast and resolution differences. Alternative: residual after a 3 T → 64 mT fit; kept only
   as a cross-check.
3. **Contrast as per-tissue ratios with a smooth curve.** Tissue masks from FreeSurfer/SynthSeg (brain) or step-1
   masks (hand); a monotone piecewise-linear map between tissue medians, plus histogram matching as an ablation.
   Alternative: learned translation; deferred (proposal, out of scope).
4. **Point-spread function fitted, not assumed.** Fit a Gaussian (in-plane) + slice profile (through-plane) by
   minimizing the 64 mT vs blurred-3 T difference in registered pairs; for the hand, from a phantom edge.
5. **JSON profiles, versioned.** Each profile records its source data, split, and code version, so a model's
   training data is traceable.
6. **Augmentation as an nnU-Net transform.** Implemented as a batchgenerators/batchgeneratorsv2 transform so nnU-Net's
   planning and training are untouched. Alternative: precompute degraded copies; kept as a fallback for debugging.

## Risks / Trade-offs

- [Few paired people (23 + 11)] → simple parametric model with few parameters; bootstrap the fitted values.
- [Registration error inflates measured noise] → measure on eroded tissue interiors; compare with air-region noise
  where the reconstruction keeps air.
- [Public 64 mT ≠ our scanner] → profiles are per scanner; the hand profile is refitted on our data when it exists.
- [Numeric check passes but segmentation does not improve] → the segmentation changes decide; the check is only a
  sanity gate.

## Open Questions

- Whether our scanner's reconstruction keeps air around the hand (affects the noise-only measurement, not the model).
