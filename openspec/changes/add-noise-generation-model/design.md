# Design: noise generation model

## Context

See proposal.md (Why). What is known: 64 mT T2 noise is 13–16 % of brightness (WM/GM), 10–12 % (CSF), Rician,
~1 px correlated; voxels 1.5 × 1.5 × 5 mm; CSF much brighter relative to tissue than at 3 T. Unknown: anything about
our 12 cm scanner (specs due from the hardware team). Tissue masks: SynthSeg on 3 T (brain), step-1 masks (hand).

## Goals / Non-Goals

**Goals:**
- One parametric model per scanner, shared by brain and hand.
- Every parameter fitted from data with a CI, and traceable to the people it came from.
- Cheap enough to run inside nnU-Net's data loader.

**Non-Goals:**
- Photorealism for its own sake: success is measured by segmentation Dice on real low field.
- Modelling motion, B0/B1 inhomogeneity or vendor filters (added later only if residuals show them; bias field is
  already handled by nnU-Net's intensity normalization and augmentation).

## Model

For a 3 T image `x` with tissue map `t` (from labels / SynthSeg), the generated low-field image is

```
c    = contrast(x, t)                        # per-tissue ratios r_k, smooth monotone curve between tissue medians
b    = resample(PSF_xy * SliceProfile_z * c) # to the profile grid (images: linear; labels: majority vote)
s(v) = f_k(v) · b(v)   in tissue k,  s_bg  in background
n    = (n_re + i·n_im),  n_* = s ⊙ IFFT( sqrt(P(kx,ky)) · FFT(white) )   # shaped complex Gaussian, unit variance
y    = | b + n |                             # magnitude → Rician, ≥ 0
```

Parameters: `r_k` (contrast), PSF σ_x, σ_y and slice profile FWHM, spectrum `P`, noise fractions `f_k`, `s_bg`,
optional tail parameter ν if a heavier-tailed family wins.

## Fitting procedure

1. **Registration.** Rigid (SimpleITK, Mattes MI) of scanner E → C and 3 T → C per person; masks eroded by 2
   voxels. Quality gate (as built, see below): 3 T → C must agree with 3 T → E → C (RMS over brain voxels ≤ 2 mm),
   the registered 3 T brain must lie inside C's head (≥ 98 %) and E's head must overlap C's (Dice ≥ 0.9); otherwise
   the person is excluded and logged.
2. **Noise.** `d = (C − E)/√2` inside eroded tissue masks; `f_k = SD(d) / median(C)` per tissue; spectrum `P` from
   the 2-D FFT of `d` slice by slice, averaged and normalized; distribution by held-out log-likelihood
   (person-level cross-validation).
3. **Resolution.** Grid search over in-plane σ and slice FWHM minimizing the mean squared difference
   between blurred-resampled 3 T (after contrast mapping) and real low field, inside the brain mask.
4. **Contrast.** Median low-field / median 3 T per tissue after global intensity normalization (white-matter
   median = 1); bootstrap over people.
5. **Hand (no pairs).** Noise from back-to-back repeat scans; PSF from a phantom edge (edge-spread → line-spread
   function); contrast from tissue medians of our scans vs 3 T hand scans of different people (population ratios),
   marked lower confidence.

## Decisions

1. **Image-domain complex noise, not k-space simulation:** the paired data is magnitude images; we can't fit k-space
   effects. Taking the magnitude of complex noise gives Rician statistics and correct dark regions. Alternative
   (magnitude-domain Gaussian) is kept only as the A1 baseline.
2. **Noise from repeat scans, not from 64 mT − 3 T:** the latter mixes noise with contrast and resolution.
3. **Fitted PSF over nominal voxel size:** effective resolution is usually coarser than the voxel grid.
4. **Contrast via ratios, not histogram matching:** ratios keep tissue identity and are explainable; histogram
   matching is offered as a baseline.
5. **On-the-fly augmentation, not precomputed copies:** infinite noise draws, jitter covers person-to-person and
   scan-to-scan variation; precomputed copies stay available for debugging.
6. **Profiles as versioned JSON:** human-readable, diffable, one file per scanner.

## Risks / Trade-offs

- [Few paired people (≤ 18 + LUMC train)] → few parameters, bootstrap CIs, warnings for wide CIs.
- [Registration error inflates noise] → eroded masks, registration quality gate, cross-check against background noise.
- [Public 64 mT ≠ our scanner] → separate profiles; the 12 cm profile is refitted when our scans exist.
- [Numeric check passes but segmentation does not improve] → the segmentation changes decide; the check is a sanity gate.
- [Contrast mapping from T1 OASIS to 64 mT T2 is a big jump] → the brain change decides T1 vs T2; domain
  randomization arm covers the gap.

## As built (deviations from the plan above)

- **Registration: SimpleITK instead of ANTs; rigid only for 3 T.** The 3 T scan is smoothed towards 64 mT resolution,
  the metric is restricted to the dilated brain (neck and shoulders are cut differently on each scanner) and six
  starts are tried, keeping the best metric. With a single start and no mask, 12 of 18 people failed the consistency
  check (RMS 2.2–24 mm); an affine step diverged for several people and was dropped.
- **Gate:** the planned brain-mask Dice ≥ 0.9 between 3 T and 64 mT excluded 10 of 18 people whose registration was
  fine by eye: 64 mT head masks are blurred by 5 mm slices, so Dice sits at 0.80–0.90 even when aligned. Replaced by
  the registration-consistency check above, which measures alignment error directly.
- **Noise SD calibration:** E is resampled onto C's grid, which smooths its noise; a matched simulation (same
  resampling applied to white noise) calibrates the kernel and the SD factor so `f_k` refers to unresampled noise.
  The background SD is corrected by the Rayleigh factor.
- **Resolution:** grid search only (in-plane σ × slice FWHM) on a fine grid aligned to C (C voxels / [2, 2, 5]),
  scored against box averaging (nominal); no Nelder–Mead, as the grid already resolves the CIs.
- **Contrast:** per-tissue medians relative to WM, applied as a lookup table between tissue medians (piecewise
  linear in brightness), computed on a stride-2 subsample for speed. The medians measured on the real scan are
  already blurred; the values applied before blurring are solved for (fixed-point iteration through the fitted PSF)
  so that blur + sampling gives back the measured ones. Without this, generated CSF came out 14 % too dark.
- **Noise fraction per voxel:** robust SD of (rescan difference ÷ local brightness), in both fit and check. Pooled SD
  ÷ median brightness was biased low in partial-volume CSF (13 % off in the check).
- **Student-t noise:** the smoothed Gaussian field is mapped through the t quantile function (Gaussian copula), scaled
  so two draws differ by the measured robust SD. Drawing t before smoothing made the tails too light and the SD
  too low; scaling each voxel by an independent chi-square broke the neighbour correlation (−20 %).
- **Speed:** blur only over the non-zero bounding box; labels and tissue map share one footprint pass. Worst case
  (no empty space) is 1.05 s per 256³ volume on one core, so the < 1 s target holds only for scans with air around
  the head; in training, the per-draw cost is 0.32 s because `prepare()` runs once per case.
- **Augmentation** is split into `prepare()` (contrast, blur and resample once per case, no noise) and `augment()`
  (jitter and a fresh noise draw per sample), so the expensive part runs once.
- **LUMC is not used yet:** its 3 T scans have no SynthSeg labels; fitting on LUMC is deferred to when they are made.

## Open Questions

- Whether our scanner's reconstruction keeps air around the hand (affects only where background noise is measured).
