# Noise generation model

Turns a 3 T scan and its labels into a low-field-like scan and labels for a named scanner
(spec: [noise-generation](../openspec/changes/add-noise-generation-model/specs/noise-generation/spec.md)).

## What it does

For a 3 T image `x` with a tissue map (background, CSF, grey matter, white matter, other head tissue):

1. **Contrast:** scale each tissue so its median / white-matter median matches the scanner (`contrast.relative_to_wm`).
   Works from any input contrast (T1 or T2), because it uses the input's own tissue medians.
2. **Blur:** Gaussian PSF in-plane (`psf_sigma_in_plane_mm`) and a Gaussian slice profile (`slice_fwhm_mm`).
3. **Resample** image and labels to the scanner's voxel size (labels by majority vote over each new voxel; a warning
   if any label's volume changes by 10 % or more).
4. **Noise:** complex noise, smoothed by the fitted kernel (`kernel_sigma_px`, the 2-D spectrum), SD = tissue
   fraction × local brightness (background SD outside the head); the magnitude is taken, so it is Rician and never
   negative.

Each stage can be switched off (`Stages(contrast=..., blur=..., resample=..., noise=...)`), and there are two
baselines: plain Gaussian noise (`baseline="gaussian"`) and histogram matching (`baseline="histmatch"`).

## Use

```python
from noise_model import generate, load_profile, Stages
prof = load_profile("hyperfine_swoop_64mT_T2")
img_lf, lab_lf, affine_lf, info = generate(img_3t, affine_3t, prof, labels=lab_3t, tissue=tissue_3t, seed=0)
```

```bash
python -m noise_model apply --profile hyperfine_swoop_64mT_T2 --image 3t.nii.gz --tissue tissue.nii.gz \
    --labels labels.nii.gz --out-image /data_root/gen/x.nii.gz --out-labels /data_root/gen/x_lab.nii.gz
python -m noise_model describe hyperfine_swoop_64mT_T2
```

Tissue maps from FreeSurfer / SynthSeg labels: `noise_model.tissues.from_freesurfer(labels, head_mask)`.
Outputs are refused inside the repo; write them under `data_root` (`config/paths.yaml`).

### Training augmentation

```python
from noise_model import augment as aug
prep = aug.prepare(img_3t, affine_3t, lab_3t, tissue_3t, prof)   # once per scan: contrast, PSF at 0.75x, resample
img, jitter = aug.augment(prep, prof, rng)                        # every draw: contrast +-10 %, blur up to 1.25x, noise +-20 %
```

`aug.NnUNetLowFieldNoise` wraps the same for nnU-Net v2 patches (no tissue map there: one global noise fraction,
no contrast jitter).

## Fitting (`python -m noise_model fit --dataset ds006557`)

Per training person (ds006557 people 1–18 only; test people are refused), cached under
`data_root/noise_model/ds006557/<person>/` (transforms and numbers, no images):

- **Registration:** rescan E → C rigid; 3 T → C and 3 T → E rigid, with the 3 T smoothed towards 64 mT resolution,
  the metric limited to the dilated brain, and the best of six starts kept (one start lands in a wrong minimum for
  most people). Gate: 3 T → C and 3 T → E → C must agree within 2 mm RMS over the brain, the 3 T brain must lie
  inside C's head (≥ 98 %), and E's head must overlap C's (Dice ≥ 0.9); else the person is excluded and logged in
  the profile. Overlay figures for checking by eye: `python -m noise_model figures --people sub-HYPE00 ...`
  (written under `data_root`, never in the repo).
- **Tissues** on C's grid from SynthSeg on the 3 T; "pure" voxels: fraction ≥ 0.75, inside the head eroded 2 voxels
  in-plane.
- **Noise** from d = C − E' (each divided by its white-matter median). E' is E resampled onto C, which smooths its
  noise; a matched simulation (unit noise with a Gaussian kernel, same resampling) is used to find the kernel that
  reproduces d's neighbour correlations along each axis and the factor that turns SD(d) into the scanner's noise SD.
  The fraction is measured voxel by voxel: robust SD of d ÷ local brightness (mean of C and E'). Pooling the SD
  and dividing by the median brightness is biased low where brightness varies a lot (partial-volume CSF).
- **Distribution:** Gaussian vs Student-t by leave-one-person-out log-likelihood on standardized d. The generator
  gives t tails by mapping its smoothed Gaussian field through the t quantile function (keeps the correlation), scaled
  so two draws differ by the measured robust SD.
- **Contrast:** tissue median / white-matter median at 64 mT as measured (`measured_relative_to_wm`), and the ratio to
  the same at 3 T. The scan is already blurred, so thin CSF reads darker than it is; after the PSF fit, the values the
  generator applies before blurring (`relative_to_wm`) are solved for so that blur + sampling gives back the measured
  ones, and the PSF is refitted once with them.
- **Resolution:** the 3 T resampled to a fine grid aligned with C, contrast-mapped, blurred with candidate PSFs and
  sampled at C's voxel centres; the PSF with the smallest squared difference to C (after a least-squares gain and
  offset) is kept if it beats plain box averaging over C's voxel.
- **Aggregate:** median over people, bootstrap 95 % CI; a warning for CIs wider than ±25 %.

Hand / no-3 T path: `noise_model.fit.fit_repeats` (two back-to-back scans: noise, kernel, background; contrast
marked not fitted) and `fit.psf_from_edge` (PSF from a phantom edge).

## Check (`python -m noise_model check --dataset ds006557 --out docs/noise_model_check.md`)

Person-level 5-fold cross-validation on the training split: each held-out person's 3 T is turned into two
generated scans on their own scanner-C grid with a profile fitted without them, and measured like the real pair.

## Fitted profile: `hyperfine_swoop_64mT_T2` (ds006557, 17 of 18 training people)

Median over people, bootstrap 95 % CI in brackets. Brightness in units of the white-matter median.

| Parameter | Value |
|---|---|
| Noise fraction of brightness: CSF / GM / WM | 0.139 [0.133–0.155] / 0.157 [0.147–0.173] / 0.152 [0.145–0.161] |
| Noise fraction, other head tissue | 0.298 [0.285–0.320] (scalp, fat, muscle: includes motion and flow) |
| Background SD | 0.030 [0.028–0.031] |
| Noise smoothing kernel (σ, voxels): in-plane / slice | 0.8, 0.7 / 0.4 |
| Distribution | Student-t, ν ≈ 6.4 (held-out log-likelihood −1.592 vs −1.619 Gaussian) |
| PSF σ in-plane / slice FWHM | 0.9 mm / 4.0 mm (beats plain box averaging in 17/17 people; MSE 0.40 vs 0.43) |
| Contrast to WM, measured: CSF / GM / other | 3.33 [2.90–3.51] / 1.43 [1.39–1.47] / 0.95 [0.89–1.01] |
| Contrast to WM, applied before blur: CSF / GM / other | 3.83 [3.57–4.14] / 1.35 [1.30–1.38] / 0.96 [0.93–1.03] |
| Contrast ratio 64 mT ÷ 3 T: CSF / GM / other | 1.77 / 1.14 / 2.22 |

Excluded: sub-HYPE03 (3 T → C and 3 T → E → C disagree by 2.17 mm RMS, just over the 2 mm gate).

Reading it: the noise is about 15 % of brightness in brain tissue, smoothed by about one voxel in-plane and a little
heavier-tailed than Gaussian. Most of the 64 mT − 3 T difference is contrast (CSF 1.8× brighter relative to white
matter than at 3 T) and the 5 mm slices, as the earlier `image-reconstruction` analysis found. The PSF estimates sit on
grid points (0.3 mm in-plane, 1 mm slice steps), so their CIs show as a single value.

## Check result ([docs/noise_model_check.md](noise_model_check.md))

All 10 quantities are within 10 % of the real scans under person-level 5-fold cross-validation (largest difference:
edge sharpness, 6.6 %). The check is a sanity gate; whether the model helps is decided by segmentation Dice on real
64 mT (brain change, arms A0–A6).

## Speed (one core, Apple M4 Max, 256³ input, fitted profile)

| | Median |
|---|---|
| `generate` on a mostly empty phantom | 0.73 s |
| `generate` with no empty space (worst case) | 1.05 s |
| training: `aug.prepare` once per case (worst case) | 0.97 s |
| training: `aug.augment` per draw (worst case) | 0.32 s |

Blur runs only over the bounding box of non-zero voxels, so real head scans fall between the first two rows.

## Not done yet

- **LUMC paired data** is not used: its 3 T scans have no SynthSeg labels yet.
- **Hand profiles** (`lumc_46mT_hand_T1`, `esaote_0p2T_T1`, `mit_12cm_v1`) wait on data (tasks 5.1, 5.2, 5.4, 5.5).
  The no-3 T fitting path (`fit_repeats`, `psf_from_edge`) is built and tested on synthetic data.
- **Label volume on resampling:** majority vote onto 1.5 × 1.5 × 5 mm shrank one training person's ventricle labels
  by 22.7 % (thin structures lose the vote across 5 mm slices; `generate` warns at 10 %). For the ventricle-volume
  target (≤ 10 % error), volumes should be compared on one grid or from label fractions; the brain change decides.
- **Test people (19–23)** have not been touched; the check above uses cross-validation on people 1–18.
