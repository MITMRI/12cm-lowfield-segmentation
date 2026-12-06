# Design: hand and wrist segmentation

## Context

See proposal.md. No scans from our scanner yet; specs (field, resolution, slice thickness, sequences, FOV, image vs
k-space) due from the hardware team. 3 T sources are unconfirmed; the only labeled low-field set is the 0.2 T Esaote
database. The brain change uses the same evaluator and noise model, so methods carry over.

## Goals / Non-Goals

**Goals:** bones first; a labeling loop that scales without drawing every mask by hand; the same nnU-Net + noise model
pipeline as the brain.

**Non-Goals:** tendons, nerve, classification; a hand-specific architecture.

## Data flow

```
3 T hand/wrist volumes ──► AI drafts (TotalSegmentator / MedSAM2) ──► quality flags ──► human correction (subset / flagged)
                                                                                         │
                                                         masks + provenance ◄────────────┘
                                                                │
                    noise model apply/augment (hand profile) ◄──┘──► nnU-Net
                                                                       │
real low-field scans (12 cm, 0.2 T, 46 mT) + reference masks ──────────► evaluator (per site, per provenance)
```

## Decisions

1. **Bones before fluid:** bone is visible on every protocol and erosions are measured on it; fluid needs a
   fat-suppressed fluid-sensitive sequence we have not confirmed on our scanner.
2. **Promptable models for drafts, people for truth:** a chat model can't draw 3-D masks; scripts around
   TotalSegmentator / MedSAM2 can. Alternative (label everything by hand) rejected on time; alternative (trust drafts
   blindly) rejected — the agreement study decides.
3. **Atlas-placed prompts** after the first ~10 manually prompted volumes, to cut human time; per-bone prompt source
   recorded.
4. **2-D vs 3-D nnU-Net from slice thickness:** < 2 mm → 3-D full-res; ≥ 2 mm → 2-D or 3-D low-res, chosen on
   validation.
5. **Validation scans:** training-split people from the 0.2 T and 46 mT sets (and 12 cm when available); test people
   frozen per site before any training.
6. **Profiles:** stand-in profiles until our scans exist; when the 12 cm profile arrives, the chosen arm is retrained
   with it and reported separately.
7. **Fallbacks:** MedSAM2 fine-tuned on our masks; SynthSeg-style training from label maps only (needs no images).

## Risks / Trade-offs

- [No 3 T hand data obtainable] → our own IRB scans; label-map-only randomization.
- [Scanner too coarse for carpals] → merging rule; targets radius/ulna/whole carpus/effusion.
- [Stand-in scanners ≠ ours] → per-site reporting; switch the main test set to our scans when labeled.
- [Drafts biased toward the drafting model] → inter-rater study on volumes corrected from scratch for 2 of the 10.
- [Licensing] → terms recorded in the registry before use.

## Open Questions

- Field of view of the 12 cm scanner (one wrist or whole hand) — only changes which classes are present.
