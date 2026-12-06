# Design: hand and wrist segmentation

## Context

See proposal.md. No scans from our scanner yet; scanner specs (field, resolution, sequences, field of view) are due
from the hardware team. Candidate 3 T sources: PIANO (200 volumes, release unconfirmed), 3 T/7 T wrist study authors,
our own IRB scans. Low-field stand-ins: 0.2 T Esaote (labeled), Leiden 46 mT.

## Goals / Non-Goals

**Goals:** bones first, a labeling loop that scales without labeling everything by hand, the same nnU-Net + noise
model pipeline as the brain change.

**Non-Goals:** tendons, nerve, classification; a hand-specific architecture.

## Decisions

1. **Bones before fluid.** Bone is visible on every protocol and erosions are measured on it; fluid needs a
   fat-suppressed fluid-sensitive sequence we have not confirmed.
2. **Promptable models for drafts, people for truth.** A chat model cannot draw 3-D masks; scripts around
   TotalSegmentator / MedSAM2 can. Prompts placed by a person or from a registered bone atlas. Alternative: label
   everything manually; rejected on time.
3. **3-D vs 2-D nnU-Net decided by slice thickness** once the scanner specs arrive (thin → 3-D full-res, thick → 2-D).
4. **Noise profile from stand-ins until our scans exist,** then refit (see add-noise-generation-model); results
   always reported per scanner.
5. **Fallbacks:** MedSAM2 fine-tuned on our masks; SynthSeg-style training from label maps only.

## Risks / Trade-offs

- [No 3 T hand data obtainable] → our own IRB scans; label-map-only randomization needs no images.
- [Scanner too coarse for carpals] → merge classes (spec rule), target radius/ulna/whole carpus/effusion.
- [Stand-in scanners ≠ ours] → per-scanner reporting; switch test set to our scans when labeled.
- [Licensing] → record terms per dataset before use.

## Open Questions

- Field of view of the 12 cm scanner (one wrist or whole hand) — changes only which classes are present.
