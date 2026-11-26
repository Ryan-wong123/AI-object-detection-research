# InlayFake: Week 4 progress (started 27 Nov 2026)

Last updated 27 Nov 2026 · Ryan Wong

Briefing for the project professor. Branch `week-4-robustness-openimages`. GPU stages run on the
RTX 4070 laptop (8 GB). Week 3 was merged into `main` on 27 Nov (the author reviewed the
C2/C3/C4 edits; work was paused 27 Oct to 27 Nov; there is no submission deadline any more).

**Goal for the week (PRD §8):** crop classifier L3; composed detector + origin systems (joint AP,
calibration, abstention); robustness and the Open Images held-out domain (H4); origin-aware VLM
prompts and caption evaluation (H5); figures.

## Plan

| Step | What | Where |
|---|---|---|
| 1 | L3: CLIP ViT-L/14 features (saved in week 3) + logistic regression on object crops, fit on train | CPU |
| 2 | `compose` + joint AP, ECE/Brier, risk–coverage with abstention (thresholds on val) | CPU |
| 3 | `postproc` (JPEG 95/75/50, 0.5× resize, blur σ=1, screenshot) then detectors and forensics on the derived images | GPU |
| 4 | Open Images adapter: sample about 100 photos, C1–C4 with SDXL, run everything, test only | GPU |
| 5 | Origin-aware VLM prompts; caption evaluation | GPU |

## Done

Nothing yet. No week-4 result exists.

## Results

[[TBD: results as runs finish]]

## Next steps

1. Step 1 (L3 crop classifier).

## To discuss

- How many C2/C3/C4 edits the author rejected in the review [[TBD]]; whether any were regenerated.
