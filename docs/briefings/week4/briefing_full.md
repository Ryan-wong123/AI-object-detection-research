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

### 1. L3 crop classifier (27 Nov, run `task3_detection_natural`)

New CPU stage `cropcls`: logistic regression on the CLIP crop features saved in week 3, fit on the
train split (249 AI objects), C chosen on val; two variants (pasted objects as extra negatives or
not). 1:38 on CPU. Tests in `tests/test_crop_classifier.py`.

## Results

| Item | Value |
|---|---|
| L3 AUROC, AI vs real objects (test, 90 vs 2,580) | 0.976 [0.959, 0.988]; 0.979 [0.963, 0.992] with pasted objects as training negatives <!-- run:task3_detection_natural, cropcls 2026-11-26T16:52:43Z, file:paper/results/task3_h3_origin.csv --> |
| L3 AUROC vs C3 pasted real objects | 0.782 [0.727, 0.838]; 0.881 [0.835, 0.926] with pastes in training <!-- same --> |
| L3 false accusation at the val 80%-TPR threshold | 4.1% / 4.2% of real objects; 58.9% / 37.8% of pasted objects <!-- same --> |
| L3 C2 sham-box flag rate | [[TBD: needs crop features of the edit boxes]] |

Caveat: 249 training positives, one generator (SDXL), best C at the edge of the grid.

## Next steps

1. Step 2: composed systems (joint AP, calibration, abstention).

## To discuss

- How many C2/C3/C4 edits the author rejected in the review [[TBD]]; whether any were regenerated.
