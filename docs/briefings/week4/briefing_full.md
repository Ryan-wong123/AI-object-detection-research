# InlayFake: Week 4 progress (started 27 Nov 2026)

Last updated 1 Dec 2026 · Ryan Wong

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

### 2. Composed systems (27 Nov, run `task3_detection_natural`)

New stage `compose` (GPU, CLIP features of the crops at the four detectors' predicted boxes, about
10 min in total) and `scripts/evaluate_compose.py` (CPU): L3 score on each box, Platt calibration and
abstention threshold fitted on val, metrics on test: joint origin-aware AP, ECE, Brier, risk-coverage.

### 3. Robustness to post-processing (27 Nov, runs `task4_robustness`, `task3_detection_natural`)

New stage `postproc` builds a derived test-only benchmark (2,274 images; JPEG 95/75/50, x0.5 resize,
blur, screenshot); detectors, forensics and composed systems are re-run on it, with every threshold,
weight and calibration fitted on clean val (`scripts/evaluate_robustness.py`, about 2 h on CPU).

### 4. Open Images held-out domain (30 Nov - 1 Dec)

New stage `openimages` converts about 100 Open Images validation photos to COCO format so the
existing stages run unchanged (masks to instances, unmasked boxes and unverified classes to ignore
regions, Person labelled but never inserted). Tested on synthetic files (`tests/test_openimages.py`).
Downloaded (131 MB) and converted: 100 photographs, 152 labelled instances, 21 ignore boxes. The validation masks cover only six of the ten classes (bottle, cup, vase, dog, backpack, clock; none for chair, bench, umbrella, potted plant), so the held-out set has six insertable classes. The SDXL run (`plan`, `insert`, `detect`, `forensics`, `compose`) was started on 30 Nov; no Open Images numbers yet.

## Results

| Item | Value |
|---|---|
| L3 AUROC, AI vs real objects (test, 90 vs 2,580) | 0.976 [0.959, 0.988]; 0.979 [0.959, 0.992] with pasted objects as training negatives <!-- run:task3_detection_natural, cropcls 2026-11-26T16:52:43Z, file:paper/results/task3_h3_origin.csv --> |
| L3 AUROC vs C3 pasted real objects | 0.782 [0.727, 0.838]; 0.881 [0.838, 0.923] with pastes in training <!-- same --> |
| L3 false accusation at the val 80%-TPR threshold | 4.1% / 4.2% of real objects; 58.9% / 37.8% of pasted objects <!-- same --> |
| L3 C2 sham-box flag rate (80%-TPR threshold) | 66.7% [56.7, 76.7]; 64.4% [54.4, 74.4] with pasted negatives; the AI objects' own boxes 88.9% / 87.8% <!-- run:task3_detection_natural, cropcls (edit_box_rows) + evaluate_origin 2026-12-01, file:paper/results/task3_h3_origin.csv --> |

Caveat: 249 training positives, one generator (SDXL), best C at the edge of the grid. L3 also flags
repainted background (sham boxes), so part of its signal is editing, not AI objects.

| Composed systems, test (L3 on predicted boxes) | Value |
|---|---|
| Joint origin-aware AP, with L3 / with no origin information | 0.472-0.548 / 0.307-0.318 over the four detectors; best Grounding DINO + L3 (pasted negatives) 0.548 [0.482, 0.575]; CIs overlap across detectors <!-- run:task3_detection_natural, evaluate_compose 2026-11-26T18:08:08Z, file:paper/results/task4_composed.csv --> |
| Calibration over detections that find an object | ECE 0.009-0.015, Brier 0.009-0.015 <!-- same --> |
| Photographed / AI / pasted real objects called AI | 0.0-0.3% / 60-90% / 12-32% (28-48 pasted, 30-63 AI objects found per detector) <!-- same --> |
| Abstention at <= 1% selective risk (val threshold) | coverage 97-98%; AI objects called AI fall to 23-72% <!-- same --> |

| Robustness (test, thresholds fitted on clean val) | Value |
|---|---|
| L3 AUROC clean / JPEG 95 / 75 / 50 / x0.5 / blur / screenshot | 0.976 / 0.975 / 0.949 / 0.908 / 0.891 / 0.909 / 0.961 <!-- run:task4_robustness, evaluate_robustness 2026-11-26T22:40:50Z, file:paper/results/task4_robust_origin.csv --> |
| TruFor region-mean AUROC, same order | 0.907 / 0.907 / 0.807 / 0.763 / 0.608 / 0.641 / 0.808 <!-- same --> |
| L3 TPR at val 5% FPR, same order | 0.933 / 0.922 / 0.767 / 0.511 / 0.800 / 0.667 / 0.967 <!-- same --> |
| AI objects called AI (composed), clean vs JPEG 50 | 60-90% vs 2-27% over four detectors and two L3 variants <!-- file:paper/results/task4_robust_composed.csv --> |
| Joint AP (composed), clean vs JPEG 50 / x0.5 | 0.47-0.55 vs 0.40-0.44 / 0.37-0.42 <!-- same --> |
| ECE across variants | 0.007-0.048 (dominated by photographed detections; hides the recall drop) <!-- same --> |

Robustness finding: rankings mostly survive, thresholds do not (scores shift, systems go silent under
JPEG; more false accusations under resize). TruFor loses most. No augmentation training tried; C2
sham boxes not in the derived set.

Note: the abstention target was 5% in the first run and did not bind (full-coverage risk 1-2%);
it was changed to 1% after seeing that, and the paper says so. Results are conditional on detection
and the pasted-object counts are small.

### Open Images results (held-out source domain)

97 photographs, 77 with a verified SDXL edit, six classes. Nothing fitted on Open Images; COCO test
restricted to the same classes (only 10 AI objects there, wide intervals).

| Item | COCO (six classes) | Open Images |
|---|---|---|
| L3 AUROC (photographed negatives) | 0.967 [0.892, 0.999] | 0.892 [0.853, 0.924] <!-- run:task4_openimages, evaluate_ood 2026-11-30T16:17:06Z, files:paper/results/task4_ood_*.csv --> |
| TruFor region-mean AUROC | 0.948 [0.869, 0.992] | 0.881 [0.843, 0.909] <!-- same --> |
| UnivFD crop AUROC | 0.738 | 0.751 <!-- same --> |
| L3 false accusation at val 80%-TPR threshold | 5.0% [1.0, 11.7] | 16.5% [11.5, 22.7] <!-- same --> |
| Composed: photographed / AI found called AI | 0.0% / 3-7 objects | 0.0-1.2% / 54-67% <!-- same --> |

Finding: methods and ranking transfer, val-fitted thresholds do not (as for post-processing). The AUROC
drop is not shown to be significant (intervals overlap). The JPEG-bag score rises (0.587 to 0.817) with
77% false accusation; a source-format shortcut is a candidate, not tested. Detector AP is higher on
Open Images (label set), no conclusion on detector robustness. Limits: six classes, one generator, no
label audit.

### Origin-aware VLM prompts (H5): negative

Prompt, evidence code and a CPU reference are written; Qwen2.5-VL was run on the laptop GPU
(270 images, about 30 min).
Evidence = the L3 crop classifier's calibrated probability for each detector box (Platt fitted on val
only); Florence-2 cannot follow the instruction and stays on plain and grounded.

| Item (test, 90 photographs; run task3_detection_natural) | Value |
|---|---|
| Evidence only (no model, p >= 0.5): AI objects called AI | 50.0% [40.0, 60.0]; 18.9% called photographed; 31.1% not found <!-- file:paper/results/task3_vlm_objects.csv --> |
| Evidence only: unedited real objects / pasted objects called AI | 0.0% (n=567) / 8.9% [3.3, 15.6] (n=90) <!-- same --> |
| Qwen2.5-VL with evidence: AI objects called AI / photographed | 3.3% [0.0, 7.8] / 60.0% (grounded without evidence: 1.1% / 55.6%) <!-- run:task3_detection_natural, vlm (qwen25vl origin_aware, 2026-12-01) + evaluate_origin, file:paper/results/task3_vlm_objects.csv, task3_vlm_images.csv --> |
| Qwen2.5-VL with evidence: real / pasted objects called AI | 0.2% (n=567) / 3.3% (n=90) <!-- same --> |

The VLM does not use the evidence: far below the 50.0% of the reference, and no fewer false-real claims. H5 is not supported in this form (one small 4-bit VLM, one prompt).

Figure 3 (`paper/figures/fig3_perturbation.png`) and the results pages are done:
`docs/results/week4_summary/` (tables read from `paper/results/`) and `docs/results/week4_open_images/`
(Open Images photographs with detector boxes); both are tabs of `docs/index.html`. The summary page
also has an image comparison (section 6): each photograph's C1, C3 and C4 versions with every object
boxed by the system's AI / photographed call, the probability, Qwen's call and the ground truth.

## Next steps

1. The number of edits rejected in the author's review (`[[TBD]]`); push the branches; paper pass.

## To discuss

- How many C2/C3/C4 edits the author rejected in the review [[TBD]]; whether any were regenerated.
