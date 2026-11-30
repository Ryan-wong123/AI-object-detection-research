# InlayFake: Week 4 (started 27 Nov 2026)

27 Nov 2026 · last updated 1 Dec 2026 · Ryan Wong

Week 4 adds the L3 crop classifier, composed detector + origin systems (joint AP, calibration,
abstention), robustness tests, the Open Images held-out domain (H4) and the origin-aware VLM
prompts (H5). Week 3 is merged into `main`.

## Done this week

L3 crop classifier written and run on CPU (CLIP features from week 3; `tests/test_crop_classifier.py`). Composed systems (detector + origin score on the predicted box): `compose` stage, calibration, joint AP and abstention, run on all four detectors. Robustness: derived test set (JPEG 95/75/50, x0.5, blur, screenshot), all stages re-run. Open Images adapter written; 100 photographs downloaded and converted (six insertable classes: the validation masks have none for chair, bench, umbrella, potted plant); generation started, no results yet.

## Results

Per object, test split (90 AI vs 2,580 real objects), run task3_detection_natural: L3 AUROC 0.976
[0.959, 0.988] against real objects, but 0.782 [0.727, 0.838] against real objects pasted into the
same boxes (0.881 [0.838, 0.923] when pastes are training negatives). 249 training positives, one
generator. C2 sham-box rate [[TBD]].

Composed systems (test, run task3_detection_natural): joint origin-aware AP 0.47-0.55 with L3 vs
0.31 without origin information; ECE 0.009-0.015; photographed objects called AI 0.0-0.3%, AI
objects found called AI 60-90%, pasted real objects called AI 12-32%. Abstention at <= 1% risk keeps
97-98% and mainly withholds AI claims (the 1% target replaced a non-binding 5% after the first run).

Robustness (test, run task4_robustness; thresholds fitted on clean val): L3 AUROC 0.976 -> 0.89-0.96
(0.908 JPEG 50, 0.891 x0.5); TruFor 0.907 -> 0.61-0.81; L3 TPR at 5% FPR 0.933 -> 0.511 at JPEG 50.
Composed systems call only 2-27% of found AI objects AI at JPEG 50 (60-90% clean): the ranking
mostly survives, the decision threshold does not. No augmentation training tried.

Open Images (97 photographs, 77 verified AI objects, six classes; run task4_openimages, nothing fitted
there): L3 AUROC 0.892 [0.853, 0.924] vs 0.967 on COCO (intervals overlap; COCO has only 10 AI objects in
these classes), TruFor 0.880 vs 0.947, UnivFD 0.751 vs 0.738. The COCO-val threshold falsely accuses
16.5% of real objects vs 5.0% on COCO. Methods transfer, thresholds do not. One hand-crafted score rises
unexplained (source-format shortcut untested).

Origin-aware VLM prompts (H5, negative; run task3_detection_natural): the evidence alone (L3 p >= 0.5) calls
50.0% [40.0, 60.0] of the 90 AI objects AI, 0.0% of 567 real and 8.9% of pasted objects. Qwen2.5-VL given the same
probabilities calls only 3.3% [0.0, 7.8] AI (1.1% without evidence) and 60.0% photographed: the small VLM ignores
the evidence. One model, one prompt.

L3 sham-box rate: 66.7% [56.7, 76.7] of repainted-background boxes flagged at the same threshold
(88.9% of the AI objects' boxes): L3 partly detects editing, not only AI objects (run task3_detection_natural).

## Next

Review count of rejected edits; push branches; paper pass.
