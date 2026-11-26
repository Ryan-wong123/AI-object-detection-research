# InlayFake: Week 4 (started 27 Nov 2026)

27 Nov 2026 · Ryan Wong

Week 4 adds the L3 crop classifier, composed detector + origin systems (joint AP, calibration,
abstention), robustness tests, the Open Images held-out domain (H4) and the origin-aware VLM
prompts (H5). Week 3 is merged into `main`.

## Done this week

L3 crop classifier written and run on CPU (CLIP features from week 3; `tests/test_crop_classifier.py`).

## Results

Per object, test split (90 AI vs 2,580 real objects), run task3_detection_natural: L3 AUROC 0.976
[0.959, 0.988] against real objects, but 0.782 [0.727, 0.838] against real objects pasted into the
same boxes (0.881 [0.835, 0.926] when pastes are training negatives). 249 training positives, one
generator. C2 sham-box rate [[TBD]].

## Next

Composed systems: joint AP, calibration, abstention.
