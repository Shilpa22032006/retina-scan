# Weakness note (improved DR model, locked test set, 733 images)

The chosen model (ensemble, validation macro F1 0.750) was scored once on the
locked 733-image test set.

## Real test result

- Accuracy 80.35% (target 85%: not reached)
- Macro F1 0.650 (target 0.75: not reached)
- Weighted F1 0.803, QWK 0.864
- Baseline (old saved model, same 733 images): accuracy 72.31%, macro F1 0.56.
  So the new model is clearly better than the baseline (+8.0 accuracy points,
  +0.09 macro F1), but the 85% / 0.75 goals were not reached.

## Where the errors are (per class, test set)

| class | n | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| No DR | 361 | 0.959 | 0.967 | 0.963 |
| Mild | 74 | 0.511 | 0.622 | 0.561 |
| Moderate | 200 | 0.758 | 0.750 | 0.754 |
| Severe | 39 | 0.425 | 0.436 | 0.430 |
| Proliferative DR | 59 | 0.659 | 0.458 | 0.540 |

- No DR is near-perfect. Almost all error is on the four disease grades.
- Severe is the weakest grade (F1 0.430). Only 39 test images; 17 of 39 are
  found, 11 go to Moderate and 8 to Proliferative. The model misses the
  middle case and also over-calls it (precision 0.425).
- Proliferative recall is 0.458 (27 of 59). 18 of 59 go to Moderate and 8 to
  Mild. The model tends to stop at the Moderate grade.
- Mild precision is 0.511. Many Moderate cases are called Mild (24 of 200),
  so Mild is over-predicted.
- Neighbour errors are the norm: errors are mostly one grade apart. That is
  why QWK (0.864) and weighted F1 (0.803) look much better than macro F1.

## Optimism gap

- Validation (440 images) accuracy 86.1%, macro F1 0.750, Severe recall 0.652.
- Test (733 images) accuracy 80.35%, macro F1 0.650, Severe recall 0.436.
- The validation numbers are about 5-6 points higher than test. The gap is
  large. The validation set is small (440, only 23 Severe, 35 Proliferative),
  so one or two images move the metric a lot. Treat the test numbers as the
  honest estimate.

## Selection finding

- The protocol chose the ensemble on validation (macro F1 0.750).
- On test, the single best model E2 (EfficientNetB0, 384, CLAHE) scored a bit
  higher: accuracy 80.63%, macro F1 0.680, Severe recall 0.590.
- The difference (0.28 accuracy points, 0.03 macro F1) is small and within
  noise for 733 images. Per the protocol, the ensemble remains the reported
  result. Do not re-pick on test: that would make the test set a validation
  set.

## Limits (honest scope)

- One dataset only (APTOS 2019, 3662 labelled images). No external data.
- Images with poor quality, low contrast or camera artefacts were not tested.
- No patient-level grouping in the split; the same patient could appear in
  different sets (APTOS 2019 ids are not linked to patients in the public
  train labels).
- The saved baseline chose its best epoch on the 733 images that are now the
  test set, so baseline numbers are slightly optimistic. The improved models
  never saw these images before the single final scoring.
- This is an educational screening-support prototype, not a diagnosis.
  Disclaimer: "Educational screening-support prototype. Not a medical
  diagnosis. Please consult a qualified doctor."
