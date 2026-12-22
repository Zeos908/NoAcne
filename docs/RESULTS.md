## Classifier results (synthetic data only)

GroupKFold by participant, 5 folds. Window = 2 s, stride 0.5 s. Decision: top non-benign class if its probability >= 0.7, else benign.

> **These numbers come from synthetic landmark data.** They show the pipeline works end to end, not how well it works on real people. Replace them with results from real clips before citing them.

### RandomForest baseline

| class | precision | recall | support |
|---|---|---|---|
| benign | 0.985 | 1.000 | 10764 |
| picking | 1.000 | 0.931 | 1459 |
| nail_biting | 0.999 | 0.953 | 1390 |
| hair | 1.000 | 0.999 | 1517 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | benign | picking | nail_biting | hair |
|---|---|---|---|---|
| benign | 10764 | 0 | 0 | 0 |
| picking | 99 | 1359 | 1 | 0 |
| nail_biting | 65 | 0 | 1325 | 0 |
| hair | 1 | 0 | 0 | 1516 |

### HistGradientBoosting (shipped)

| class | precision | recall | support |
|---|---|---|---|
| benign | 0.999 | 1.000 | 10764 |
| picking | 0.999 | 0.971 | 1459 |
| nail_biting | 0.971 | 0.998 | 1390 |
| hair | 1.000 | 0.999 | 1517 |

Confusion matrix (rows = true, columns = predicted):

| true \ pred | benign | picking | nail_biting | hair |
|---|---|---|---|---|
| benign | 10761 | 1 | 2 | 0 |
| picking | 4 | 1416 | 39 | 0 |
| nail_biting | 3 | 0 | 1387 | 0 |
| hair | 1 | 1 | 0 | 1515 |

### Held-out clip replay (full alert pipeline)

| clip label | clips | clips with an alert | should alert? |
|---|---|---|---|
| drinking | 96 | 0 (0%) | no |
| eating | 96 | 0 (0%) | no |
| glasses | 96 | 0 (0%) | no |
| hair | 96 | 96 (100%) | yes |
| nail_biting | 96 | 96 (100%) | yes |
| none | 96 | 0 (0%) | no |
| other_near_face | 96 | 0 (0%) | no |
| picking | 96 | 94 (98%) | yes |
| resting_chin | 96 | 0 (0%) | no |
| scratch | 96 | 0 (0%) | no |

## Nail biting and hair pulling: contact rules (synthetic replay)

Since the contact-rules change, nail biting and hair pulling no longer come from the classifier. The classifier's `nail_biting` and `hair` rows above are kept for reference only. Alerts now come from direct rules: a fingertip on the lips or a knuckle at the upper lip (nail), or any hand point in the hair (hair), held for about 1.5 s or 2 s (see README → How detection works).

Full-pipeline replay, picking/biting/pulling mode, 20 synthetic participants × 1 clip per label (12 s each), default sensitivity (nail biting at its more sensitive default, 1 s minimum contact):

| clip label | alerts (which behavior) | should alert? |
|---|---|---|
| picking | picking 13/20, nail 3/20, hair 3/20 | yes |
| nail_biting | nail 19/20 | yes |
| hair | hair 18/20, nail 1/20 | yes |
| resting_chin | nail 11/20 | no |
| scratch | nail 6/20 | no |
| drinking | nail 12/20 | no |
| other_near_face | hair 4/20, nail 6/20 | no |
| glasses, eating, none | none | no |

Picking clips that pick at the lips or at the hairline now alert as nail biting or hair pulling, because a fingertip on the lips or a hand in the hair takes priority over picking. A knuckle at the lip while the fingertips are clearly picking elsewhere stays picking. The rules are more sensitive than the classifier was, and in these crude synthetic poses a resting hand often puts the thumb or knuckles on the lips. Real-world false-alarm rates need real testing. The Sensitivity slider and *False alarm* feedback lengthen the required contact time.
