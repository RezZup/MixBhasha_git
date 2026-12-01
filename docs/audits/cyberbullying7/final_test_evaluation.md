# MixBhasha v5 — Cyberbullying7 final test evaluation

## Protocol and scope

- One-time evaluation of two candidates selected using validation data before test inference.
- No training, tuning, or candidate selection was performed on the test split.
- Test set: 1,000 examples; seed: 42; seven original MC-Hinglish1.0 categories.
- The saved split fingerprint matched the prepared data, the test CSV hash was unchanged, and the frozen model artifacts were unchanged.
- Only aggregate test metrics, per-class results, and confusion matrices are reported. No test texts or row-level predictions are included.
- The 75% SVM / 25% HingRoBERTa probability ensemble uses the original SVM artifact, not the separately optimized SVM checkpoint.

## Validation results — model selection

These are validation metrics, reported separately from the final test results. The fixed ensemble was selected using validation before the test was run.

| Frozen candidate | Validation accuracy | Validation macro-F1 |
|---|---:|---:|
| Original TF-IDF + SVM | 0.8203 | 0.8127 |
| 75% SVM + 25% HingRoBERTa | Not reported in the saved evaluation summary | **0.8259** |

The ensemble validation macro-F1 is 0.8259 (saved value 0.8259228). No validation per-class results or ensemble accuracy are claimed here because they are not included in the saved final-evaluation summary.

## Test results — frozen candidates

| Frozen candidate | Accuracy | Macro-F1 | Weighted F1 | Macro precision | Macro recall |
|---|---:|---:|---:|---:|---:|
| Original TF-IDF + SVM | 0.7280 | 0.7104 | 0.7191 | 0.7140 | 0.7162 |
| 75% SVM + 25% HingRoBERTa | **0.7580** | **0.7359** | **0.7468** | **0.7380** | **0.7420** |

### Validation-to-test change

| Frozen candidate | Validation macro-F1 | Test macro-F1 | Change |
|---|---:|---:|---:|
| Original TF-IDF + SVM | 0.8127 | 0.7104 | **−0.1023** (−10.23 percentage points) |
| 75% SVM + 25% HingRoBERTa | 0.8259 | 0.7359 | **−0.0900** (−9.00 percentage points) |

For the original SVM, validation accuracy was 0.8203 and test accuracy was 0.7280, a decrease of 0.0923 (9.23 percentage points). Ensemble validation accuracy was not present in the saved summary, so no accuracy change is inferred for it. The sizable macro-F1 gaps are an important generalization warning; the test results must not be used to retune these candidates.

## Per-class test results

| Class | Support | SVM precision | SVM recall | SVM F1 | Ensemble precision | Ensemble recall | Ensemble F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| not_cyberbullying | 200 | 0.7586 | 0.8800 | 0.8148 | 0.7857 | 0.9350 | 0.8539 |
| age | 129 | 0.8529 | 0.8992 | 0.8755 | 0.8788 | 0.8992 | 0.8889 |
| gender | 141 | 0.7143 | 0.8156 | 0.7616 | 0.7764 | 0.8865 | 0.8278 |
| religion | 131 | 0.8209 | 0.8397 | 0.8302 | 0.8369 | 0.9008 | 0.8676 |
| mockery | 127 | 0.4565 | 0.3307 | 0.3836 | 0.4565 | 0.3307 | 0.3836 |
| abusive | 148 | 0.7857 | 0.5946 | 0.6769 | 0.7920 | 0.6689 | 0.7253 |
| offensive | 124 | 0.6090 | 0.6532 | 0.6304 | 0.6396 | 0.5726 | 0.6043 |

**Weak classes:** Mockery is the clearest failure for both candidates: recall is 0.3307 and F1 is 0.3836, with only 42 of 127 mockery examples correctly classified by either model. The ensemble does not improve this class. Offensive remains difficult as well: ensemble F1 falls from 0.6304 to 0.6043 and recall from 0.6532 to 0.5726, despite higher precision. Abusive recall improves from 0.5946 to 0.6689, but remains below 0.70.

## Confusion matrices

Rows are true labels and columns are predicted labels. Column IDs map to classes as follows: 0 `not_cyberbullying`, 1 `age`, 2 `gender`, 3 `religion`, 4 `mockery`, 5 `abusive`, 6 `offensive`.

### Original TF-IDF + SVM

| True class | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| not_cyberbullying | 176 | 4 | 6 | 2 | 3 | 0 | 9 |
| age | 0 | 116 | 3 | 1 | 5 | 0 | 4 |
| gender | 7 | 5 | 115 | 2 | 3 | 1 | 8 |
| religion | 2 | 2 | 4 | 110 | 1 | 6 | 6 |
| mockery | 26 | 6 | 17 | 5 | 42 | 15 | 16 |
| abusive | 13 | 1 | 9 | 11 | 17 | 88 | 9 |
| offensive | 8 | 2 | 7 | 3 | 21 | 2 | 81 |

### 75% SVM + 25% HingRoBERTa

| True class | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| not_cyberbullying | 187 | 2 | 4 | 2 | 2 | 0 | 3 |
| age | 0 | 116 | 4 | 1 | 4 | 0 | 4 |
| gender | 4 | 4 | 125 | 2 | 2 | 0 | 4 |
| religion | 1 | 2 | 2 | 118 | 1 | 3 | 4 |
| mockery | 28 | 4 | 16 | 4 | 42 | 16 | 17 |
| abusive | 10 | 1 | 5 | 12 | 13 | 99 | 8 |
| offensive | 8 | 3 | 5 | 2 | 28 | 7 | 71 |

## Reproducibility

- Dataset: MC-Hinglish1.0, all seven categories; test examples: 1,000.
- Saved split SHA-256: `9f77c51d6f354a3aa6421325cac8f67992421d2c253fb9acd8b44c7922945c50`
- Test CSV SHA-256: `dc086037006c634e4dfbfdde653dfd383ac18be10d7b6aeb38de9e8a7bee6fb3`
- Test CSV unchanged during evaluation: yes.
- Frozen candidates: original `tfidf_svm`; fixed probability average with weights 0.75 `tfidf_svm` and 0.25 `hing_roberta_mixed`.
- Validation values were verified from saved validation predictions before test inference. The separately optimized SVM artifact was excluded.

These results are one final evaluation of the frozen candidates. Per-class weaknesses and the validation-to-test drop should inform a future training-only investigation; they do not justify changes based on test examples or labels.
