# Cyberbullying7 final test evaluation

## Protocol

- One-time evaluation of two candidates frozen before test inference.
- No training, tuning, or candidate selection was performed on the test split.
- Only aggregate metrics, per-class results, and confusion matrices are exported; no test text or row-level predictions are saved.
- The prepared split fingerprint matched the saved audit, and the test CSV byte hash was unchanged during evaluation.
- No prior on-disk cyberbullying7 test-result marker was found before evaluation.

## Frozen-candidate test metrics

| Candidate | Accuracy | Macro-F1 | Weighted F1 | Macro precision | Macro recall |
|---|---:|---:|---:|---:|---:|
| Original TF-IDF + SVM | 0.7280 | 0.7104 | 0.7191 | 0.7140 | 0.7162 |
| 75% SVM + 25% HingRoBERTa | 0.7580 | 0.7359 | 0.7468 | 0.7380 | 0.7420 |

## Candidate definitions and validation freeze

- Original TF-IDF + SVM: `models/cyberbullying7/tfidf_svm/model.joblib`; validation macro-F1 0.8127.
- Fixed probability ensemble: 75% original TF-IDF + SVM and 25% HingRoBERTa-Mixed; validation macro-F1 0.8259.
- These validation scores were verified from the saved validation predictions before any test inference.
- The optimized SVM checkpoint from `experiments/cyberbullying7_svm_optimization/optimized_svm.joblib` was not loaded or evaluated.

### SVM experiment-version reconciliation

The 0.8127 candidate is the original tfidf_svm model artifact, not the separately optimized SVM artifact. Its loaded-model validation probabilities match the saved predictions and the optimization report's baseline entry.

## Per-class test results

| Candidate | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| Original TF-IDF + SVM | not_cyberbullying | 0.7586 | 0.8800 | 0.8148 | 200 |
| Original TF-IDF + SVM | age | 0.8529 | 0.8992 | 0.8755 | 129 |
| Original TF-IDF + SVM | gender | 0.7143 | 0.8156 | 0.7616 | 141 |
| Original TF-IDF + SVM | religion | 0.8209 | 0.8397 | 0.8302 | 131 |
| Original TF-IDF + SVM | mockery | 0.4565 | 0.3307 | 0.3836 | 127 |
| Original TF-IDF + SVM | abusive | 0.7857 | 0.5946 | 0.6769 | 148 |
| Original TF-IDF + SVM | offensive | 0.6090 | 0.6532 | 0.6304 | 124 |
| 75% SVM + 25% HingRoBERTa | not_cyberbullying | 0.7857 | 0.9350 | 0.8539 | 200 |
| 75% SVM + 25% HingRoBERTa | age | 0.8788 | 0.8992 | 0.8889 | 129 |
| 75% SVM + 25% HingRoBERTa | gender | 0.7764 | 0.8865 | 0.8278 | 141 |
| 75% SVM + 25% HingRoBERTa | religion | 0.8369 | 0.9008 | 0.8676 | 131 |
| 75% SVM + 25% HingRoBERTa | mockery | 0.4565 | 0.3307 | 0.3836 | 127 |
| 75% SVM + 25% HingRoBERTa | abusive | 0.7920 | 0.6689 | 0.7253 | 148 |
| 75% SVM + 25% HingRoBERTa | offensive | 0.6396 | 0.5726 | 0.6043 | 124 |

## Reproducibility

- Test examples: 1000
- Seed: 42
- Saved split SHA-256: `9f77c51d6f354a3aa6421325cac8f67992421d2c253fb9acd8b44c7922945c50`
- Test CSV SHA-256: `dc086037006c634e4dfbfdde653dfd383ac18be10d7b6aeb38de9e8a7bee6fb3`
- Test CSV unchanged: `True`

## Files

Metrics and per-class CSVs are in this directory. Each candidate has confusion-matrix CSV, PNG, and SVG files.
