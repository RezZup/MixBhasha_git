"""One-time, leakage-controlled test evaluation of frozen cyberbullying7 candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tools"))
import mixbhasha_core as core
import evaluate_ensemble

TASK = "cyberbullying7"
SEED = 42
CLASSES = list(core.LABELS[TASK])
SVM_NAME = "tfidf_svm"
ROBERTA_NAME = "hing_roberta_mixed"
ORIGINAL_SVM_VALIDATION_F1 = 0.8127
ENSEMBLE_VALIDATION_F1 = 0.8259
ENSEMBLE_WEIGHTS = {SVM_NAME: 0.75, ROBERTA_NAME: 0.25}
DEFAULT_ROOT = Path("/content/drive/MyDrive/MixBhasha_V5_seed42")
OUTPUT_RELATIVE = Path("experiments") / "cyberbullying7_final_test"
OPTIMIZATION_RELATIVE = Path("experiments") / "cyberbullying7_svm_optimization"
OUTPUT_FILES = {
    "final_evaluation.json",
    "final_evaluation.md",
    "final_metrics.csv",
    "final_per_class_metrics.csv",
    "confusion_matrix_original_tfidf_svm.csv",
    "confusion_matrix_ensemble_svm_75_hing_roberta_25.csv",
    "confusion_matrix_original_tfidf_svm.png",
    "confusion_matrix_original_tfidf_svm.svg",
    "confusion_matrix_ensemble_svm_75_hing_roberta_25.png",
    "confusion_matrix_ensemble_svm_75_hing_roberta_25.svg",
    ".evaluation_started.lock",
}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_manifest(paths: list[Path]) -> dict[str, str]:
    manifest: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            manifest[str(path.resolve())] = _hash_file(path)
        elif path.is_dir():
            for child in sorted(item for item in path.rglob("*") if item.is_file()):
                manifest[str(child.resolve())] = _hash_file(child)
        else:
            raise FileNotFoundError(f"Missing frozen model artifact: {path}")
    return manifest


def _check_evaluate_once(value: bool) -> None:
    if value is not True:
        raise RuntimeError("Set EVALUATE_ONCE=True explicitly to authorize test inference.")


def _check_no_prior_test_result(root: Path) -> None:
    prior_results = [
        root / "results" / f"{TASK}_locked_test.json",
        root / "private_analysis" / f"{TASK}_test_errors_PRIVATE.csv",
    ]
    found = [str(path) for path in prior_results if path.exists()]
    if found:
        raise RuntimeError(
            "Existing cyberbullying7 test-evaluation artifacts mean this holdout "
            f"cannot be treated as untouched: {found}"
        )


def _validate_project_data(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    audit_path = root / "results" / "data_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing saved data audit: {audit_path}")
    audit = _read_json(audit_path)
    task_audit = audit.get(TASK)
    if not isinstance(task_audit, dict):
        raise ValueError(f"{audit_path} has no {TASK!r} entry.")
    split_fingerprint = evaluate_ensemble._validate_fingerprint(
        task_audit.get("split_sha256"),
        f"{audit_path} {TASK}",
    )

    required_splits = ("train", "val", "test")
    split_paths = {
        split: root / "data" / f"{TASK}_{split}.csv" for split in required_splits
    }
    for split, path in split_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared {split} split: {path}")
    test_path = split_paths["test"]
    test_file_hash_before = _hash_file(test_path)

    data = core.load_prepared(root, [TASK], splits=required_splits)[TASK]
    for split, frame in data.items():
        if not {"text", "label"}.issubset(frame.columns):
            raise ValueError(f"{split} split must contain 'text' and 'label' columns.")
        if frame.empty:
            raise ValueError(f"{split} split is empty.")
        labels = frame["label"].to_numpy(dtype=int)
        if not set(labels.tolist()).issubset(set(range(len(CLASSES)))):
            raise ValueError(f"{split} labels fall outside the seven-class mapping.")
    observed_fingerprint = core.fingerprint(data)
    if observed_fingerprint.lower() != split_fingerprint:
        raise RuntimeError(
            "Prepared train/validation/test data do not match the saved split "
            "fingerprint; refusing to evaluate."
        )

    prior_text_audit_path = root / "reports" / "training_audit" / "training_data_audit.json"
    prior_test_text_hash = None
    if prior_text_audit_path.is_file():
        prior_text_audit = _read_json(prior_text_audit_path)
        prior_test_text_hash = (
            prior_text_audit.get("reproducibility", {}).get("test_text_sha256")
        )
        if not isinstance(prior_test_text_hash, str):
            raise ValueError(
                f"{prior_text_audit_path} has no reproducibility.test_text_sha256."
            )
        current_test_text_hash = _stable_text_digest(data["test"]["text"])
        if current_test_text_hash != prior_test_text_hash:
            raise RuntimeError(
                "The prepared test text differs from the saved training-data audit."
            )

    return (
        data["val"].reset_index(drop=True),
        data["test"].reset_index(drop=True),
        split_fingerprint,
        test_file_hash_before,
    )


def _stable_text_digest(values: pd.Series) -> str:
    digest = hashlib.sha256()
    for value in values.astype(str):
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _verify_validation_freeze(
    root: Path,
    validation: pd.DataFrame,
    saved_probabilities: dict[str, np.ndarray],
    optimization_context: dict[str, Any],
    split_fingerprint: str,
) -> tuple[Any, dict[str, Any]]:
    optimization_report_path = root / OPTIMIZATION_RELATIVE / "optimization_report.json"
    if not optimization_report_path.is_file() or not optimization_context.get("available"):
        raise FileNotFoundError(
            "Cannot reconcile the SVM experiment-version mismatch: the saved "
            f"optimization report is missing at {optimization_report_path}."
        )

    original_model_dir = root / "models" / TASK / SVM_NAME
    metadata_path = original_model_dir / "validated.json"
    model_path = original_model_dir / "model.joblib"
    prediction_path = original_model_dir / "validation_probabilities.npz"
    for path in (metadata_path, model_path, prediction_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing original SVM artifact: {path}")

    model_record = _read_json(metadata_path)
    metadata = model_record.get("meta")
    if not isinstance(metadata, dict):
        raise ValueError(f"{metadata_path} has no meta record.")
    if (
        metadata.get("task") != TASK
        or metadata.get("model") != SVM_NAME
        or metadata.get("seed") != SEED
        or metadata.get("split_sha256") != split_fingerprint
    ):
        raise RuntimeError(
            "Original SVM metadata does not match the frozen task, seed, and data split."
        )

    optimization_report = _read_json(optimization_report_path)
    _verify_original_svm_artifact_hashes(
        optimization_report,
        [model_path, metadata_path, prediction_path],
    )
    saved_baseline_f1 = optimization_context.get("original_svm_macro_f1")
    if saved_baseline_f1 is None or round(float(saved_baseline_f1), 4) != ORIGINAL_SVM_VALIDATION_F1:
        raise RuntimeError(
            "The optimization report's original-baseline validation F1 does not "
            f"round to {ORIGINAL_SVM_VALIDATION_F1:.4f}."
        )

    with np.load(prediction_path, allow_pickle=False) as archive:
        if not {"probs", "labels"}.issubset(archive.files):
            raise ValueError(f"{prediction_path} must contain probs and labels.")
        saved_labels = np.asarray(archive["labels"], dtype=int)
        saved_svm_probabilities = evaluate_ensemble.validate_probabilities(
            np.asarray(archive["probs"], dtype=float),
            len(validation),
            "original SVM validation predictions",
        )
    if not np.array_equal(saved_labels, validation["label"].to_numpy(dtype=int)):
        raise RuntimeError("Original SVM validation labels differ in order or value.")
    if not np.allclose(
        saved_svm_probabilities,
        saved_probabilities[SVM_NAME],
        rtol=0.0,
        atol=1e-7,
    ):
        raise RuntimeError("SVM validation artifact differs from the aligned saved predictions.")

    # Load and check the original v5 model only; the optimized_svm.joblib artifact
    # is intentionally excluded from both frozen candidates.
    svm_model = core.load_model(root, TASK, SVM_NAME)
    evaluate_ensemble.verify_model_class_order(SVM_NAME, svm_model)
    current_svm_probabilities = np.asarray(
        core.predict_loaded(svm_model, validation),
        dtype=float,
    )
    current_svm_probabilities = evaluate_ensemble.validate_probabilities(
        current_svm_probabilities,
        len(validation),
        "original SVM model validation inference",
    )
    if not np.allclose(
        current_svm_probabilities,
        saved_svm_probabilities,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError(
            "Original SVM model inference does not match its saved validation "
            "probabilities; the SVM experiment version is ambiguous."
        )

    validation_labels = validation["label"].to_numpy(dtype=int)
    _, validation_predictions, _ = evaluate_ensemble.build_candidate_predictions(
        saved_svm_probabilities,
        saved_probabilities[ROBERTA_NAME],
    )
    svm_validation_metrics, _, _ = evaluate_ensemble.evaluate_predictions(
        validation_labels,
        validation_predictions[SVM_NAME],
    )
    ensemble_validation_metrics, _, _ = evaluate_ensemble.evaluate_predictions(
        validation_labels,
        validation_predictions["ensemble_svm_75_roberta_25"],
    )
    _require_frozen_validation_score(
        SVM_NAME, svm_validation_metrics["macro_f1"], ORIGINAL_SVM_VALIDATION_F1
    )
    _require_frozen_validation_score(
        "ensemble_svm_75_roberta_25",
        ensemble_validation_metrics["macro_f1"],
        ENSEMBLE_VALIDATION_F1,
    )

    recorded_model_metrics = model_record.get("metrics", {})
    recorded_svm_f1 = recorded_model_metrics.get("macro_f1")
    if recorded_svm_f1 is not None and not np.isclose(
        float(recorded_svm_f1),
        float(svm_validation_metrics["macro_f1"]),
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError("Original SVM metadata metrics disagree with its saved predictions.")
    optimization_baseline_metrics = (
        optimization_report.get("validation_metrics", {}).get("baseline", {})
    )
    report_svm_f1 = optimization_baseline_metrics.get("macro_f1")
    if report_svm_f1 is None or not np.isclose(
        float(report_svm_f1),
        float(svm_validation_metrics["macro_f1"]),
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError(
            "The SVM optimization report's baseline does not match the original "
            "model's verified validation predictions."
        )
    return svm_model, {
        "resolved": True,
        "candidate_used": "models/cyberbullying7/tfidf_svm/model.joblib",
        "optimization_report": str(optimization_report_path),
        "original_svm_artifact_sha256": {
            path.name: _hash_file(path)
            for path in (model_path, metadata_path, prediction_path)
        },
        "optimization_report_baseline_f1": float(report_svm_f1),
        "original_model_metadata": metadata,
        "original_validation_f1": float(svm_validation_metrics["macro_f1"]),
        "saved_validation_probabilities_match_model": True,
        "optimized_svm_artifact_used": False,
        "optimized_svm_artifact_excluded": str(
            root / OPTIMIZATION_RELATIVE / "optimized_svm.joblib"
        ),
        "resolution": (
            "The 0.8127 candidate is the original tfidf_svm model artifact, "
            "not the separately optimized SVM artifact. Its loaded-model "
            "validation probabilities match the saved predictions and the "
            "optimization report's baseline entry."
        ),
        "ensemble_validation_f1": float(ensemble_validation_metrics["macro_f1"]),
    }


def _verify_original_svm_artifact_hashes(
    optimization_report: dict[str, Any],
    artifact_paths: list[Path],
) -> None:
    preservation = optimization_report.get("baseline_artifact_preservation")
    if (
        not isinstance(preservation, dict)
        or preservation.get("unchanged") is not True
        or preservation.get("optimization_outputs_are_separate") is not True
    ):
        raise RuntimeError(
            "The optimization report does not attest that original SVM artifacts "
            "were preserved."
        )
    report_artifacts = preservation.get("artifacts")
    if not isinstance(report_artifacts, list):
        raise ValueError("The optimization report is missing baseline artifact hashes.")
    recorded_hashes = {
        Path(item["path"]).name: item["sha256"]
        for item in report_artifacts
        if isinstance(item, dict) and {"path", "sha256"}.issubset(item)
    }
    current_hashes = {path.name: _hash_file(path) for path in artifact_paths}
    if recorded_hashes != current_hashes:
        raise RuntimeError(
            "Original SVM artifact hashes differ from the optimization report; "
            "the SVM experiment-version mismatch is unresolved."
        )


def _require_frozen_validation_score(
    candidate: str,
    observed: float,
    expected: float,
) -> None:
    if round(float(observed), 4) != expected:
        raise RuntimeError(
            f"{candidate} validation macro-F1 is {observed:.8f}, expected "
            f"{expected:.4f}; refusing test evaluation."
        )


def _reserve_one_time_run(output_dir: Path, test_hash: str) -> Path:
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        output_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError as error:
        raise FileExistsError(
            f"One-time evaluation output already exists: {output_dir}. "
            "Reruns and overwrites are blocked."
        ) from error
    lock_path = output_dir / ".evaluation_started.lock"
    lock_payload = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_csv_sha256_before_inference": test_hash,
        "status": "reserved; do not rerun if this execution fails",
    }
    with lock_path.open("x", encoding="utf-8") as stream:
        json.dump(lock_payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return lock_path


def _evaluate_predictions(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[dict[str, float | int], pd.DataFrame, np.ndarray]:
    values = evaluate_ensemble.validate_probabilities(
        probabilities,
        len(labels),
        "test probabilities",
    )
    predictions = values.argmax(axis=1)
    label_ids = np.arange(len(CLASSES))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_ids,
        zero_division=0,
    )
    metrics: dict[str, float | int] = {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, labels=label_ids, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, labels=label_ids, average="weighted", zero_division=0)
        ),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
    }
    per_class = pd.DataFrame(
        {
            "label_id": label_ids,
            "label": CLASSES,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )
    matrix = confusion_matrix(labels, predictions, labels=label_ids)
    return metrics, per_class, matrix


def _save_confusion_matrix(
    matrix: np.ndarray,
    candidate_label: str,
    filename_stem: str,
    output_dir: Path,
) -> None:
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).rename_axis(
        "true_label"
    ).to_csv(output_dir / f"{filename_stem}.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set(
        xticks=np.arange(len(CLASSES)),
        yticks=np.arange(len(CLASSES)),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{candidate_label} — test confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    threshold = float(matrix.max()) / 2.0 if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename_stem}.png", dpi=160)
    fig.savefig(output_dir / f"{filename_stem}.svg")
    plt.close(fig)


def _write_markdown(report: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# Cyberbullying7 final test evaluation",
        "",
        "## Protocol",
        "",
        "- One-time evaluation of two candidates frozen before test inference.",
        "- No training, tuning, or candidate selection was performed on the test split.",
        "- Only aggregate metrics, per-class results, and confusion matrices are exported; no test text or row-level predictions are saved.",
        "- The prepared split fingerprint matched the saved audit, and the test CSV byte hash was unchanged during evaluation.",
        "- No prior on-disk cyberbullying7 test-result marker was found before evaluation.",
        "",
        "## Frozen-candidate test metrics",
        "",
        "| Candidate | Accuracy | Macro-F1 | Weighted F1 | Macro precision | Macro recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for candidate in report["candidates"]:
        metrics = candidate["test_metrics"]
        lines.append(
            f"| {candidate['label']} | {metrics['accuracy']:.4f} | "
            f"{metrics['macro_f1']:.4f} | {metrics['weighted_f1']:.4f} | "
            f"{metrics['macro_precision']:.4f} | {metrics['macro_recall']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Candidate definitions and validation freeze",
            "",
            "- Original TF-IDF + SVM: `models/cyberbullying7/tfidf_svm/model.joblib`; validation macro-F1 0.8127.",
            "- Fixed probability ensemble: 75% original TF-IDF + SVM and 25% HingRoBERTa-Mixed; validation macro-F1 0.8259.",
            "- These validation scores were verified from the saved validation predictions before any test inference.",
            "- The optimized SVM checkpoint from `experiments/cyberbullying7_svm_optimization/optimized_svm.joblib` was not loaded or evaluated.",
            "",
            "### SVM experiment-version reconciliation",
            "",
            report["svm_version_reconciliation"]["resolution"],
            "",
            "## Per-class test results",
            "",
            "| Candidate | Class | Precision | Recall | F1 | Support |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for candidate in report["candidates"]:
        for row in candidate["per_class_metrics"]:
            lines.append(
                f"| {candidate['label']} | {row['label']} | {row['precision']:.4f} | "
                f"{row['recall']:.4f} | {row['f1']:.4f} | {row['support']} |"
            )
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Test examples: {report['sample_counts']['test']}",
            f"- Seed: {report['seed']}",
            f"- Saved split SHA-256: `{report['reproducibility']['split_sha256']}`",
            f"- Test CSV SHA-256: `{report['reproducibility']['test_csv_sha256']}`",
            f"- Test CSV unchanged: `{report['reproducibility']['test_csv_unchanged']}`",
            "",
            "## Files",
            "",
            "Metrics and per-class CSVs are in this directory. Each candidate has confusion-matrix CSV, PNG, and SVG files.",
            "",
        ]
    )
    (output_dir / "final_evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def run_final_evaluation(root: Path, *, evaluate_once: bool) -> dict[str, Any]:
    _check_evaluate_once(evaluate_once)
    root = Path(root).expanduser().resolve()
    output_dir = root / OUTPUT_RELATIVE
    if output_dir.exists():
        raise FileExistsError(
            f"One-time evaluation output already exists: {output_dir}. Reruns are blocked."
        )
    _check_no_prior_test_result(root)

    validation, test, split_fingerprint, test_hash_before = _validate_project_data(root)
    validation, saved_probabilities, _, verified_fingerprint, optimization_context = (
        evaluate_ensemble.load_verified_predictions(root)
    )
    if verified_fingerprint != split_fingerprint:
        raise RuntimeError("Validation prediction checks and prepared data fingerprints differ.")

    svm_model, svm_lineage = _verify_validation_freeze(
        root,
        validation,
        saved_probabilities,
        optimization_context,
        split_fingerprint,
    )
    svm_artifact_paths = [
        root / "models" / TASK / SVM_NAME / "model.joblib",
        root / "models" / TASK / SVM_NAME / "validated.json",
        root / "models" / TASK / SVM_NAME / "validation_probabilities.npz",
        root / "models" / TASK / ROBERTA_NAME / "validated.json",
        root / "models" / TASK / ROBERTA_NAME / "validation_probabilities.npz",
        root / "models" / TASK / ROBERTA_NAME / "final",
        root / OPTIMIZATION_RELATIVE / "optimization_report.json",
    ]
    artifacts_before = _artifact_manifest(svm_artifact_paths)
    test_path = root / "data" / f"{TASK}_test.csv"
    if _hash_file(test_path) != test_hash_before:
        raise RuntimeError("The test CSV changed during preflight; refusing test inference.")
    roberta_model = core.load_model(root, TASK, ROBERTA_NAME)
    evaluate_ensemble.verify_model_class_order(ROBERTA_NAME, roberta_model)
    roberta_metadata = evaluate_ensemble._validate_model_metadata(
        ROBERTA_NAME,
        _read_json(root / "models" / TASK / ROBERTA_NAME / "validated.json"),
    )
    max_length = roberta_metadata.get("max_len")
    if not isinstance(max_length, int) or max_length < 1:
        raise ValueError("HingRoBERTa metadata must contain a positive integer max_len.")
    if _hash_file(test_path) != test_hash_before:
        raise RuntimeError("The test CSV changed during model preflight; refusing test inference.")
    _reserve_one_time_run(output_dir, test_hash_before)

    test_svm_probabilities = evaluate_ensemble.validate_probabilities(
        np.asarray(core.predict_loaded(svm_model, test), dtype=float),
        len(test),
        "original SVM test inference",
    )
    test_roberta_probabilities = evaluate_ensemble.validate_probabilities(
        np.asarray(core.predict_loaded(roberta_model, test, max_len=max_length), dtype=float),
        len(test),
        "HingRoBERTa-Mixed test inference",
    )
    test_probabilities = {
        "original_tfidf_svm": test_svm_probabilities,
        "ensemble_svm_75_hing_roberta_25": (
            ENSEMBLE_WEIGHTS[SVM_NAME] * test_svm_probabilities
            + ENSEMBLE_WEIGHTS[ROBERTA_NAME] * test_roberta_probabilities
        ),
    }

    labels = test["label"].to_numpy(dtype=int)
    # Use candidate IDs directly as probability-dictionary keys to prevent
    # label/key mismatches in final metrics and confusion matrices.
    candidate_definitions = (
        (
            "original_tfidf_svm",
            "Original TF-IDF + SVM",
            ORIGINAL_SVM_VALIDATION_F1,
        ),
        (
            "ensemble_svm_75_hing_roberta_25",
            "75% SVM + 25% HingRoBERTa",
            ENSEMBLE_VALIDATION_F1,
        ),
    )
    candidate_keys = {candidate_id for candidate_id, _, _ in candidate_definitions}
    if set(test_probabilities) != candidate_keys:
        raise RuntimeError(
            "Frozen candidate IDs do not match the prediction dictionary keys."
        )
    metrics_rows = []
    candidates = []
    for candidate_id, label, validation_f1 in candidate_definitions:
        metrics, per_class, matrix = _evaluate_predictions(
            labels,
            test_probabilities[candidate_id],
        )
        per_class.insert(0, "candidate", candidate_id)
        metrics_rows.append(
            {
                "candidate": candidate_id,
                "label": label,
                "validation_macro_f1": validation_f1,
                **{f"test_{key}": value for key, value in metrics.items()},
            }
        )
        _save_confusion_matrix(
            matrix,
            label,
            f"confusion_matrix_{candidate_id}",
            output_dir,
        )
        candidates.append(
            {
                "id": candidate_id,
                "label": label,
                "validation_macro_f1": validation_f1,
                "test_metrics": metrics,
                "per_class_metrics": per_class.drop(columns="candidate").to_dict(
                    orient="records"
                ),
                "confusion_matrix": matrix.tolist(),
            }
        )

    test_hash_after = _hash_file(test_path)
    if test_hash_after != test_hash_before:
        raise RuntimeError(
            "Test CSV byte hash changed during evaluation; results are not finalized."
        )
    artifacts_after = _artifact_manifest(svm_artifact_paths)
    if artifacts_after != artifacts_before:
        raise RuntimeError("A frozen model or validation artifact changed during evaluation.")

    pd.DataFrame(metrics_rows).to_csv(output_dir / "final_metrics.csv", index=False)
    per_class_frames = []
    for candidate in candidates:
        frame = pd.DataFrame(candidate["per_class_metrics"])
        frame.insert(0, "candidate", candidate["id"])
        per_class_frames.append(frame)
    pd.concat(per_class_frames, ignore_index=True).to_csv(
        output_dir / "final_per_class_metrics.csv",
        index=False,
    )

    report: dict[str, Any] = {
        "task": TASK,
        "dataset_source": _read_json(root / "results" / "data_audit.json")
        .get(TASK, {})
        .get("source", "not recorded"),
        "seed": SEED,
        "class_mapping": {str(index): name for index, name in enumerate(CLASSES)},
        "protocol": {
            "evaluate_once": True,
            "training_performed": False,
            "tuning_performed": False,
            "test_based_model_selection": False,
            "frozen_candidate_count": 2,
            "test_data_write_performed": False,
            "raw_test_text_exported": False,
            "row_level_test_predictions_exported": False,
        },
        "sample_counts": {
            "test": int(len(test)),
            "training_rows_loaded_for_saved_split_fingerprint_only": True,
            "validation_rows_loaded_for_frozen_candidate_verification": int(len(validation)),
        },
        "reproducibility": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "sklearn_version": sklearn.__version__,
            "split_sha256": split_fingerprint,
            "test_csv_sha256": test_hash_before,
            "test_csv_unchanged": test_hash_after == test_hash_before,
            "current_data_matches_saved_split_fingerprint": True,
            "prior_on_disk_test_result_marker_found": False,
            "test_labels_inspected_for_final_metrics": True,
            "frozen_model_artifacts_unchanged": True,
        },
        "ensemble_definition": {
            "method": "seven-class probability average",
            "weights": ENSEMBLE_WEIGHTS,
            "hing_roberta_max_length": max_length,
            "prediction": "argmax of weighted class probabilities",
        },
        "svm_version_reconciliation": svm_lineage,
        "candidates": candidates,
        "artifacts": sorted(OUTPUT_FILES),
        "output_directory": str(output_dir),
    }
    (output_dir / "final_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown(report, output_dir)
    lock_path = output_dir / ".evaluation_started.lock"
    lock = _read_json(lock_path)
    lock["status"] = "completed"
    lock["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--evaluate-once",
        action="store_true",
        required=True,
        help="Explicitly authorize this one-time test evaluation.",
    )
    args = parser.parse_args(argv)
    report = run_final_evaluation(args.root, evaluate_once=args.evaluate_once)
    print(f"Final test evaluation completed: {report['output_directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
