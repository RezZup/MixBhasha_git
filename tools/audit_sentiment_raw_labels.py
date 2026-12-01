#!/usr/bin/env python3
"""Training-only label-quality review for MixBhasha v5 sentiment_raw."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
import mixbhasha_core as core

TASK = "sentiment_raw"
CLASSES = list(core.LABELS[TASK])
DEFAULT_MODELS = ("tfidf_word_char", "tfidf_svm", "hing_roberta_mixed")
SIMILARITY_THRESHOLD = 0.82
MODEL_MARGIN_THRESHOLD = 0.10
REPEATED_CHARACTER_RE = re.compile(r"([^\s])\1{3,}", re.UNICODE)
REPEATED_PUNCTUATION_RE = re.compile(r"[!?！？]{2,}", re.UNICODE)
NEGATION_RE = re.compile(
    r"(?iu)\b(?:no|not|never|nahi|nahin|nhi|mat|without|cannot|can't|dont|don't)\b"
)
CONTRAST_RE = re.compile(r"(?iu)\b(?:but|par|lekin|magar|however|although)\b")


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def _load_training(root: Path) -> pd.DataFrame:
    path = root / "data" / f"{TASK}_train.csv"
    _require_file(path, "sentiment_raw training split")
    columns = pd.read_csv(path, nrows=0).columns
    if not {"text", "label"}.issubset(columns):
        raise ValueError(f"{path} must contain 'text' and 'label' columns.")
    frame = pd.read_csv(
        path,
        usecols=["text", "label"],
        dtype={"text": str},
        keep_default_na=False,
    )
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError(f"{path} contains missing or non-integer training labels.")
    frame["label"] = labels.astype(int)
    if frame["text"].isna().any():
        raise ValueError(f"{path} contains missing training text.")
    invalid = sorted(set(frame["label"]) - set(range(len(CLASSES))))
    if invalid:
        raise ValueError(
            f"Unexpected {TASK} training labels {invalid}; expected IDs 0..{len(CLASSES) - 1}."
        )
    if frame.empty:
        raise ValueError(f"{path} contains no training rows.")
    return frame.reset_index(drop=True)


def _load_split_fingerprint(root: Path) -> tuple[str, str]:
    path = root / "results" / "data_audit.json"
    _require_file(path, "saved v5 data audit / split fingerprint")
    record = json.loads(path.read_text(encoding="utf-8"))
    task_record = record.get(TASK) if isinstance(record, dict) else None
    if not isinstance(task_record, dict):
        raise ValueError(f"{path} has no {TASK!r} entry.")
    fingerprint = task_record.get("split_sha256")
    if not isinstance(fingerprint, str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}", fingerprint
    ):
        raise ValueError(f"{path} has no valid {TASK} split_sha256.")
    return fingerprint.lower(), str(task_record.get("source", "not recorded"))


def _training_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for text, label in frame[["text", "label"]].itertuples(index=False, name=None):
        for value in (str(text), str(int(label))):
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def _read_model_metadata(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    metadata = value.get("meta", value) if isinstance(value, dict) else None
    if not isinstance(metadata, dict):
        raise ValueError(f"{path} has no model metadata object.")
    return metadata


def _model_inventory(root: Path, expected_fingerprint: str) -> list[dict[str, Any]]:
    model_root = root / "models" / TASK
    if not model_root.is_dir():
        return []
    inventory = []
    for model_dir in sorted(path for path in model_root.iterdir() if path.is_dir()):
        meta_path = model_dir / "meta.json"
        validated_path = model_dir / "validated.json"
        if not meta_path.is_file():
            inventory.append(
                {"name": model_dir.name, "status": "metadata_missing", "fingerprint": None}
            )
            continue
        metadata = _read_model_metadata(meta_path)
        if metadata.get("task") != TASK or metadata.get("model") != model_dir.name:
            raise RuntimeError(
                f"Model metadata does not match {model_dir}: "
                f"task={metadata.get('task')!r}, model={metadata.get('model')!r}."
            )
        observed = metadata.get("split_sha256")
        if observed is not None and str(observed).lower() != expected_fingerprint:
            raise RuntimeError(
                f"Stored split fingerprint mismatch in {meta_path}: "
                f"{observed} != {expected_fingerprint}. Stop and verify experiment files."
            )
        inventory.append(
            {
                "name": model_dir.name,
                "status": (
                    "fingerprint_verified_completed"
                    if validated_path.is_file() and observed is not None
                    else "fingerprint_verified_incomplete"
                    if observed is not None
                    else "fingerprint_unavailable"
                ),
                "fingerprint": observed,
            }
        )
    return inventory


def _run_saved_models(
    root: Path,
    train: pd.DataFrame,
    inventory: list[dict[str, Any]],
    requested_models: tuple[str, ...],
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    inventory_by_name = {item["name"]: item for item in inventory}
    predictions: dict[str, np.ndarray] = {}
    summary = []
    text_only = train[["text"]]
    for name in requested_models:
        item = inventory_by_name.get(name)
        if item is None:
            summary.append({"name": name, "status": "not_present"})
            continue
        if item["status"] != "fingerprint_verified_completed":
            summary.append({"name": name, "status": item["status"]})
            continue
        loaded = core.load_model(root, TASK, name)
        probabilities = np.asarray(core.predict_loaded(loaded, text_only), dtype=float)
        expected_shape = (len(train), len(CLASSES))
        if probabilities.shape != expected_shape:
            raise ValueError(
                f"{name} returned probability shape {probabilities.shape}; "
                f"expected {expected_shape}."
            )
        if not np.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError(f"{name} returned invalid training probability values.")
        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3):
            raise ValueError(f"{name} training probabilities do not sum to 1.")
        predictions[name] = probabilities
        predicted = probabilities.argmax(axis=1)
        ordered = np.sort(probabilities, axis=1)
        low_margin = (
            ordered[:, -1] - ordered[:, -2]
        ) <= MODEL_MARGIN_THRESHOLD
        summary.append(
            {
                "name": name,
                "status": "in_sample_train_inference",
                "training_rows": int(len(train)),
                "training_label_disagreements": int(
                    np.count_nonzero(predicted != train["label"].to_numpy(dtype=int))
                ),
                "low_top_class_margin_rows": int(low_margin.sum()),
                "prediction_counts": {
                    CLASSES[label_id]: int(count)
                    for label_id, count in enumerate(
                        np.bincount(predicted, minlength=len(CLASSES))
                    )
                },
            }
        )
    return predictions, summary


def _duplicate_conflicts(keys: list[str], labels: np.ndarray) -> tuple[dict, set[int]]:
    grouped = pd.DataFrame({"key": keys, "label": labels}).groupby(
        "key", sort=False, dropna=False
    )
    groups = 0
    affected_rows: set[int] = set()
    for _, group in grouped:
        if group["label"].nunique() > 1:
            groups += 1
            affected_rows.update(int(index) for index in group.index)
    return {"conflicting_groups": groups, "affected_rows": len(affected_rows)}, affected_rows


def _script_count(text: str) -> int:
    scripts = set()
    for character in text:
        if character.isalpha():
            name = unicodedata.name(character, "")
            scripts.add(
                "Latin" if "LATIN" in name else
                "Devanagari" if "DEVANAGARI" in name else
                "Other"
            )
    return len(scripts)


def _nearest_cross_label_neighbors(
    texts: list[str], labels: np.ndarray
) -> dict[int, tuple[int, float]]:
    eligible = np.asarray(
        [index for index, text in enumerate(texts) if len(text.strip()) >= 3],
        dtype=int,
    )
    if len(eligible) < 2 or len(set(labels[eligible])) < 2:
        return {}
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=1,
        max_features=50000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform([core.clean(text) for text in texts])
    nearest: dict[int, tuple[int, float]] = {}
    for source_label in sorted(set(labels[eligible])):
        source_rows = eligible[labels[eligible] == source_label]
        for target_label in sorted(set(labels[eligible])):
            if source_label == target_label:
                continue
            target_rows = eligible[labels[eligible] == target_label]
            model = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
            model.fit(matrix[target_rows])
            for start in range(0, len(source_rows), 512):
                batch = source_rows[start : start + 512]
                distances, positions = model.kneighbors(matrix[batch])
                for row_index, distance, position in zip(
                    batch, distances[:, 0], positions[:, 0]
                ):
                    similarity = max(0.0, 1.0 - float(distance))
                    neighbor_index = int(target_rows[int(position)])
                    previous = nearest.get(int(row_index))
                    if previous is None or similarity > previous[1]:
                        nearest[int(row_index)] = (neighbor_index, similarity)
    return nearest


def _prior_audit_files(root: Path) -> list[dict[str, str]]:
    files = []
    for directory in (root / "reports", root / "private_analysis"):
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.json")):
            name = path.name.casefold()
            if "sentiment" not in name or "audit" not in name:
                continue
            files.append(
                {
                    "path": str(path.relative_to(root)),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    return files


def _write_markdown(summary: dict[str, Any], report_dir: Path) -> None:
    lines = [
        "# MixBhasha v5 — sentiment_raw training-label quality investigation",
        "",
        "- Scope: **training split only**; validation/test files and labels are not opened.",
        "- Automatic relabeling: **none**. Model predictions and text heuristics are review prompts only.",
        f"- Training rows: **{summary['training_rows']:,}**",
        f"- Saved project split SHA-256: `{summary['split_sha256']}`",
        f"- Training text+label SHA-256: `{summary['training_text_label_sha256']}`",
        f"- Data source: {summary['source']}",
        "",
        "## Training label distribution",
        "",
        "| Label | Rows | Share |",
        "|---|---:|---:|",
    ]
    for label in CLASSES:
        count = summary["class_distribution"][label]
        lines.append(
            f"| {label} | {count} | {count / summary['training_rows'] * 100:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Training-only quality signals",
            "",
            "Signals identify candidates for human review; they are not evidence that a label is wrong.",
            "",
            "| Signal | Rows |",
            "|---|---:|",
        ]
    )
    for reason, count in summary["flag_counts"].items():
        lines.append(f"| `{reason}` | {count} |")
    lines.extend(
        [
            "",
            "### Conflicting duplicate text",
            "",
            "| Match key | Conflicting groups | Affected training rows |",
            "|---|---:|---:|",
        ]
    )
    for match_type, record in summary["duplicate_conflicts"].items():
        lines.append(
            f"| {match_type} | {record['conflicting_groups']} | {record['affected_rows']} |"
        )
    lines.extend(
        [
            "",
            "### Existing model inventory and training-only signals",
            "",
            "Saved models are used only when their metadata matches the saved project split fingerprint. "
            "Any predictions below are in-sample training diagnostics, not generalization metrics.",
            "",
            "| Model | Status | Training-label disagreements | Low-margin rows |",
            "|---|---|---:|---:|",
        ]
    )
    for item in summary["model_inference"]:
        lines.append(
            f"| {item['name']} | {item['status']} | "
            f"{item.get('training_label_disagreements', '—')} | "
            f"{item.get('low_top_class_margin_rows', '—')} |"
        )
    prior = summary["prior_audit_files"]
    lines.extend(
        [
            "",
            "## Prior neutral-class audit",
            "",
            (
                "Potential earlier sentiment audit JSON files were found; their relative paths and "
                "SHA-256 digests are recorded in the aggregate JSON for provenance."
                if prior
                else "No sentiment-specific audit JSON was found under this experiment root's "
                "`reports/` or `private_analysis/` directories."
            ),
            "",
            "## Review and privacy",
            "",
            f"- Candidate rows written to the private file: **{summary['review_candidate_rows']:,}** "
            f"(up to {summary['max_review_rows_per_class']} per class, ranked by number of independent flags).",
            "- Raw text and manual notes are not included in aggregate JSON/Markdown.",
            "- The review CSV has blank `review_label` and `review_notes` fields; keep it private.",
            "- Do not replace source labels or use these cues as automatic relabels.",
            "",
            "Heuristics include short/context-poor text, mixed script, repeated characters or punctuation, "
            "negation/contrast markers, Unicode symbol/emoticon cues, conflicting duplicate labels, "
            "cross-label character similarity, and (when available) disagreement from saved models. "
            "The neutral-boundary flag is a prompt to inspect context, not a polarity judgment.",
            f"Cross-label character similarity is flagged at cosine similarity >= {SIMILARITY_THRESHOLD:.2f}; "
            f"saved-model top-two probability margins are flagged at <= {MODEL_MARGIN_THRESHOLD:.2f}.",
            "",
        ]
    )
    (report_dir / "sentiment_raw_label_quality.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def run(
    root: Path,
    models: tuple[str, ...] = DEFAULT_MODELS,
    max_review_rows_per_class: int = 100,
) -> dict[str, Any]:
    root = Path(root).expanduser()
    if max_review_rows_per_class < 1:
        raise ValueError("max_review_rows_per_class must be at least 1.")
    train = _load_training(root)
    split_fingerprint, source = _load_split_fingerprint(root)
    inventory = _model_inventory(root, split_fingerprint)
    prior_audits = _prior_audit_files(root)
    probabilities, model_summary = _run_saved_models(root, train, inventory, models)

    texts = train["text"].astype(str).tolist()
    labels = train["label"].to_numpy(dtype=int)
    exact_conflict, exact_conflict_rows = _duplicate_conflicts(texts, labels)
    normalized_keys = [core.clean(text).casefold().strip() for text in texts]
    normalized_conflict, normalized_conflict_rows = _duplicate_conflicts(
        normalized_keys, labels
    )
    nearest = _nearest_cross_label_neighbors(texts, labels)

    model_predictions = {
        name: values.argmax(axis=1) for name, values in probabilities.items()
    }
    flag_rows: list[list[str]] = [[] for _ in texts]
    per_class_flags = {name: {} for name in CLASSES}
    label_mismatch_counts = np.zeros(len(train), dtype=int)
    model_disagreement = np.zeros(len(train), dtype=bool)
    low_margin = np.zeros(len(train), dtype=bool)
    if model_predictions:
        prediction_matrix = np.column_stack(list(model_predictions.values()))
        label_mismatch_counts = (prediction_matrix != labels[:, None]).sum(axis=1)
        model_disagreement = np.apply_along_axis(
            lambda values: len(set(values.tolist())) > 1, 1, prediction_matrix
        )
        for values in probabilities.values():
            ordered = np.sort(values, axis=1)
            low_margin |= (
                ordered[:, -1] - ordered[:, -2]
            ) <= MODEL_MARGIN_THRESHOLD

    for index, text in enumerate(texts):
        reasons = flag_rows[index]
        words = text.split()
        if len(text.strip()) <= 2:
            reasons.append("empty_or_near_empty_text")
        if len(words) <= 3:
            reasons.append("short_context_le_3_words")
        if _script_count(text) > 1:
            reasons.append("mixed_script")
        if REPEATED_CHARACTER_RE.search(text):
            reasons.append("repeated_character_run_4plus")
        if REPEATED_PUNCTUATION_RE.search(text):
            reasons.append("repeated_exclamation_or_question_punctuation")
        has_symbol = any(unicodedata.category(char) in {"So", "Sk"} for char in text)
        if has_symbol:
            reasons.append("unicode_symbol_or_emoticon")
        has_negation = bool(NEGATION_RE.search(text))
        has_contrast = bool(CONTRAST_RE.search(text))
        if has_negation:
            reasons.append("negation_marker")
        if has_contrast:
            reasons.append("contrast_marker")
        if labels[index] == CLASSES.index("neutral") and (
            has_negation or has_contrast or has_symbol or REPEATED_PUNCTUATION_RE.search(text)
        ):
            reasons.append("neutral_boundary_cue")
        if index in exact_conflict_rows:
            reasons.append("exact_text_conflicting_labels")
        if index in normalized_conflict_rows:
            reasons.append("normalized_text_conflicting_labels")
        neighbor = nearest.get(index)
        if neighbor is not None and neighbor[1] >= SIMILARITY_THRESHOLD:
            reasons.append("high_character_similarity_to_other_label")
        if model_disagreement[index]:
            reasons.append("saved_models_disagree_in_sample")
        if label_mismatch_counts[index]:
            reasons.append("saved_model_prediction_differs_from_training_label")
        if low_margin[index]:
            reasons.append("saved_model_low_prediction_margin")
        class_name = CLASSES[int(labels[index])]
        for reason in reasons:
            per_class_flags[class_name][reason] = (
                per_class_flags[class_name].get(reason, 0) + 1
            )

    candidates = []
    for index, reasons in enumerate(flag_rows):
        if not reasons:
            continue
        model_details = {}
        for name, values in probabilities.items():
            model_details[name] = {
                "predicted_label": CLASSES[int(model_predictions[name][index])],
                "top_probability": round(float(values[index].max()), 6),
            }
        neighbor = nearest.get(index)
        risk = len(reasons) + 2 * min(int(label_mismatch_counts[index]), 2)
        candidates.append(
            {
                "training_row_index": index,
                "label_id": int(labels[index]),
                "label": CLASSES[int(labels[index])],
                "text": texts[index],
                "character_count": len(texts[index]),
                "word_count": len(texts[index].split()),
                "warning_reasons": "|".join(reasons),
                "nearest_other_label": (
                    CLASSES[int(labels[neighbor[0]])] if neighbor is not None else ""
                ),
                "nearest_other_row_index": neighbor[0] if neighbor is not None else "",
                "nearest_other_cosine_similarity": (
                    round(neighbor[1], 6) if neighbor is not None else ""
                ),
                "saved_model_predictions": json.dumps(
                    model_details, ensure_ascii=False, sort_keys=True
                ),
                "saved_model_label_mismatch_count": int(label_mismatch_counts[index]),
                "saved_models_disagree": bool(model_disagreement[index]),
                "_risk": risk,
            }
        )
    candidates.sort(key=lambda row: (-row["_risk"], row["training_row_index"]))
    selected = []
    class_selected = {name: 0 for name in CLASSES}
    for row in candidates:
        if class_selected[row["label"]] >= max_review_rows_per_class:
            continue
        class_selected[row["label"]] += 1
        selected.append({key: value for key, value in row.items() if key != "_risk"})

    class_counts = np.bincount(labels, minlength=len(CLASSES))
    all_flag_counts = {}
    for class_flags in per_class_flags.values():
        for reason, count in class_flags.items():
            all_flag_counts[reason] = all_flag_counts.get(reason, 0) + count
    summary = {
        "schema_version": 1,
        "task": TASK,
        "scope": "training_split_only",
        "training_rows": int(len(train)),
        "class_mapping": {str(index): name for index, name in enumerate(CLASSES)},
        "class_distribution": {
            name: int(class_counts[index]) for index, name in enumerate(CLASSES)
        },
        "source": source,
        "split_sha256": split_fingerprint,
        "training_text_label_sha256": _training_digest(train),
        "duplicate_conflicts": {
            "exact": exact_conflict,
            "normalized": normalized_conflict,
        },
        "flag_counts": dict(sorted(all_flag_counts.items())),
        "flags_by_class": per_class_flags,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        "model_low_margin_threshold": MODEL_MARGIN_THRESHOLD,
        "model_inventory": inventory,
        "model_inference": model_summary,
        "model_inference_scope": (
            "Existing fingerprint-matched checkpoints only; predictions are in-sample "
            "training diagnostics, not validation/test metrics."
        ),
        "prior_audit_files": prior_audits,
        "automatic_relabeling_performed": False,
        "validation_labels_inspected": False,
        "test_labels_inspected": False,
        "review_candidate_rows_before_cap": len(candidates),
        "review_candidate_rows": len(selected),
        "max_review_rows_per_class": max_review_rows_per_class,
        "review_selection": (
            "Rows with at least one heuristic flag, sorted by descending flag count "
            "plus saved-model training-label disagreement weight, then training row index; "
            "capped per original label."
        ),
        "outputs": {
            "aggregate_directory": str(root / "reports" / "sentiment_raw_label_quality"),
            "private_review_csv": str(
                root / "private_analysis" / "sentiment_raw_label_review_PRIVATE.csv"
            ),
            "raw_text_in_aggregate_reports": False,
        },
    }
    report_dir = root / "reports" / "sentiment_raw_label_quality"
    private_dir = root / "private_analysis"
    report_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "sentiment_raw_label_quality.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    review_columns = [
        "training_row_index",
        "label_id",
        "label",
        "text",
        "character_count",
        "word_count",
        "warning_reasons",
        "nearest_other_label",
        "nearest_other_row_index",
        "nearest_other_cosine_similarity",
        "saved_model_predictions",
        "saved_model_label_mismatch_count",
        "saved_models_disagree",
        "review_label",
        "review_notes",
    ]
    review = pd.DataFrame(selected)
    for column in review_columns:
        if column not in review:
            review[column] = ""
    review["review_label"] = ""
    review["review_notes"] = ""
    review[review_columns].to_csv(
        private_dir / "sentiment_raw_label_review_PRIVATE.csv", index=False
    )
    _write_markdown(summary, report_dir)
    print(f"Training-only sentiment label audit complete: {report_dir}")
    print(
        "Manual review CSV (private): "
        f"{private_dir / 'sentiment_raw_label_review_PRIVATE.csv'}"
    )
    print(
        f"Training rows: {len(train):,}; selected review candidates: {len(selected):,}; "
        f"validation/test labels inspected: no"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Existing v5 experiment root.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="Existing sentiment_raw models to run on training text only.",
    )
    parser.add_argument(
        "--max-review-rows-per-class",
        type=int,
        default=100,
        help="Maximum candidate rows to include per original class.",
    )
    args = parser.parse_args()
    run(args.root, tuple(args.models), args.max_review_rows_per_class)


if __name__ == "__main__":
    main()
