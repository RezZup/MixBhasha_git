#!/usr/bin/env python3
"""Prepare a blinded second-annotator CSV from the private first-review file."""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
from pathlib import Path
from typing import Any

LABELS = {0: "negative", 1: "neutral", 2: "positive"}
EXPECTED_CHANGED = 69
EXPECTED_AMBIGUOUS = 4
OUTPUT_COLUMNS = (
    "review_id",
    "text",
    "second_review_label",
    "second_review_notes",
)


def _read_source(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing first-review CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "training_row_index",
            "label_id",
            "text",
            "review_label",
            "review_notes",
        }
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"First-review CSV is empty: {path}")
    row_indices = [row["training_row_index"].strip() for row in rows]
    if any(not value for value in row_indices) or len(set(row_indices)) != len(row_indices):
        raise ValueError("training_row_index values must be non-empty and unique.")
    for row in rows:
        if not row.get("text", "").strip():
            raise ValueError("First-review CSV contains an empty text value.")
        _parse_label(row["label_id"], "label_id")
        reviewed_label = row["review_label"].strip()
        if reviewed_label:
            _parse_label(reviewed_label, "review_label")
    return rows


def _parse_label(value: str, column: str) -> int:
    try:
        label = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{column} must use integer labels 0, 1, or 2.") from error
    if label not in LABELS:
        raise ValueError(f"{column} must use integer labels 0, 1, or 2.")
    return label


def stable_review_id(training_row_index: str, text: str) -> str:
    """Create a stable opaque ID without exposing the source row index."""
    digest = hashlib.sha256(
        f"{training_row_index}\0{text}".encode("utf-8")
    ).hexdigest()
    return f"SR2-{digest[:16]}"


def select_review_rows(
    rows: list[dict[str, str]],
    expected_changed: int = EXPECTED_CHANGED,
    expected_ambiguous: int = EXPECTED_AMBIGUOUS,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    changed = []
    ambiguous = []
    for row in rows:
        first_label = row["review_label"].strip()
        if first_label:
            if _parse_label(first_label, "review_label") != _parse_label(
                row["label_id"], "label_id"
            ):
                changed.append(row)
        elif row["review_notes"].strip():
            ambiguous.append(row)
    if len(changed) != expected_changed or len(ambiguous) != expected_ambiguous:
        raise ValueError(
            "First-review selection does not match the requested batch: "
            f"found {len(changed)} changed-label and {len(ambiguous)} ambiguous cases; "
            f"expected {expected_changed} and {expected_ambiguous}."
        )
    selected = changed + ambiguous
    ids = [
        stable_review_id(row["training_row_index"].strip(), row["text"])
        for row in selected
    ]
    if len(set(ids)) != len(ids):
        raise ValueError("Stable review ID collision detected in selected rows.")
    return selected, {
        "changed_label_cases": len(changed),
        "ambiguous_cases": len(ambiguous),
        "selected_cases": len(selected),
    }


def prepare(
    input_path: Path,
    output_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    input_path = Path(input_path).expanduser().resolve()
    if output_path is None:
        output_path = (
            input_path.parent
            / "private_analysis"
            / "sentiment_raw_second_annotator_PRIVATE.csv"
        )
    output_path = Path(output_path).expanduser().resolve()
    if input_path == output_path:
        raise ValueError("Output path must not overwrite the original first-review CSV.")
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing review file: {output_path}. "
            "Choose a new --output path to preserve prior annotations."
        )

    source_rows = _read_source(input_path)
    selected, counts = select_review_rows(source_rows)
    review_rows = [
        {
            "review_id": stable_review_id(row["training_row_index"].strip(), row["text"]),
            "text": row["text"],
            "second_review_label": "",
            "second_review_notes": "",
        }
        for row in selected
    ]
    random.Random(seed).shuffle(review_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(review_rows)
    return {
        **counts,
        "output_path": str(output_path),
        "seed": seed,
        "codebook": {str(key): value for key, value in LABELS.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private first-review CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Private destination CSV. Defaults to private_analysis/ under the input directory.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic blind-order seed.")
    args = parser.parse_args()
    result = prepare(args.input, args.output, args.seed)
    print(
        f"Prepared {result['selected_cases']} blinded rows "
        f"({result['changed_label_cases']} changed-label, "
        f"{result['ambiguous_cases']} ambiguous)."
    )
    print("Codebook: 0=negative, 1=neutral, 2=positive")
    print(f"Private review CSV: {result['output_path']}")


if __name__ == "__main__":
    main()
