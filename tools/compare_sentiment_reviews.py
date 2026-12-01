#!/usr/bin/env python3
"""Compare first and second sentiment annotations using aggregate-only reports."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from prepare_second_sentiment_review import (
    LABELS,
    OUTPUT_COLUMNS,
    _parse_label,
    _read_source,
    select_review_rows,
    stable_review_id,
)


def _read_second_review(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing second-annotator CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
            raise ValueError(
                f"Second-review CSV columns must be exactly {list(OUTPUT_COLUMNS)}."
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"Second-review CSV is empty: {path}")
    ids = [row["review_id"].strip() for row in rows]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Second-review IDs must be non-empty and unique.")
    for row in rows:
        label = row["second_review_label"].strip()
        if label:
            _parse_label(label, "second_review_label")
    return rows


def _write_exclusive(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        stream.write(content)


def compare(
    input_path: Path,
    second_review_path: Path,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    input_path = Path(input_path).expanduser().resolve()
    second_review_path = Path(second_review_path).expanduser().resolve()
    source_rows = _read_source(input_path)
    selected, selection_counts = select_review_rows(source_rows)
    second_rows = _read_second_review(second_review_path)
    source_by_id = {
        stable_review_id(row["training_row_index"].strip(), row["text"]): row
        for row in selected
    }
    second_by_id = {row["review_id"].strip(): row for row in second_rows}
    if set(source_by_id) != set(second_by_id):
        missing = len(set(source_by_id) - set(second_by_id))
        unexpected = len(set(second_by_id) - set(source_by_id))
        raise ValueError(
            "Second-review IDs do not match the selected source batch "
            f"(missing={missing}, unexpected={unexpected})."
        )

    first_labels = []
    second_labels = []
    completed_total = 0
    completed_ambiguous = 0
    for review_id, original in source_by_id.items():
        second = second_by_id[review_id]
        if second["text"] != original["text"]:
            raise ValueError(f"Second-review text was changed for ID {review_id}.")
        second_label_text = second["second_review_label"].strip()
        if not second_label_text:
            continue
        second_label = _parse_label(second_label_text, "second_review_label")
        completed_total += 1
        first_label_text = original["review_label"].strip()
        if first_label_text:
            first_labels.append(_parse_label(first_label_text, "review_label"))
            second_labels.append(second_label)
        else:
            completed_ambiguous += 1

    paired_count = len(first_labels)
    if paired_count:
        observed_agreement = sum(
            first == second for first, second in zip(first_labels, second_labels)
        )
        agreement_rate = observed_agreement / paired_count
        kappa = float(
            cohen_kappa_score(first_labels, second_labels, labels=[0, 1, 2])
        )
        if not math.isfinite(kappa):
            kappa = None
        matrix = confusion_matrix(first_labels, second_labels, labels=[0, 1, 2])
        confusion = {
            LABELS[index]: {
                LABELS[column]: int(matrix[index, column])
                for column in range(len(LABELS))
            }
            for index in range(len(LABELS))
        }
    else:
        observed_agreement = 0
        agreement_rate = None
        kappa = None
        confusion = {
            LABELS[index]: {LABELS[column]: 0 for column in range(len(LABELS))}
            for index in range(len(LABELS))
        }

    report: dict[str, Any] = {
        "task": "sentiment_raw",
        "selection": selection_counts,
        "second_review_completed": completed_total,
        "ambiguous_cases_completed": completed_ambiguous,
        "paired_annotations": paired_count,
        "exact_agreements": observed_agreement,
        "observed_agreement": agreement_rate,
        "cohen_kappa": kappa,
        "cohen_kappa_label_order": [LABELS[index] for index in range(len(LABELS))],
        "confusion_matrix_first_vs_second": confusion,
        "interpretation_note": (
            "Agreement and Cohen's kappa use cases with both a first-review label "
            "and a completed second-review label. Ambiguous cases have no first-review "
            "label and are excluded from paired agreement."
        ),
        "raw_text_in_report": False,
    }
    if output_dir is None:
        output_dir = second_review_path.parent
    output_dir = Path(output_dir).expanduser().resolve()
    json_path = output_dir / "sentiment_raw_second_review_comparison_PRIVATE.json"
    markdown_path = output_dir / "sentiment_raw_second_review_comparison_PRIVATE.md"
    markdown = [
        "# sentiment_raw independent annotation comparison",
        "",
        "- Reports contain aggregate counts only; no text or row-level annotations are included.",
        "- Codebook: 0 = negative, 1 = neutral, 2 = positive.",
        f"- Selected: {selection_counts['changed_label_cases']} changed-label + "
        f"{selection_counts['ambiguous_cases']} ambiguous = {selection_counts['selected_cases']}.",
        f"- Second reviews completed: {completed_total} / {selection_counts['selected_cases']}.",
        f"- Paired labels available: {paired_count}.",
        f"- Exact agreement: "
        f"{observed_agreement}/{paired_count} ({agreement_rate:.4f})"
        if agreement_rate is not None
        else "- Exact agreement: not available (no paired labels completed).",
        f"- Cohen's kappa: {kappa:.4f}" if kappa is not None else "- Cohen's kappa: not available.",
        f"- Ambiguous cases completed: {completed_ambiguous}; excluded from paired agreement "
        "because the first review has no label for them.",
        "",
        "## Confusion matrix (first review rows × second review columns)",
        "",
        "| First \\ Second | negative | neutral | positive |",
        "|---|---:|---:|---:|",
    ]
    for label in LABELS.values():
        cells = report["confusion_matrix_first_vs_second"][label]
        markdown.append(
            f"| {label} | {cells['negative']} | {cells['neutral']} | {cells['positive']} |"
        )
    markdown.append("")
    _write_exclusive(json_path, json.dumps(report, indent=2, ensure_ascii=False))
    _write_exclusive(markdown_path, "\n".join(markdown))
    report["json_path"] = str(json_path)
    report["markdown_path"] = str(markdown_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private first-review CSV.")
    parser.add_argument(
        "--second-review", type=Path, required=True, help="Completed private second-review CSV."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Private output directory; defaults to the second-review CSV directory.",
    )
    args = parser.parse_args()
    report = compare(args.input, args.second_review, args.output_dir)
    agreement = report["observed_agreement"]
    agreement_text = (
        f"{report['exact_agreements']}/{report['paired_annotations']} "
        f"({agreement:.4f})"
        if agreement is not None
        else "not available"
    )
    print(f"Paired annotations: {report['paired_annotations']}")
    print(f"Exact agreement: {agreement_text}")
    print(f"Cohen's kappa: {report['cohen_kappa']}")
    print(f"Private aggregate reports: {report['json_path']} and {report['markdown_path']}")


if __name__ == "__main__":
    main()
