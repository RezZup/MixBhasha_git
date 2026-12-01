from __future__ import annotations

import csv
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import compare_sentiment_reviews as compare_reviews
import prepare_second_sentiment_review as prepare_review


class SecondSentimentReviewTests(unittest.TestCase):
    def create_first_review(self, path: Path) -> list[dict[str, str]]:
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for index in range(90):
            original = index % 3
            if index < 69:
                first_review = str((original + 1) % 3)
                notes = "first-review note"
            elif index < 86:
                first_review = str(original)
                notes = ""
            else:
                first_review = ""
                notes = "unresolved case"
            rows.append(
                {
                    "training_row_index": str(index + 700),
                    "label_id": str(original),
                    "label": ("negative", "neutral", "positive")[original],
                    "text": f"PRIVATE_SENTIMENT_TEXT_{index}",
                    "review_label": first_review,
                    "review_notes": notes,
                    "saved_model_predictions": '{"tfidf_svm":"private"}',
                    "saved_model_label_mismatch_count": "2",
                }
            )
        columns = list(rows[0])
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return rows

    @staticmethod
    def read_rows(path: Path) -> list[dict[str, str]]:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_prepare_selects_exact_batch_and_blinds_all_first_review_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "sentiment_raw_label_review_PRIVATE_reviewed_90.csv"
            output_path = root / "private_analysis" / "second_review_PRIVATE.csv"
            self.create_first_review(input_path)
            original_hash = hashlib.sha256(input_path.read_bytes()).hexdigest()

            first = prepare_review.prepare(input_path, output_path, seed=7)
            output_rows = self.read_rows(output_path)

            self.assertEqual(first["changed_label_cases"], 69)
            self.assertEqual(first["ambiguous_cases"], 4)
            self.assertEqual(first["selected_cases"], 73)
            self.assertEqual(
                list(output_rows[0]),
                ["review_id", "text", "second_review_label", "second_review_notes"],
            )
            self.assertEqual(len(output_rows), 73)
            self.assertTrue(all(not row["second_review_label"] for row in output_rows))
            self.assertTrue(all(not row["second_review_notes"] for row in output_rows))
            self.assertEqual(len({row["review_id"] for row in output_rows}), 73)
            self.assertEqual(
                hashlib.sha256(input_path.read_bytes()).hexdigest(), original_hash
            )
            output_text = output_path.read_text(encoding="utf-8-sig")
            self.assertNotIn("saved_model_predictions", output_text)
            self.assertNotIn("saved_model_label_mismatch_count", output_text)
            self.assertNotIn("PRIVATE_SENTIMENT_TEXT_69", output_text)

            with self.assertRaises(FileExistsError):
                prepare_review.prepare(input_path, output_path, seed=7)

    def test_review_ids_and_order_are_reproducible(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "source.csv"
            self.create_first_review(input_path)
            output_a = root / "a.csv"
            output_b = root / "b.csv"

            prepare_review.prepare(input_path, output_a, seed=123)
            prepare_review.prepare(input_path, output_b, seed=123)

            self.assertEqual(output_a.read_bytes(), output_b.read_bytes())
            sample_id = prepare_review.stable_review_id("700", "PRIVATE_SENTIMENT_TEXT_0")
            self.assertEqual(
                sample_id,
                prepare_review.stable_review_id("700", "PRIVATE_SENTIMENT_TEXT_0"),
            )

    def test_compare_reports_paired_agreement_without_text_or_row_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_path = root / "source.csv"
            second_path = root / "completed.csv"
            output_dir = root / "private_analysis"
            source_rows = self.create_first_review(input_path)
            selected, _ = prepare_review.select_review_rows(source_rows)
            second_rows = []
            for index, row in enumerate(selected):
                review_id = prepare_review.stable_review_id(
                    row["training_row_index"], row["text"]
                )
                if row["review_label"]:
                    second_label = int(row["review_label"])
                    if len(second_rows) == 0:
                        second_label = (second_label + 1) % 3
                else:
                    second_label = int(row["label_id"])
                second_rows.append(
                    {
                        "review_id": review_id,
                        "text": row["text"],
                        "second_review_label": str(second_label),
                        "second_review_notes": "second note",
                    }
                )
            with second_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(
                    stream, fieldnames=prepare_review.OUTPUT_COLUMNS
                )
                writer.writeheader()
                writer.writerows(second_rows)

            report = compare_reviews.compare(input_path, second_path, output_dir)

            self.assertEqual(report["paired_annotations"], 69)
            self.assertEqual(report["second_review_completed"], 73)
            self.assertEqual(report["ambiguous_cases_completed"], 4)
            self.assertEqual(report["exact_agreements"], 68)
            self.assertAlmostEqual(report["observed_agreement"], 68 / 69)
            self.assertIsNotNone(report["cohen_kappa"])
            self.assertFalse(report["raw_text_in_report"])
            json_report = Path(report["json_path"]).read_text(encoding="utf-8")
            markdown_report = Path(report["markdown_path"]).read_text(encoding="utf-8")
            self.assertNotIn("PRIVATE_SENTIMENT_TEXT_", json_report)
            self.assertNotIn("PRIVATE_SENTIMENT_TEXT_", markdown_report)
            self.assertNotIn('"first_review_label"', json_report)
            self.assertIn("Cohen's kappa", markdown_report)

    def test_changed_and_ambiguous_selection_counts_are_enforced(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "source.csv"
            rows = self.create_first_review(input_path)
            rows[0]["review_label"] = rows[0]["label_id"]
            with self.assertRaisesRegex(ValueError, "expected 69 and 4"):
                prepare_review.select_review_rows(rows)


if __name__ == "__main__":
    unittest.main()
