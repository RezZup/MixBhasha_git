from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import audit_sentiment_raw_labels as audit


class SentimentRawLabelAuditTests(unittest.TestCase):
    def make_root(self, root: Path) -> tuple[pd.DataFrame, str]:
        data_dir = root / "data"
        results_dir = root / "results"
        data_dir.mkdir()
        results_dir.mkdir()
        train = pd.DataFrame(
            {
                "text": [
                    "Kya mast movie thi!!!",
                    "Movie was not good at all",
                    "Aaj class hai",
                    "Aaj class hai",
                    "bahut bura lagaa 😞",
                    "movie bahut achhi thi",
                    "kal milte hain",
                    "kal milte hain",
                    "kuch khaas nahi",
                ],
                "label": [2, 0, 1, 2, 0, 2, 1, 0, 1],
            }
        )
        train.to_csv(data_dir / "sentiment_raw_train.csv", index=False)
        # These deliberately malformed labels prove the audit does not open either holdout split.
        for split in ("val", "test"):
            (data_dir / f"sentiment_raw_{split}.csv").write_text(
                "text,label\nPRIVATE_HOLDOUT_TEXT,not-a-label\n", encoding="utf-8"
            )
        fingerprint = "a" * 64
        (results_dir / "data_audit.json").write_text(
            json.dumps(
                {
                    "sentiment_raw": {
                        "source": "synthetic fixture",
                        "split_sha256": fingerprint,
                    }
                }
            ),
            encoding="utf-8",
        )
        return train, fingerprint

    def test_training_only_outputs_keep_raw_text_private_and_preserve_inputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train, _ = self.make_root(root)
            train_path = root / "data" / "sentiment_raw_train.csv"
            before = hashlib.sha256(train_path.read_bytes()).hexdigest()

            summary = audit.run(root, models=(), max_review_rows_per_class=10)

            report_dir = root / "reports" / "sentiment_raw_label_quality"
            private_csv = (
                root / "private_analysis" / "sentiment_raw_label_review_PRIVATE.csv"
            )
            self.assertTrue((report_dir / "sentiment_raw_label_quality.json").is_file())
            self.assertTrue((report_dir / "sentiment_raw_label_quality.md").is_file())
            self.assertTrue(private_csv.is_file())
            self.assertTrue(summary["validation_labels_inspected"] is False)
            self.assertTrue(summary["test_labels_inspected"] is False)
            self.assertFalse(summary["automatic_relabeling_performed"])
            self.assertGreater(
                summary["duplicate_conflicts"]["normalized"]["conflicting_groups"], 0
            )
            self.assertIn("neutral_boundary_cue", summary["flag_counts"])
            public_json = (report_dir / "sentiment_raw_label_quality.json").read_text(
                encoding="utf-8"
            )
            public_md = (report_dir / "sentiment_raw_label_quality.md").read_text(
                encoding="utf-8"
            )
            private_text = "bahut bura lagaa"
            self.assertNotIn(private_text, public_json)
            self.assertNotIn(private_text, public_md)
            self.assertIn(private_text, private_csv.read_text(encoding="utf-8"))
            self.assertEqual(
                hashlib.sha256(train_path.read_bytes()).hexdigest(), before
            )
            self.assertEqual(len(train), summary["training_rows"])

    def test_saved_model_inference_is_training_only_and_fingerprint_checked(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train, fingerprint = self.make_root(root)
            model_dir = root / "models" / "sentiment_raw" / "tfidf_svm"
            model_dir.mkdir(parents=True)
            metadata = {
                "task": "sentiment_raw",
                "model": "tfidf_svm",
                "split_sha256": fingerprint,
            }
            (model_dir / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
            (model_dir / "validated.json").write_text(
                json.dumps({"meta": metadata, "metrics": {"macro_f1": 0.99}}),
                encoding="utf-8",
            )
            probabilities = np.tile([0.1, 0.2, 0.7], (len(train), 1))
            seen = []

            def predict(_loaded, frame):
                seen.append(list(frame.columns))
                return probabilities

            with patch.object(audit.core, "load_model", return_value=("stub", None, None)):
                with patch.object(audit.core, "predict_loaded", side_effect=predict):
                    summary = audit.run(root, models=("tfidf_svm",), max_review_rows_per_class=10)

            self.assertEqual(seen, [["text"]])
            self.assertEqual(
                summary["model_inference"][0]["status"], "in_sample_train_inference"
            )
            self.assertNotIn(
                0.99,
                [
                    item.get("validation_macro_f1")
                    for item in summary["model_inference"]
                ],
            )

    def test_model_fingerprint_mismatch_aborts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.make_root(root)
            model_dir = root / "models" / "sentiment_raw" / "tfidf_svm"
            model_dir.mkdir(parents=True)
            (model_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "task": "sentiment_raw",
                        "model": "tfidf_svm",
                        "split_sha256": "b" * 64,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                audit.run(root, models=())


if __name__ == "__main__":
    unittest.main()
