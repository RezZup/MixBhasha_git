from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
import final_cyberbullying_evaluation as final_eval


class FinalCyberbullyingEvaluationTests(unittest.TestCase):
    def test_explicit_one_time_confirmation_is_required(self):
        with self.assertRaisesRegex(RuntimeError, "EVALUATE_ONCE=True"):
            final_eval._check_evaluate_once(False)
        with self.assertRaisesRegex(RuntimeError, "EVALUATE_ONCE=True"):
            final_eval._check_evaluate_once("True")
        final_eval._check_evaluate_once(True)

    def test_one_time_output_reservation_blocks_reruns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "experiments" / "final"
            lock_path = final_eval._reserve_one_time_run(output_dir, "a" * 64)
            self.assertTrue(lock_path.is_file())
            with self.assertRaisesRegex(FileExistsError, "Reruns and overwrites are blocked"):
                final_eval._reserve_one_time_run(output_dir, "a" * 64)

    def test_saved_test_evaluation_marker_blocks_claim_of_untouched_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prior_result = root / "results" / "cyberbullying7_locked_test.json"
            prior_result.parent.mkdir()
            prior_result.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "cannot be treated as untouched"):
                final_eval._check_no_prior_test_result(root)

    def test_frozen_validation_score_gate_rejects_candidate_version_drift(self):
        with self.assertRaisesRegex(RuntimeError, "expected 0.8127"):
            final_eval._require_frozen_validation_score(
                "tfidf_svm",
                0.813,
                final_eval.ORIGINAL_SVM_VALIDATION_F1,
            )

    def test_svm_version_reconciliation_requires_original_artifact_hash_match(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = []
            report_artifacts = []
            for name in ("model.joblib", "validated.json", "validation_probabilities.npz"):
                path = Path(temp_dir) / name
                path.write_bytes(name.encode("ascii"))
                paths.append(path)
                report_artifacts.append(
                    {
                        "path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
            report = {
                "baseline_artifact_preservation": {
                    "unchanged": True,
                    "artifacts": report_artifacts,
                }
            }
            final_eval._verify_original_svm_artifact_hashes(report, paths)

            paths[0].write_text("different model version", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "experiment-version mismatch"):
                final_eval._verify_original_svm_artifact_hashes(report, paths)


if __name__ == "__main__":
    unittest.main(verbosity=2)
