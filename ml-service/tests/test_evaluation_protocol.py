from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from evaluation_protocol import (  # noqa: E402
    bootstrap_mean_ci,
    both_class_metric_rows,
    calculate_metrics,
    choose_validation_group,
    choose_validation_subject,
    metric_row_has_both_classes,
    rank_biserial_effect,
    select_validation_threshold,
)


class EvaluationProtocolTests(unittest.TestCase):
    def test_validation_subject_is_eligible_and_deterministic(self) -> None:
        counts = {
            "01": (80, 20),
            "02": (60, 40),
            "03": (50, 50),
            "04": (99, 1),
        }
        selected = choose_validation_subject(counts, "01", min_class_windows=10)
        self.assertEqual(selected, "02")

    def test_validation_subject_rotation_precedes_ratio_match(self) -> None:
        counts = {
            "01": (80, 20),
            "02": (60, 40),
            "03": (50, 50),
            "04": (99, 1),
        }
        selected = choose_validation_subject(
            counts,
            "01",
            min_class_windows=10,
            prior_validation_uses={"02": 1, "03": 0},
        )
        self.assertEqual(selected, "03")

    def test_validation_group_is_deterministic_and_excludes_test_subject(self) -> None:
        counts = {
            "01": (80, 20),
            "02": (70, 30),
            "03": (60, 40),
            "04": (50, 50),
            "05": (40, 60),
            "06": (30, 70),
            "07": (20, 80),
        }
        first = choose_validation_group(
            counts,
            "01",
            group_size=3,
            min_group_class_windows=20,
        )
        second = choose_validation_group(
            counts,
            "01",
            group_size=3,
            min_group_class_windows=20,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 3)
        self.assertNotIn("01", first)

    def test_validation_group_prioritizes_less_used_subjects(self) -> None:
        counts = {
            subject: (50, 50)
            for subject in ("01", "02", "03", "04", "05", "06", "07")
        }
        selected = choose_validation_group(
            counts,
            "01",
            group_size=2,
            min_group_class_windows=20,
            prior_validation_uses={"02": 2, "03": 1},
        )
        self.assertNotIn("02", selected)
        self.assertNotIn("03", selected)

    def test_threshold_maximizes_validation_balanced_accuracy(self) -> None:
        labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
        probabilities = np.asarray([0.1, 0.4, 0.35, 0.8])
        threshold, score = select_validation_threshold(labels, probabilities)
        # Both 0.35 and 0.5 reach 0.75; the documented tie-breaker selects
        # the candidate closest to the conventional 0.5 threshold.
        self.assertAlmostEqual(threshold, 0.5)
        self.assertAlmostEqual(score, 0.75)

    def test_single_class_metrics_remain_explicitly_undefined(self) -> None:
        metrics = calculate_metrics(
            np.ones(4, dtype=np.int8),
            np.asarray([0.9, 0.8, 0.7, 0.6]),
            threshold=0.5,
        )
        self.assertTrue(math.isnan(float(metrics["balanced_accuracy"])))
        self.assertTrue(math.isnan(float(metrics["specificity"])))
        self.assertTrue(math.isnan(float(metrics["roc_auc"])))
        self.assertEqual(metrics["sensitivity_recall"], 1.0)

    def test_common_metric_cohort_requires_both_classes(self) -> None:
        two_class = {"tn": 4, "fp": 1, "fn": 2, "tp": 3}
        alert_only = {"tn": 4, "fp": 1, "fn": 0, "tp": 0}
        fatigue_only = {"tn": 0, "fp": 0, "fn": 2, "tp": 3}
        self.assertTrue(metric_row_has_both_classes(two_class))
        self.assertFalse(metric_row_has_both_classes(alert_only))
        self.assertFalse(metric_row_has_both_classes(fatigue_only))
        self.assertEqual(
            both_class_metric_rows([two_class, alert_only, fatigue_only]),
            [two_class],
        )

    def test_bootstrap_is_reproducible(self) -> None:
        first = bootstrap_mean_ci([0.5, 0.6, 0.7], resamples=500, seed=7)
        second = bootstrap_mean_ci([0.5, 0.6, 0.7], resamples=500, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first[-1], 3)

    def test_rank_biserial_sign_favors_first_model(self) -> None:
        effect = rank_biserial_effect(np.asarray([0.1, 0.2, -0.01]))
        self.assertGreater(effect, 0)


if __name__ == "__main__":
    unittest.main()

