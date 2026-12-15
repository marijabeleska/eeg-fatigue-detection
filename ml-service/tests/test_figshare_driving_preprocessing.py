from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from preprocess_figshare_driving import (  # noqa: E402
    Trial,
    assign_reaction_time_labels,
    build_windows,
    parse_trials,
    select_window_trials,
    session_identity,
)


class FigshareDrivingPreprocessingTests(unittest.TestCase):
    def test_session_identity_preserves_subject_and_session(self) -> None:
        self.assertEqual(
            session_identity("s01_060926_1n.set"), ("01", "s01_060926_1n")
        )

    def test_strict_event_triplets_support_254_and_255_offsets(self) -> None:
        trials, qc = parse_trials(
            ["251", "253", "254", "252", "253", "255"],
            [10.0, 10.5, 11.0, 20.0, 21.0, 22.0],
        )
        self.assertEqual(len(trials), 2)
        self.assertAlmostEqual(trials[0].local_rt, 0.5)
        self.assertAlmostEqual(trials[1].local_rt, 1.0)
        self.assertEqual(qc["complete_trials"], 2)

    def test_incomplete_event_sequence_is_reported(self) -> None:
        trials, qc = parse_trials(
            ["251", "253", "252", "253", "254"],
            [10.0, 10.5, 20.0, 21.0, 22.0],
        )
        self.assertEqual(len(trials), 1)
        self.assertEqual(qc["missing_response_offset"], 1)

    def test_published_rt_rule_produces_alert_and_fatigue(self) -> None:
        raw_trials = []
        for index, (onset, rt) in enumerate(
            [(0, 1), (10, 1), (20, 1), (200, 3), (210, 3), (220, 3)]
        ):
            raw_trials.append(
                Trial(
                    trial_index=index,
                    deviation_code=251,
                    deviation_onset=float(onset),
                    response_onset=float(onset + rt),
                    response_offset=float(onset + rt + 1),
                    local_rt=float(rt),
                )
            )
        labeled = assign_reaction_time_labels(raw_trials)
        self.assertEqual(labeled[2].label_status, "alert")
        self.assertEqual(labeled[2].label, 0)
        self.assertEqual(labeled[5].label_status, "fatigue")
        self.assertEqual(labeled[5].label, 1)

    def test_window_selection_rejects_previous_response_overlap(self) -> None:
        trials = [
            Trial(0, 251, 10.0, 11.0, 12.0, 1.0, 1.0, 1.0, 0, "alert"),
            Trial(1, 252, 15.0, 16.0, 17.0, 1.0, 1.0, 1.0, 0, "alert"),
            Trial(2, 251, 23.0, 24.0, 25.0, 1.0, 1.0, 1.0, 0, "alert"),
        ]
        selected, excluded = select_window_trials(
            trials, window_seconds=5.0, recording_duration=30.0
        )
        self.assertEqual([trial.trial_index for trial in selected], [0, 2])
        self.assertEqual(excluded[1], "window_overlaps_previous_response")

    def test_window_building_uses_exact_pre_deviation_samples(self) -> None:
        data = np.arange(2 * 100, dtype=np.float64).reshape(2, 100)
        trial = Trial(
            0, 251, 8.0, 9.0, 9.5, 1.0, 1.0, 1.0, 0, "alert"
        )
        windows, labels, starts = build_windows(
            data, sampling_rate=10.0, trials=[trial], window_seconds=5.0
        )
        np.testing.assert_array_equal(windows[0], data[:, 30:80])
        np.testing.assert_array_equal(labels, [0])
        np.testing.assert_allclose(starts, [3.0])


if __name__ == "__main__":
    unittest.main()
