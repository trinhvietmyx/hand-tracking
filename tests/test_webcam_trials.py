import unittest

from scripts.webcam_trials import score_trials


class WebcamTrialScoringTests(unittest.TestCase):
    def test_first_confirmation_counts_and_background_rate(self):
        trials = [
            dict(expected_gesture="SWIPE_RIGHT", start_ms=100, end_ms=300),
            dict(expected_gesture="ZOOM_IN", start_ms=1100, end_ms=1300),
            dict(expected_gesture="ZOOM_OUT", start_ms=2100, end_ms=2300),
            dict(expected_gesture="BACKGROUND", start_ms=3000, end_ms=63000),
        ]
        confirmations = [
            dict(timestamp_ms=200, gesture="SWIPE_RIGHT"),
            dict(timestamp_ms=400, gesture="SWIPE_RIGHT"),
            dict(timestamp_ms=500, gesture="SWIPE_UP"),
            dict(timestamp_ms=1200, gesture="ZOOM_OUT"),
            dict(timestamp_ms=1300, gesture="ZOOM_IN"),
            dict(timestamp_ms=5000, gesture="SWIPE_UP"),
        ]
        report = score_trials(trials, confirmations)
        self.assertEqual(report["totals"], {
            "trials": 3, "correct": 1, "missed": 1, "wrong": 1, "duplicates": 1,
        })
        self.assertEqual(report["background_confirmations_per_minute"], 1.0)
        self.assertEqual(report["background_confirmations"], 1)

    def test_overlapping_windows_are_rejected(self):
        trials = [
            dict(expected_gesture="SWIPE_RIGHT", start_ms=0, end_ms=300),
            dict(expected_gesture="ZOOM_OUT", start_ms=700, end_ms=900),
        ]
        with self.assertRaisesRegex(ValueError, "overlap"):
            score_trials(trials, [])
