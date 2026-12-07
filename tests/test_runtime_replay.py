"""Tests for chronological GestureGate replay metrics on validation timelines."""

import unittest
from types import SimpleNamespace

from hand_tracking.runtime_replay import (
    always_background_metrics,
    replay_gate_stream,
    score_events,
    select_threshold,
)


class EventScoringTests(unittest.TestCase):
    def test_always_background_baseline_reports_imbalance_and_macro_metrics(self):
        result = always_background_metrics([0, 0, 1, 2, 3, 4])

        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_precision"], 1 / 15)
        self.assertAlmostEqual(result["balanced_accuracy"], 0.2)
        self.assertAlmostEqual(result["macro_f1"], 0.1)
        self.assertEqual(result["confusion_matrix"][0], [2, 0, 0, 0, 0])
        self.assertEqual(result["confusion_matrix"][4], [1, 0, 0, 0, 0])

    def test_scores_detection_miss_wrong_direction_duplicate_and_background_action(self):
        events = [
            {"subject_id": "S1", "video_id": "V1", "event_id": "e1",
             "label": "SWIPE_LEFT", "start_ms": 100, "end_ms": 200},
            {"subject_id": "S1", "video_id": "V1", "event_id": "e2",
             "label": "SWIPE_RIGHT", "start_ms": 400, "end_ms": 500},
            {"subject_id": "S1", "video_id": "V1", "event_id": "e3",
             "label": "SWIPE_UP", "start_ms": 700, "end_ms": 800},
        ]
        confirmations = [
            {"subject_id": "S1", "video_id": "V1", "timestamp_ms": 250,
             "gesture": "SWIPE_LEFT", "actual_label": "BACKGROUND"},
            {"subject_id": "S1", "video_id": "V1", "timestamp_ms": 270,
             "gesture": "SWIPE_LEFT", "actual_label": "BACKGROUND"},
            {"subject_id": "S1", "video_id": "V1", "timestamp_ms": 450,
             "gesture": "SWIPE_DOWN", "actual_label": "SWIPE_RIGHT"},
            {"subject_id": "S1", "video_id": "V1", "timestamp_ms": 1000,
             "gesture": "SWIPE_DOWN", "actual_label": "BACKGROUND"},
        ]

        result = score_events(events, confirmations, {"V1": 6000})

        self.assertEqual(result["gesture_events"], 3)
        self.assertEqual(result["detected_events"], 1)
        self.assertEqual(result["missed_events"], 2)
        self.assertEqual(result["wrong_direction_confirmations"], 1)
        self.assertEqual(result["duplicate_confirmations"], 1)
        self.assertEqual(result["background_false_activations"], 1)
        self.assertAlmostEqual(result["false_activations_per_background_minute"], 10.0)
        self.assertEqual(result["signed_latency_ms"]["p50"], 50.0)
        self.assertAlmostEqual(result["event_macro_recall"], 1 / 3)


class ThresholdSelectionTests(unittest.TestCase):
    def test_applies_subject_level_one_se_then_minimizes_background_activation(self):
        rows = [
            {"threshold": 0.80, "subject_macro_recall": [0.90, 0.80, 0.60],
             "false_activations_per_background_minute": 1.0},
            {"threshold": 0.85, "subject_macro_recall": [1.00, 0.60, 0.80],
             "false_activations_per_background_minute": 0.5},
            {"threshold": 0.90, "subject_macro_recall": [0.70, 0.80, 0.75],
             "false_activations_per_background_minute": 0.1},
        ]

        selected = select_threshold(rows)

        self.assertEqual(selected["threshold"], 0.90)
        self.assertTrue(selected["eligible_one_se"])


class GateReplayTests(unittest.TestCase):
    def test_stream_replay_applies_stability_prediction_count_and_background_cooldown(self):
        config = SimpleNamespace(
            confidence_threshold=0.8, stable_ms=150, min_predictions=3,
            cooldown_ms=1000, background_ms=300,
            right_motion_min_displacement=0.0,
        )
        stream = [
            {"timestamp_ms": 100, "prediction": "SWIPE_LEFT", "confidence": 0.95},
            {"timestamp_ms": 200, "prediction": "SWIPE_LEFT", "confidence": 0.95},
            {"timestamp_ms": 300, "prediction": "SWIPE_LEFT", "confidence": 0.95},
            {"timestamp_ms": 400, "prediction": "SWIPE_LEFT", "confidence": 0.95},
            {"timestamp_ms": 500, "prediction": "SWIPE_LEFT", "confidence": 0.95},
            {"timestamp_ms": 1500, "prediction": "BACKGROUND", "confidence": 0.95},
            {"timestamp_ms": 1799, "prediction": "BACKGROUND", "confidence": 0.95},
            {"timestamp_ms": 1800, "prediction": "BACKGROUND", "confidence": 0.95},
            {"timestamp_ms": 1900, "prediction": "SWIPE_RIGHT", "confidence": 0.95},
            {"timestamp_ms": 2000, "prediction": "SWIPE_RIGHT", "confidence": 0.95},
            {"timestamp_ms": 2100, "prediction": "SWIPE_RIGHT", "confidence": 0.95},
        ]

        confirmations = replay_gate_stream(stream, config)

        self.assertEqual(
            [(row["timestamp_ms"], row["gesture"]) for row in confirmations],
            [(300, "SWIPE_LEFT"), (2100, "SWIPE_RIGHT")],
        )


if __name__ == "__main__":
    unittest.main()
