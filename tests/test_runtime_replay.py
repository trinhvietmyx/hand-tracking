"""Tests for chronological GestureGate replay metrics on validation timelines."""

from dataclasses import replace
import unittest
from pathlib import Path
from types import SimpleNamespace

from hand_tracking.config import load_config
from hand_tracking.runtime_replay import (
    always_background_metrics,
    replay_gate_stream,
    score_events,
    select_threshold,
)


class EventScoringTests(unittest.TestCase):
    def test_adjacent_pair_requires_both_confirmations_in_order(self):
        context = {"subject_id": "s", "video_id": "v"}
        events = [
            {**context, "event_id": "first", "label": "SWIPE_LEFT", "start_ms": 100, "end_ms": 200},
            {**context, "event_id": "second", "label": "SWIPE_UP", "start_ms": 233, "end_ms": 400,
             "previous_adjacent_event_id": "first"},
        ]
        second = {**context, "timestamp_ms": 300, "gesture": "SWIPE_UP"}
        for first_time, expected in ((150, 1), (360, 0)):
            first = {**context, "timestamp_ms": first_time, "gesture": "SWIPE_LEFT"}
            result = score_events(events, [first, second], {"v": 1000})
            self.assertEqual(result["adjacent_distinct_gestures"], {
                "pairs": 1, "second_detected": 1, "both_detected_in_order": expected,
            })

    def test_second_confirmation_inside_same_ongoing_gesture_is_a_duplicate(self):
        event = {"subject_id": "s", "video_id": "v", "event_id": "e", "label": "SWIPE_RIGHT",
                 "start_ms": 100, "end_ms": 900}
        confirmations = [
            {"subject_id": "s", "video_id": "v", "timestamp_ms": time, "gesture": "SWIPE_RIGHT"}
            for time in (300, 700)
        ]
        report = score_events([event], confirmations, {"v": 1000})
        self.assertEqual(report["detected_events"], 1)
        self.assertEqual(report["duplicate_confirmations"], 1)
        self.assertEqual(report["wrong_direction_confirmations"], 0)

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
    def test_left_or_right_can_follow_up_without_background_only_with_fresh_horizontal_motion(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        up = [
            {"timestamp_ms": time, "prediction": "SWIPE_UP", "confidence": 0.995, "upward_motion": True}
            for time in (0, 50, 100)
        ]
        for direction in ("SWIPE_LEFT", "SWIPE_RIGHT"):
            for onset in (200, 350, 1900):
                with self.subTest(direction=direction, onset=onset):
                    burst = [
                        {"timestamp_ms": onset + offset, "prediction": direction, "confidence": 0.995,
                         "recent_gesture_motion": offset < 100, "clear_horizontal_motion": offset == 50}
                        for offset in (0, 50, 100)
                    ]
                    ordinary = [{**row, "clear_horizontal_motion": False} for row in burst]
                    self.assertEqual([row["gesture"] for row in replay_gate_stream(up + ordinary, config)],
                                     ["SWIPE_UP"])
                    result = replay_gate_stream(up + burst, config)
                    expected = ["SWIPE_UP"] if onset == 200 else ["SWIPE_UP", direction]
                    self.assertEqual([row["gesture"] for row in result], expected)
                    self.assertEqual(result[-1]["horizontal_after_up"], onset != 200)
        stale = [
            {"timestamp_ms": 2000 + offset, "prediction": "SWIPE_LEFT", "confidence": 0.995,
             "recent_gesture_motion": offset < 151, "clear_horizontal_motion": offset == 0}
            for offset in (0, 50, 151)
        ]
        self.assertEqual([row["gesture"] for row in replay_gate_stream(up + stale, config)], ["SWIPE_UP"])

    def test_background_aperture_can_confirm_one_zoom_pair_after_reacquisition(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        throw = [
            {"timestamp_ms": time, "prediction": "SWIPE_DOWN", "confidence": 0.995}
            for time in (0, 50, 100)
        ]
        loss = [
            {"timestamp_ms": 1000, "no_hand": True},
            {"timestamp_ms": 1000, "reset": True},
            {"timestamp_ms": 2000, "no_hand": False},
        ]

        def background(timestamps, *, aperture=None, still=False):
            return [{"timestamp_ms": time, "prediction": "BACKGROUND", "confidence": 0.998,
                     "aperture_zoom": aperture, "zoom_fingers_still": still}
                    for time in timestamps]

        opening = background((3050, 3100, 3150), aperture="ZOOM_IN")
        early_pinch = background((3250, 3300, 3350), aperture="ZOOM_OUT")
        hold = background(range(3400, 3700, 50), still=True)
        pinch = background((3700, 3750, 3800), aperture="ZOOM_OUT")
        another_opening = background((5900, 5950, 6000), aperture="ZOOM_IN")
        pair = opening + early_pinch + hold + pinch + another_opening
        confirmed = replay_gate_stream(throw + loss + pair, config)

        self.assertEqual([(row["timestamp_ms"], row["gesture"], row["source"]) for row in confirmed], [
            (100, "SWIPE_DOWN", "model"), (3150, "ZOOM_IN", "aperture"), (3800, "ZOOM_OUT", "aperture"),
        ])
        self.assertIsNone(confirmed[-1]["confidence"])
        self.assertEqual(replay_gate_stream(throw + pair, config), confirmed[:1])
        expired = background((12050, 12100, 12150), aperture="ZOOM_IN")
        self.assertEqual(replay_gate_stream(throw + loss + expired, config), confirmed[:1])

    def test_new_zoom_motion_can_follow_throw_after_a_long_hand_absence(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        throw = [
            {"timestamp_ms": time, "prediction": "SWIPE_DOWN", "confidence": 0.995}
            for time in (0, 50, 100)
        ]
        for absent_ms, recent_motion in ((1000, True), (999, True), (1000, False)):
            with self.subTest(absent_ms=absent_ms, recent_motion=recent_motion):
                hand_returns = [
                    {"timestamp_ms": 1000, "no_hand": True},
                    {"timestamp_ms": 1000, "reset": True},
                    {"timestamp_ms": 1000 + absent_ms, "no_hand": False},
                ]
                zoom = [
                    {"timestamp_ms": time, "prediction": "ZOOM_IN", "confidence": 0.995,
                     "zoom_motion": True, "recent_gesture_motion": recent_motion}
                    for time in (3100, 3150, 3200)
                ]
                confirmed = replay_gate_stream(throw + hand_returns + zoom, config)
                expected = ["SWIPE_DOWN", "ZOOM_IN"] if absent_ms >= 1000 and recent_motion else ["SWIPE_DOWN"]
                self.assertEqual([row["gesture"] for row in confirmed], expected)

    def test_zoom_out_ema_filters_confidence_spike_and_restarts_after_interruption(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        config = replace(config, confidence_threshold=0.975, zoom_out_confidence_ema_alpha=0.8)
        steps = [
            {"timestamp_ms": time, "prediction": "ZOOM_OUT", "confidence": score,
             "zoom_motion": True}
            for time, score in ((0, 0.95), (50, 0.98), (100, 0.98), (150, 0.98), (200, 0.98))
        ]

        baseline = replay_gate_stream(steps, replace(config, zoom_out_confidence_ema_alpha=None))
        self.assertEqual([row["timestamp_ms"] for row in baseline], [150])
        self.assertEqual(replay_gate_stream(steps[:-1], config), [])
        self.assertEqual([row["timestamp_ms"] for row in replay_gate_stream(steps, config)], [200])

        for interruption in (
            {"timestamp_ms": 25, "reset": True},
            {"timestamp_ms": 25, "prediction": "BACKGROUND", "confidence": 0.999},
        ):
            confirmed = replay_gate_stream([steps[0], interruption, *steps[1:]], config)
            self.assertEqual([row["timestamp_ms"] for row in confirmed], [150])

    def test_zoom_out_ema_cannot_rescue_a_low_raw_confidence(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        config = replace(config, confidence_threshold=0.975, zoom_out_confidence_ema_alpha=0.8)
        steps = [
            {"timestamp_ms": time, "prediction": "ZOOM_OUT", "confidence": score,
             "zoom_motion": True}
            for time, score in ((0, 0.999), (50, 0.999), (100, 0.974))
        ]

        self.assertEqual(replay_gate_stream(steps, config), [])

    def test_strong_throw_up_can_follow_another_command_but_cannot_repeat_without_background(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, up_motion_confidence_threshold=0.92,
            up_motion_min_displacement=0.02, stable_ms=100, min_predictions=3,
            cooldown_ms=750, background_ms=300, gesture_switch_stable_ms=250,
            right_motion_min_displacement=0.0, late_switch_motion_predictions=None,
        )
        def upward_steps(*timestamps):
            return [{
                "timestamp_ms": timestamp, "prediction": "SWIPE_UP", "confidence": 0.95,
                "upward_motion": True, "strong_upward_motion": True,
            } for timestamp in timestamps]

        stream = [{"timestamp_ms": timestamp, "prediction": "SWIPE_DOWN", "confidence": 0.995}
                  for timestamp in (0, 50, 100)]
        stream.extend(upward_steps(800, 847, 894))
        stream.append({"timestamp_ms": 1100, "reset": True})
        stream.extend(upward_steps(1150, 1197, 1244, 2400, 2450, 2500))
        stream.extend({"timestamp_ms": timestamp, "prediction": "BACKGROUND", "confidence": 0.999}
                      for timestamp in range(2600, 2901, 50))
        stream.extend(upward_steps(2950, 2997, 3044))
        result = replay_gate_stream(stream, config)
        self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in result],
                         [(100, "SWIPE_DOWN"), (1244, "SWIPE_UP"), (3044, "SWIPE_UP")])

    def test_quick_gesture_switch_requires_recent_motion_and_does_not_repeat(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, stable_ms=100, min_predictions=3,
            cooldown_ms=750, background_ms=300, gesture_switch_stable_ms=100,
            right_motion_min_displacement=0.0, late_switch_motion_predictions=None,
        )
        # LEFT confirms at 100 ms and repeated LEFT predictions remain blocked.
        left = [{"timestamp_ms": t, "prediction": "SWIPE_LEFT", "confidence": 0.995}
                for t in range(0, 301, 50)]
        for start, stop, motion, expected in (
            (350, 1500, True, [(100, "SWIPE_LEFT"), (450, "SWIPE_DOWN")]),
            (350, 400, True, [(100, "SWIPE_LEFT")]),
            (350, 450, False, [(100, "SWIPE_LEFT")]),
            (650, 900, True, [(100, "SWIPE_LEFT")]),
        ):
            with self.subTest(start=start, stop=stop, motion=motion):
                down = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995,
                         "recent_gesture_motion": motion} for t in range(start, stop + 1, 50)]
                confirmations = replay_gate_stream(left + down, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in confirmations], expected)

    def test_late_throw_switch_needs_two_fresh_motion_predictions_without_background(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, stable_ms=100, min_predictions=3,
            cooldown_ms=750, background_ms=300, gesture_switch_stable_ms=100,
            late_switch_motion_predictions=2, right_motion_min_displacement=0.0,
        )
        left = [{"timestamp_ms": t, "prediction": "SWIPE_LEFT", "confidence": 0.995}
                for t in (0, 50, 100, 950, 1000, 1050)]
        for motion_at, expected in (
            ({1100, 1150}, [(100, "SWIPE_LEFT"), (1200, "SWIPE_DOWN")]),
            ({1150}, [(100, "SWIPE_LEFT")]),
            ({1100, 1110}, [(100, "SWIPE_LEFT")]),
            (set(), [(100, "SWIPE_LEFT")]),
        ):
            with self.subTest(motion_at=motion_at):
                down = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995,
                         "recent_gesture_motion": t in motion_at} for t in (1100, 1110, 1150, 1200)]
                confirmations = replay_gate_stream(left + down, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in confirmations], expected)

    def test_zoom_gestures_confirm_in_both_directions_without_background(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, zoom_in_motion_confidence_threshold=0.97,
            zoom_in_recent_motion_confidence_threshold=0.92, zoom_out_recent_motion_confidence_threshold=0.975,
            stable_ms=100, min_predictions=3, cooldown_ms=750, background_ms=300,
            gesture_switch_stable_ms=100, late_switch_motion_predictions=2, right_motion_min_displacement=0.0,
            zoom_rearm_hold_ms=None,
        )
        spread = [{"timestamp_ms": t, "prediction": "ZOOM_IN", "confidence": 0.94,
                   "stationary_wrist": True, "zoom_motion": True, "steady_finger_spread": True,
                   "recent_gesture_motion": t != 100} for t in (0, 50, 100, 850, 900, 950)]
        pinch = [{"timestamp_ms": t, "prediction": "ZOOM_OUT", "confidence": 0.98,
                  "stationary_wrist": True, "zoom_motion": True, "recent_gesture_motion": True}
                 for t in (975, 1025, 1075, 1125)]
        for candidate, expected in (
            (pinch, [(100, "ZOOM_IN"), (1125, "ZOOM_OUT")]),
            ([{**p, "recent_gesture_motion": False} for p in pinch], [(100, "ZOOM_IN")]),
            ([{**p, "zoom_motion": False} for p in pinch], [(100, "ZOOM_IN")]),
        ):
            confirmations = replay_gate_stream(spread + candidate, config)
            self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in confirmations], expected)

    def test_zoom_return_does_not_send_a_command_until_a_hold_and_new_motion(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, zoom_in_motion_confidence_threshold=0.97,
            zoom_in_recent_motion_confidence_threshold=0.92, zoom_out_recent_motion_confidence_threshold=0.975,
            stable_ms=100, min_predictions=3, cooldown_ms=750, background_ms=300,
            gesture_switch_stable_ms=100, late_switch_motion_predictions=2, right_motion_min_displacement=0.0,
            zoom_rearm_hold_ms=225, zoom_out_rearmed_confidence_threshold=None,
        )
        for first, opposite in (("ZOOM_IN", "ZOOM_OUT"), ("ZOOM_OUT", "ZOOM_IN")):
            with self.subTest(first=first):
                first_motion = [{"timestamp_ms": t, "prediction": first, "confidence": 0.995,
                                 "zoom_motion": True, "recent_gesture_motion": True, "zoom_fingers_still": False}
                                for t in (0, 50, 100)]
                immediate_return = [{**first_motion[0], "prediction": opposite, "timestamp_ms": t}
                                    for t in (450, 500, 550, 600)]
                hold = [{**first_motion[0], "timestamp_ms": t, "zoom_motion": False,
                         "recent_gesture_motion": False, "zoom_fingers_still": True}
                        for t in (650, 700, 750, 800, 850, 900)]
                intentional_reverse = [{**immediate_return[0], "timestamp_ms": t} for t in (1050, 1100, 1150)]

                without_hold = replay_gate_stream(first_motion + immediate_return + intentional_reverse, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in without_hold], [(100, first)])
                with_hold = replay_gate_stream(first_motion + immediate_return + hold + intentional_reverse, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in with_hold],
                                 [(100, first), (1150, opposite)])
                tracking_gap = {"timestamp_ms": 925, "reset": True}
                after_gap = replay_gate_stream(first_motion + hold + [tracking_gap] + intentional_reverse, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in after_gap], [(100, first)])
                throw = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995,
                          "recent_gesture_motion": True} for t in (400, 450, 500)]
                after_throw = replay_gate_stream(first_motion + throw, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in after_throw],
                                 [(100, first), (500, "SWIPE_DOWN")])

    def test_stream7_only_lowers_zoom_out_threshold_for_a_complete_pinch_after_a_hold(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        spread = [{"timestamp_ms": t, "prediction": "ZOOM_IN", "confidence": 0.96,
                   "zoom_motion": True, "steady_finger_spread": True,
                   "recent_gesture_motion": True, "zoom_fingers_still": False} for t in (0, 50, 100)]
        hold = [{"timestamp_ms": t, "prediction": "ZOOM_IN", "confidence": 0.8,
                 "zoom_fingers_still": True} for t in range(150, 451, 50)]
        pinch = [{"timestamp_ms": t, "prediction": "ZOOM_OUT", "confidence": confidence,
                  "zoom_motion": True, "recent_gesture_motion": True, "zoom_fingers_still": still}
                 for t, confidence, still in ((600, 0.8526, False), (647, 0.8911, False), (709, 0.8768, True))]
        brief_pinch = [*pinch[:2], {**pinch[2], "timestamp_ms": 693}, {**pinch[2], "timestamp_ms": 750}]
        for steps, expected in (
            (spread + pinch, [(100, "ZOOM_IN")]),
            (spread + hold[:4] + pinch, [(100, "ZOOM_IN")]),
            (spread + hold + brief_pinch, [(100, "ZOOM_IN")]),
            (spread + hold + pinch, [(100, "ZOOM_IN"), (709, "ZOOM_OUT")]),
        ):
            with self.subTest(steps=len(steps), last_timestamp=steps[-1]["timestamp_ms"]):
                confirmations = replay_gate_stream(steps, config)
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in confirmations], expected)

    def test_only_zoom_in_can_use_steady_finger_spread_at_lower_confidence(self):
        config = SimpleNamespace(
            confidence_threshold=0.99, zoom_in_motion_confidence_threshold=0.97,
            stable_ms=100, min_predictions=3, cooldown_ms=750, background_ms=300,
            gesture_switch_stable_ms=None, zoom_rearm_hold_ms=None,
            right_motion_min_displacement=0.0,
        )
        for label, confidence, motion, steady, expected in (
            ("ZOOM_IN", 0.98, True, True, "ZOOM_IN"),
            ("ZOOM_IN", 0.98, True, False, None),
            ("ZOOM_IN", 0.96, True, True, None),
            ("ZOOM_IN", 0.995, False, False, None),
            ("ZOOM_IN", 0.995, True, False, "ZOOM_IN"),
            ("ZOOM_OUT", 0.98, True, True, None),
        ):
            with self.subTest(label=label, confidence=confidence, steady=steady):
                stream = [{
                    "timestamp_ms": timestamp, "prediction": label, "confidence": confidence,
                    "stationary_wrist": True, "zoom_motion": motion, "steady_finger_spread": steady,
                } for timestamp in range(0, 1501, 50)]
                confirmations = replay_gate_stream(stream, config)
                expected_rows = [(100, expected)] if expected is not None else []
                self.assertEqual([(p["timestamp_ms"], p["gesture"]) for p in confirmations], expected_rows)

    def test_stream_replay_applies_stability_prediction_count_and_background_cooldown(self):
        config = SimpleNamespace(
            confidence_threshold=0.8, stable_ms=150, min_predictions=3,
            cooldown_ms=1000, background_ms=300,
            gesture_switch_stable_ms=None,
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
