"""Tests for chronological GestureGate replay metrics on validation timelines."""

from dataclasses import replace
import unittest
from pathlib import Path
from types import SimpleNamespace

from hand_tracking.config import load_config
from hand_tracking.labels import Gesture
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
        result = always_background_metrics([0, 0, 0, 1, 2, 3, 4, 5, 6])

        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_precision"], 1 / 21)
        self.assertAlmostEqual(result["balanced_accuracy"], 1 / 7)
        self.assertAlmostEqual(result["macro_f1"], 0.5 / 7)
        self.assertEqual(result["confusion_matrix"][0], [3, 0, 0, 0, 0, 0, 0])
        self.assertEqual(result["confusion_matrix"][4], [1, 0, 0, 0, 0, 0, 0])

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
    def test_startup_requires_recent_motion_and_higher_confidence(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        burst = [{"timestamp_ms": time, "prediction": "SWIPE_LEFT", "confidence": 0.999,
                  "recent_gesture_motion": True, "startup_window": True}
                 for time in (0, 50, 100)]
        without_motion = [{**row, "recent_gesture_motion": False} for row in burst]
        without_confidence = [{**row, "confidence": 0.995} for row in burst]
        self.assertEqual(replay_gate_stream(without_motion, config), [])
        self.assertEqual(replay_gate_stream(without_confidence, config), [])
        self.assertEqual([row["gesture"] for row in replay_gate_stream(burst, config)], ["SWIPE_LEFT"])

    def test_throw_motion_support_only_accepts_stable_right_and_down_predictions(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for label, score in (("SWIPE_RIGHT", 0.96), ("SWIPE_DOWN", 0.75)):
            with self.subTest(label=label):
                burst = [{"timestamp_ms": time, "prediction": label, "confidence": score,
                          "stationary_wrist": True, "throw_motion_supported": True}
                         for time in (0, 50, 100, 950, 1000, 1050)]
                self.assertEqual(replay_gate_stream(burst, replace(config, throw_motion_assist=False)), [])
                self.assertEqual(replay_gate_stream(burst[:2], config), [])
                self.assertEqual(replay_gate_stream([{**row, "throw_motion_supported": False} for row in burst], config), [])
                self.assertEqual(replay_gate_stream([{**row, "confidence": 0.60} for row in burst], config), [])
                confirmed = replay_gate_stream(burst, config)
                self.assertEqual([(row["timestamp_ms"], row["gesture"], row["confidence"]) for row in confirmed],
                                 [(100, label, score)])

    def test_assisted_right_needs_a_strong_final_prediction(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        evidence = [{"timestamp_ms": time, "prediction": "SWIPE_RIGHT", "confidence": score,
                     "throw_motion_supported": True}
                    for time, score in ((0, 0.88), (50, 0.98), (100, 0.94), (150, 0.87))]
        self.assertEqual(replay_gate_stream(evidence, config), [])
        final = {**evidence[-1], "timestamp_ms": 200, "confidence": 0.96}
        result = replay_gate_stream(evidence + [final], config)
        self.assertEqual([(row["timestamp_ms"], row["gesture"]) for row in result], [(200, "SWIPE_RIGHT")])

    def test_horizontal_flick_confirms_quickly_only_with_confident_direction_evidence(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for label in ("SWIPE_LEFT", "SWIPE_RIGHT"):
            with self.subTest(label=label):
                burst = [{"timestamp_ms": t, "prediction": label, "confidence": 0.985,
                          "stationary_wrist": True, "horizontal_flick": True}
                         for t in (0, 50, 100)]
                self.assertEqual(replay_gate_stream(burst[:1], config), [])
                self.assertEqual(replay_gate_stream([{**r, "horizontal_flick": False} for r in burst], config), [])
                self.assertEqual(replay_gate_stream([{**r, "confidence": 0.96} for r in burst], config), [])
                confirmed = replay_gate_stream(burst, config)
                self.assertEqual([(r["timestamp_ms"], r["gesture"]) for r in confirmed], [(50, label)])

    def test_horizontal_stroke_requires_fresh_evidence_and_blocks_return(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for first, reverse in ((Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT),
                               (Gesture.SWIPE_RIGHT, Gesture.SWIPE_LEFT)):
            def stroke(t, direction):
                return dict(timestamp_ms=t, prediction=direction.name,
                            confidence=0.86, horizontal_stroke=direction)

            pair = [stroke(0, first), stroke(50, first)]
            self.assertEqual(replay_gate_stream(pair, replace(config, throw_motion_assist=False)), [])
            self.assertEqual(replay_gate_stream([dict(x, confidence=0.6) for x in pair], config), [])
            self.assertEqual(replay_gate_stream([dict(x, startup_window=True) for x in pair], config), [])
            self.assertEqual(replay_gate_stream([pair[0], {"timestamp_ms": 30, "reset": True}, pair[1]], config), [])
            steps = pair + [stroke(t, reverse) for t in (700, 750, 800, 850)]
            steps += [dict(timestamp_ms=900, prediction="BACKGROUND", confidence=0.999),
                      stroke(1200, reverse), stroke(1250, reverse)]
            result = replay_gate_stream(steps, config)
            self.assertEqual([(r["timestamp_ms"], r["gesture"]) for r in result],
                             [(50, first.name), (1250, reverse.name)])

    def test_held_left_prediction_does_not_rearm_on_wrist_stillness(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        def left(t, still=False):
            return dict(timestamp_ms=t, prediction="SWIPE_LEFT", confidence=0.998,
                        stationary_wrist=still, horizontal_hand_still=still,
                        clear_horizontal_motion=not still, recent_gesture_motion=not still)

        first = [left(t) for t in (0, 50, 100)]
        hold = [left(t, True) for t in range(300, 951, 50)]
        returning = [left(t) for t in (1000, 1050, 1100)]
        events = replay_gate_stream(first + hold + returning, config)
        self.assertEqual([e["timestamp_ms"] for e in events], [100])
        rest = [dict(timestamp_ms=t, prediction="BACKGROUND", confidence=0.999)
                for t in (1150, 1300, 1450)]
        fresh = [left(t) for t in (1500, 1550, 1600)]
        self.assertEqual([e["timestamp_ms"] for e in replay_gate_stream(first + hold + rest + fresh, config)],
                         [100, 1600])

    def test_stroke_accepts_one_slightly_early_sample_but_not_a_short_burst(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for duration, expected in ((31, []), (46, [46]), (50, [50])):
            steps = [dict(timestamp_ms=t, prediction="BACKGROUND", confidence=0.65,
                          horizontal_stroke=Gesture.SWIPE_LEFT) for t in (0, duration)]
            self.assertEqual([r["timestamp_ms"] for r in replay_gate_stream(steps, config)], expected)

    def test_horizontal_return_requires_rest_or_directional_flick(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for first, reverse in ((Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT),
                               (Gesture.SWIPE_RIGHT, Gesture.SWIPE_LEFT)):
            def stroke(t, direction, flick=False):
                return dict(timestamp_ms=t, prediction=direction.name, confidence=0.86,
                            horizontal_stroke=direction, horizontal_hand_still=False,
                            horizontal_flick=flick)

            initial = [stroke(t, first) for t in (0, 50)]
            returning = [stroke(t, reverse) for t in (850, 900, 950)]
            self.assertEqual([r["gesture"] for r in replay_gate_stream(initial + returning, config)],
                             [first.name])
            rest = [dict(timestamp_ms=t, prediction="BACKGROUND", confidence=0.8,
                         horizontal_hand_still=True) for t in (1000, 1100, 1200)]
            fresh = [stroke(t, reverse) for t in (1350, 1400)]
            self.assertEqual([r["gesture"] for r in replay_gate_stream(initial + returning + rest + fresh, config)],
                             [first.name, reverse.name])
            flick = [stroke(t, reverse, flick=True) for t in (850, 900)]
            self.assertEqual([r["gesture"] for r in replay_gate_stream(initial + flick, config)],
                             [first.name, reverse.name])

    def test_compact_horizontal_turn_supports_moderate_model_score_only_with_geometry(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for direction in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
            with self.subTest(direction=direction):
                pair = [dict(timestamp_ms=t, prediction=direction.name, confidence=0.58,
                             horizontal_stroke=direction, horizontal_hand_still=False)
                        for t in (0, 50)]
                self.assertEqual(replay_gate_stream(pair, config), [])
                turns = [dict(step, compact_horizontal_turn=True) for step in pair]
                self.assertEqual([row["gesture"] for row in replay_gate_stream(turns, config)],
                                 [direction.name])
                weak = [dict(step, confidence=0.49) for step in turns]
                self.assertEqual(replay_gate_stream(weak, config), [])

    def test_right_flick_accepts_sustained_moderate_score_only_after_horizontal_release(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        right = [dict(timestamp_ms=t, prediction="SWIPE_RIGHT", confidence=score,
                      horizontal_stroke=Gesture.SWIPE_RIGHT, horizontal_flick=True,
                      horizontal_hand_still=False, throw_motion_supported=True)
                 for t, score in ((1000, 0.466), (1063, 0.522))]
        result = replay_gate_stream(right, config)
        self.assertEqual([(r["timestamp_ms"], r["gesture"], r["source"]) for r in result],
                         [(1063, "SWIPE_RIGHT", "horizontal_stroke")])
        self.assertEqual(replay_gate_stream(right[:1], config), [])
        for changes in (dict(horizontal_flick=False), dict(throw_motion_supported=False),
                        dict(horizontal_hand_still=True), dict(horizontal_stroke=None),
                        dict(confidence=0.44), dict(startup_window=True),
                        dict(prediction="SWIPE_LEFT", horizontal_stroke=Gesture.SWIPE_LEFT)):
            with self.subTest(changes=changes):
                self.assertEqual(replay_gate_stream([dict(row, **changes) for row in right], config), [])

        left = [dict(timestamp_ms=t, prediction="SWIPE_LEFT", confidence=0.86,
                     horizontal_stroke=Gesture.SWIPE_LEFT, horizontal_hand_still=False)
                for t in (0, 50)]
        rest = [dict(timestamp_ms=t, prediction="BACKGROUND", confidence=0.99,
                     horizontal_hand_still=True) for t in (400, 500, 600)]
        self.assertEqual([r["gesture"] for r in replay_gate_stream(left + right, config)], ["SWIPE_LEFT"])
        self.assertEqual([r["gesture"] for r in replay_gate_stream(left + rest + right, config)],
                         ["SWIPE_LEFT", "SWIPE_RIGHT"])

    def test_compact_left_can_start_weak_but_must_finish_above_threshold(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for scores, expected in (((0.498, 0.648), [62]), ((0.49, 0.49), []),
                                 ((0.40, 0.65), []), ((0.65, 0.49), [])):
            steps = [dict(timestamp_ms=t, prediction="SWIPE_LEFT", confidence=score,
                          horizontal_stroke=Gesture.SWIPE_LEFT, compact_horizontal_turn=True,
                          horizontal_hand_still=False) for t, score in zip((0, 62), scores)]
            self.assertEqual([r["timestamp_ms"] for r in replay_gate_stream(steps, config)], expected)

    def test_right_tracking_recovery_keeps_return_guard_and_other_labels(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        recovery = [dict(timestamp_ms=t, prediction="SWIPE_RIGHT", confidence=0.93,
                         right_recovery_started_ms=700, startup_window=True,
                         horizontal_hand_still=True) for t in (1350, 1400, 1450)]
        result = replay_gate_stream(recovery, config)
        self.assertEqual([(row["gesture"], row["source"], row["timestamp_ms"]) for row in result],
                         [("SWIPE_RIGHT", "right_tracking_recovery", 1400)])
        uninterrupted = [dict(row, right_recovery_started_ms=None) for row in recovery]
        self.assertEqual(replay_gate_stream(uninterrupted, config), [])
        self.assertEqual(replay_gate_stream([dict(row, confidence=0.89) for row in recovery], config), [])
        self.assertEqual(replay_gate_stream([dict(row, prediction="SWIPE_LEFT") for row in recovery], config), [])
        left = [dict(timestamp_ms=t, prediction="SWIPE_LEFT", confidence=0.995)
                for t in (0, 50, 100)]
        returning = [dict(row, horizontal_hand_still=False) for row in recovery]
        self.assertEqual([row["gesture"] for row in replay_gate_stream(left + returning, config)],
                         ["SWIPE_LEFT"])
        too_early = [dict(row, right_recovery_started_ms=600) for row in recovery]
        self.assertEqual([row["gesture"] for row in replay_gate_stream(left + too_early, config)],
                         ["SWIPE_LEFT"])

    def test_strong_down_with_fresh_motion_can_follow_right_after_cooldown(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        right = [{"timestamp_ms": time, "prediction": "SWIPE_RIGHT", "confidence": 0.995,
                  "rightward_motion": True} for time in (0, 50, 100)]
        down = [{"timestamp_ms": time, "prediction": "SWIPE_DOWN", "confidence": score,
                 "throw_motion_supported": True}
                for time, score in ((2050, 0.86), (2100, 0.91), (2150, 0.995),
                                    (4000, 0.995), (4050, 0.995), (4100, 0.995))]
        weak = [{**row, "confidence": 0.96} for row in down]
        self.assertEqual([row["gesture"] for row in replay_gate_stream(right + weak, config)], ["SWIPE_RIGHT"])
        confirmed = replay_gate_stream(right + down, config)
        self.assertEqual([(row["timestamp_ms"], row["gesture"]) for row in confirmed],
                         [(100, "SWIPE_RIGHT"), (2150, "SWIPE_DOWN")])

    def test_down_can_follow_left_or_up_when_background_never_confirms(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        for prior in ("SWIPE_LEFT", "SWIPE_UP"):
            with self.subTest(prior=prior):
                first = [{"timestamp_ms": t, "prediction": prior, "confidence": 0.995, "upward_motion": True}
                         for t in (0, 50, 100)]
                down = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995,
                         "throw_motion_supported": True} for t in (2000, 2050, 2100)]
                stale = [{**r, "throw_motion_supported": False} for r in down]
                self.assertEqual([r["gesture"] for r in replay_gate_stream(first + stale, config)], [prior])
                result = replay_gate_stream(first + down, config)
                self.assertEqual([(r["timestamp_ms"], r["gesture"]) for r in result],
                                 [(100, prior), (2100, "SWIPE_DOWN")])

    def test_repeated_down_requires_tracked_release_and_new_motion(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        held = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995,
                 "throw_motion_supported": True} for t in (0, 50, 100, 1000, 1050, 1100)]
        lost = [{"timestamp_ms": t, "reset": True} for t in (1150, 1250, 1350, 1450)]
        released = [{"timestamp_ms": t, "prediction": "BACKGROUND", "confidence": 0.90}
                    for t in (1500, 1600, 1700, 1800)]
        new = [{**r, "timestamp_ms": r["timestamp_ms"] + 2000} for r in held[:3]]
        self.assertEqual([r["timestamp_ms"] for r in replay_gate_stream(held + lost + new, config)], [100])
        self.assertEqual([r["timestamp_ms"] for r in replay_gate_stream(held + lost + released + new, config)],
                         [100, 2100])

    def test_landmark_down_flick_can_repeat_without_a_model_prediction(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        first = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995}
                 for t in (0, 50, 100)]
        repeated = [{"timestamp_ms": t, "down_flick": True} for t in (400, 630, 1300, 5000)]
        result = replay_gate_stream(first + repeated, config)
        self.assertEqual([(r["timestamp_ms"], r["source"]) for r in result],
                         [(100, "model"), (630, "down_flick"), (1300, "down_flick")])
        self.assertEqual(replay_gate_stream(repeated, config), [])
        clear_down = [{"timestamp_ms": 250, "down_flick": True, "strong_down_flick": True,
                       "prediction": "SWIPE_UP", "confidence": 0.80}]
        result = replay_gate_stream(clear_down, config)
        self.assertEqual([(r["gesture"], r["source"]) for r in result], [("SWIPE_DOWN", "down_flick")])

    def test_down_return_vetoes_stale_vertical_predictions_but_allows_the_next_down_flick(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        first = [{"timestamp_ms": t, "prediction": "SWIPE_DOWN", "confidence": 0.995}
                 for t in (0, 50, 100)]
        for stale_label in ("SWIPE_DOWN", "SWIPE_UP"):
            with self.subTest(stale_label=stale_label):
                returning = [{"timestamp_ms": t, "prediction": stale_label, "confidence": 0.998,
                              "down_return": True, "throw_motion_supported": True,
                              "upward_motion": True, "strong_upward_motion": True}
                             for t in (1250, 1300, 1350, 1400)]
                new = {"timestamp_ms": 1600, "down_flick": True}
                result = replay_gate_stream(first + returning + [new], config)
                self.assertEqual([(r["timestamp_ms"], r["gesture"]) for r in result],
                                 [(100, "SWIPE_DOWN"), (1600, "SWIPE_DOWN")])

    def test_down_flick_soon_after_up_needs_a_stronger_extension(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        up = [dict(timestamp_ms=t, prediction="SWIPE_UP", confidence=0.995, upward_motion=True)
              for t in (0, 50, 100)]
        down = dict(timestamp_ms=900, prediction="SWIPE_DOWN", confidence=0.89, down_flick=True)
        self.assertEqual([r["gesture"] for r in replay_gate_stream(up + [down], config)], ["SWIPE_UP"])
        for fresh in (dict(down, strong_down_flick=True), dict(down, timestamp_ms=1300)):
            result = replay_gate_stream(up + [fresh], config)
            self.assertEqual([(r["gesture"], r["source"]) for r in result],
                             [("SWIPE_UP", "model"), ("SWIPE_DOWN", "down_flick")])
        model_return = [dict(timestamp_ms=t, prediction="SWIPE_DOWN", confidence=0.995,
                             vertical_flick=True, recent_gesture_motion=True)
                        for t in (800, 850, 900, 950)]
        self.assertEqual([r["gesture"] for r in replay_gate_stream(up + model_return, config)], ["SWIPE_UP"])

    def test_up_flick_repeats_only_after_release_with_fresh_extension(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        up = {"prediction": "SWIPE_UP", "confidence": 0.96, "vertical_flick": True}
        first = [dict(up, timestamp_ms=t) for t in (0, 50, 100)]
        returning = [dict(up, timestamp_ms=t, vertical_flick=False) for t in (150, 300, 450, 600)]
        second = [dict(up, timestamp_ms=t) for t in (750, 800, 850)]
        expected = [(100, "SWIPE_UP"), (850, "SWIPE_UP")]
        result = replay_gate_stream(first + returning + second, config)
        self.assertEqual([(r["timestamp_ms"], r["gesture"]) for r in result], expected)
        held = [dict(up, timestamp_ms=r["timestamp_ms"]) for r in returning]
        self.assertEqual([r["timestamp_ms"] for r in replay_gate_stream(first + held + second, config)], [100])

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
            (spread + hold + [dict(p, pinch_complete=False) for p in pinch], [(100, "ZOOM_IN")]),
            (spread + hold + [dict(p, pinch_complete=i == 2) for i, p in enumerate(pinch)],
             [(100, "ZOOM_IN"), (709, "ZOOM_OUT")]),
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
