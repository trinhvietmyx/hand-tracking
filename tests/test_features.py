"""Prevent lost global motion, distorted image axes and stale temporal samples."""

import unittest
from pathlib import Path

import numpy as np

from hand_tracking import features
from hand_tracking.config import load_config
from hand_tracking.down_flick import DownFlickStream
from hand_tracking.labels import Gesture
from hand_tracking.right_recovery import RightRecovery


def hand_points():
    points = np.tile([0.25, 0.5], (21, 1)).astype(np.float32)
    points[5] = [0.375, 0.5]
    points[9] = [0.25, 2 / 3]
    points[13] = [0.125, 0.5]
    points[17] = [0.25, 1 / 3]
    points[8] = [0.5, 0.5]
    return points


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.extract = getattr(features, "extract_features", None)
        self.assertTrue(callable(self.extract), "extract_features is not implemented")

    def test_vertical_flick_distinguishes_extension_from_a_folded_return(self):
        for gesture, sign in ((Gesture.SWIPE_UP, -1), (Gesture.SWIPE_DOWN, 1)):
            with self.subTest(gesture=gesture):
                folded = np.zeros((21, 2), dtype=np.float32)
                extended = folded.copy()
                for index, x in zip((5, 9, 13, 17), (-0.36, -0.12, 0.12, 0.36)):
                    folded[index:index + 4, 0] = extended[index:index + 4, 0] = x
                    folded[index:index + 4, 1] = [0.0, 0.40, 0.52, 0.10]
                    extended[index:index + 4, 1] = sign * np.array([0.0, 0.35, 0.75, 1.30])
                amount = np.array([0, 0, 0, 0.35, 0.70, 1, 1, 1], dtype=np.float32)
                sequence = np.zeros((len(amount), 44), dtype=np.float32)
                sequence[:, :42] = (folded + amount[:, None, None] * (extended - folded)).reshape(-1, 42)
                self.assertTrue(features.vertical_throw_flick(sequence, gesture, 20))
                opposite = Gesture.SWIPE_DOWN if gesture == Gesture.SWIPE_UP else Gesture.SWIPE_UP
                self.assertFalse(features.vertical_throw_flick(sequence[::-1], opposite, 20))
                self.assertFalse(features.vertical_throw_flick(sequence[-1:].repeat(8, axis=0), gesture, 20))
                if gesture == Gesture.SWIPE_UP:
                    lowering_wrist = sequence.copy()
                    lowering_wrist[:, -1] = np.linspace(0, 0.04, len(sequence))
                    self.assertFalse(features.vertical_throw_flick(lowering_wrist, gesture, 20))

    def test_raw_down_flick_survives_one_missing_frame_and_requires_a_fresh_fold(self):
        def pose(amount, reach=1.30):
            vector = np.zeros(44, dtype=np.float32)
            points = vector[:42].reshape(21, 2)
            folded = np.array([0.0, 0.40, 0.52, 0.10])
            extended = np.array([0.0, 0.35, 0.75, reach])
            for index, x in zip((5, 9, 13, 17), (-0.36, -0.12, 0.12, 0.36)):
                points[index:index + 4, 0] = x
                points[index:index + 4, 1] = folded + amount * (extended - folded)
            return vector

        sequence = [
            (0, 0), (50, 0), (100, 0), (150, 0.4), (195, None), (240, 1), (287, 1),
            (340, 1), (400, 0.5), (450, 0), (500, 0), (550, 0), (600, 0.5), (650, 1), (700, 1),
        ]
        stream = DownFlickStream()
        hits = [t for t, amount in sequence if stream.push(t, None if amount is None else pose(amount))]
        self.assertEqual(hits, [287, 340, 700])
        light_returns = [(750, 0), (800, 0), (850, 0), (900, 0.65), (950, 0.82), (1000, 0.82), (1050, 0.55)]
        for timestamp, amount in light_returns:
            self.assertFalse(stream.push(timestamp, pose(amount)))
            self.assertTrue(stream.returning)
        full_stroke = [(1100, 0), (1150, 0), (1200, 0), (1250, 0.5), (1300, 1), (1350, 1)]
        self.assertEqual([t for t, amount in full_stroke if stream.push(t, pose(amount))], [1350])
        stream.reset()
        self.assertFalse(stream.push(1400, pose(1)))
        self.assertFalse(stream.push(1450, pose(1)))

        stream.reset()
        quick_stroke = [(0, 0), (45, 0), (90, 0.65), (135, 1), (180, 1)]
        self.assertEqual([t for t, amount in quick_stroke if stream.push(t, pose(amount))], [180])

        stream.reset()
        quick_release = [(0, 0), (45, 1), (90, 1), (135, 0.55), (180, 1), (225, 1)]
        self.assertEqual([t for t, amount in quick_release if stream.push(t, pose(amount))], [90])

        stream.reset()
        settling = [(0, 0, 0), (50, 0, 0), (100, 1, 2.5), (150, 1, 1.9),
                    (200, 1, 1.9), (250, 0, 0)]
        self.assertEqual([t for t, amount, reach in settling if stream.push(t, pose(amount, reach))], [200])
        self.assertTrue(stream.returning)

        stream.reset()
        for timestamp, amount in ((0, 0), (50, 0), (100, 1), (150, 1), (200, 1)):
            stream.push(timestamp, pose(amount, reach=1.64))
            self.assertFalse(stream.strong)

        for dx, dy, reach, expected in ((0.04, -0.15, 2.1, True), (0.04, 0.15, 2.1, False),
                                        (0.14, -0.15, 2.1, False), (0.04, -0.15, 1.4, False)):
            stream.reset()
            stream.push(0, pose(0))
            stream.push(50, pose(0))
            extended = pose(1, reach)
            extended[-2:] = dx, dy
            self.assertFalse(stream.push(100, extended))
            self.assertEqual(stream.push(150, extended), expected)

        for interruption in ("one_frame", "two_frames", "different_position"):
            with self.subTest(interruption=interruption):
                stream.reset()
                for timestamp, amount in ((0, 0), (50, 0), (100, 1)):
                    self.assertFalse(stream.push(timestamp, pose(amount, reach=1.8)))
                self.assertFalse(stream.push(150, None, ambiguous_hand=True))
                if interruption == "two_frames":
                    self.assertFalse(stream.push(175, None, ambiguous_hand=True))
                extended = pose(1, reach=1.8)
                if interruption == "different_position":
                    extended[-2] = 0.055
                self.assertEqual(stream.push(200, extended), interruption == "one_frame")
                self.assertFalse(stream.strong)
                self.assertEqual(stream.push(290, extended), interruption == "one_frame")
                self.assertEqual(stream.strong, interruption == "one_frame")

    def test_normalizes_both_axes_in_the_same_image_scale(self):
        result = self.extract(hand_points(), frame_size=(640, 480))
        self.assertEqual(result.shape, (44,))
        self.assertEqual(result.dtype, np.dtype("float32"))
        np.testing.assert_allclose(result[:2], [0, 0])
        np.testing.assert_allclose(result[10:12], [1, 0], atol=1e-6)
        np.testing.assert_allclose(result[18:20], [0, 1], atol=1e-6)
        np.testing.assert_allclose(result[-2:], [0.25, 0.375])

    def test_translation_preserves_local_shape_but_changes_global_wrist(self):
        original = self.extract(hand_points(), frame_size=(640, 480))
        moved = self.extract(hand_points() + [0.125, 0], frame_size=(640, 480))
        np.testing.assert_allclose(moved[:42], original[:42], atol=1e-6)
        np.testing.assert_allclose(moved[-2:] - original[-2:], [0.125, 0])

    def test_hand_size_change_preserves_local_shape(self):
        points = hand_points()
        scaled = points[0] + (points - points[0]) * 1.5
        original = self.extract(points, frame_size=(640, 480))
        result = self.extract(scaled, frame_size=(640, 480))
        np.testing.assert_allclose(result, original, atol=1e-6)

    def test_rejects_invalid_or_degenerate_landmarks(self):
        invalid = [np.zeros((20, 2)), np.zeros((21, 2)), np.full((21, 2), np.nan)]
        for points in invalid:
            with self.subTest(shape=points.shape), self.assertRaises(ValueError):
                self.extract(points, frame_size=(640, 480))
        with self.assertRaises(ValueError):
            self.extract(hand_points(), frame_size=(640, 0))

    def test_recent_switch_motion_checks_direction_and_ignores_earlier_movement(self):
        sequence = np.zeros((20, 44), dtype=np.float32)
        sequence[:12, -2] = np.linspace(0.0, 0.3, 12)
        sequence[12:, -2] = 0.3
        self.assertFalse(features.has_recent_gesture_motion(sequence, Gesture.SWIPE_RIGHT, 20))

        sequence[12:, -2] = np.linspace(0.3, 0.4, 8)
        self.assertTrue(features.has_recent_gesture_motion(sequence, Gesture.SWIPE_RIGHT, 20))
        self.assertFalse(features.has_recent_gesture_motion(sequence, Gesture.SWIPE_LEFT, 20))
        self.assertFalse(features.has_recent_gesture_motion(sequence, Gesture.SWIPE_UP, 20))

    def test_clear_horizontal_wrist_motion_rejects_vertical_and_backtracking_motion(self):
        sequence = np.zeros((20, 44), dtype=np.float32)
        for direction, sign in ((Gesture.SWIPE_LEFT, -1), (Gesture.SWIPE_RIGHT, 1)):
            with self.subTest(direction=direction):
                sequence[-8:, -2] = sign * np.linspace(0, 0.07, 8)
                sequence[-8:, -1] = 0.0
                self.assertTrue(features.clear_horizontal_wrist_motion(sequence, direction, 20, 0.03))
                sequence[-8:, -1] = np.linspace(0, 0.08, 8)
                self.assertFalse(features.clear_horizontal_wrist_motion(sequence, direction, 20, 0.03))
                sequence[-8:, -1] = 0.0
                sequence[-8:, -2] = sign * np.tile((0.0, 0.075), 4)
                self.assertFalse(features.clear_horizontal_wrist_motion(sequence, direction, 20, 0.03))

    def test_horizontal_stroke_requires_open_palm_travel_or_matching_finger_turn(self):
        for direction, sign in ((Gesture.SWIPE_LEFT, -1), (Gesture.SWIPE_RIGHT, 1)):
            seq = np.zeros((20, 44), dtype=np.float32)
            tips = np.array([8, 12, 16, 20]) * 2
            seq[:, tips + 1] = -1
            seq[-8:, -2] = sign * np.linspace(0, 0.22, 8)
            self.assertEqual(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20), direction)
            for other in (Gesture.SWIPE_UP, Gesture.SWIPE_DOWN, Gesture.ZOOM_IN, Gesture.ZOOM_OUT):
                self.assertIsNone(features.horizontal_stroke(seq, other, 20))
            seq[-8:, -1] = seq[-8:, -2]
            self.assertIsNone(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20))
            seq[:, -1] = 0
            seq[-8:, -2] = np.repeat([0, sign * 0.22], 4)
            self.assertIsNone(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20))
            seq.fill(0)
            seq[-8:, tips] = sign * np.linspace(0, 1.4, 8)[:, None]
            self.assertEqual(features.horizontal_stroke(seq, direction, 20), direction)
            self.assertIsNone(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20))
            self.assertIsNone(features.horizontal_stroke(seq[::-1], direction, 20))

    def test_right_extension_with_stationary_wrist_requires_fold_and_aligned_tips(self):
        seq = np.zeros((20, 44), dtype=np.float32)
        tips = np.array([16, 24, 32, 40])
        seq[:, tips] = -0.10
        seq[:, tips + 1] = 0.40
        seq[-4:, tips] = 0.96
        seq[-4:, tips + 1] = -0.32
        self.assertEqual(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20), Gesture.SWIPE_RIGHT)
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        motion = features._prediction_motion(seq, Gesture.SWIPE_RIGHT, config, startup_window=False)
        self.assertEqual(motion.get("horizontal_stroke"), Gesture.SWIPE_RIGHT)
        self.assertTrue(motion.get("compact_horizontal_turn"))
        self.assertFalse(features.compact_horizontal_turn(seq[::-1], Gesture.SWIPE_RIGHT, 20))
        for index, value in ((40, 0.2), (-1, 0.1), (-2, -0.07)):
            other = seq.copy()
            other[-4:, index] = value
            self.assertIsNone(features.horizontal_stroke(other, Gesture.BACKGROUND, 20))
            self.assertFalse(features.compact_horizontal_turn(other, Gesture.SWIPE_RIGHT, 20))

    def test_left_extension_from_folded_hand_with_little_wrist_travel(self):
        seq = np.zeros((20, 44), dtype=np.float32)
        tips = np.array([16, 24, 32, 40])
        seq[:, tips] = -0.2
        seq[:, tips + 1] = 0.30
        seq[-5:, tips] = -1.0
        seq[-5:, tips + 1] = -0.15
        seq[-5:, -2] = 0.025
        self.assertEqual(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20), Gesture.SWIPE_LEFT)
        short_pinky = seq.copy()
        short_pinky[-5:, 40] = -0.63
        self.assertEqual(features.horizontal_stroke(short_pinky, Gesture.BACKGROUND, 20), Gesture.SWIPE_LEFT)
        relaxed = seq.copy()
        relaxed[:-5, tips + 1] = 0.11
        self.assertIsNone(features.horizontal_stroke(relaxed, Gesture.BACKGROUND, 20))
        for other in (seq[::-1], seq[-1:].repeat(20, axis=0)):
            self.assertIsNone(features.horizontal_stroke(other, Gesture.BACKGROUND, 20))
        for index, value in ((40, 0), (40, -0.55), (-1, 0.12), (-2, 0.10)):
            changed = seq.copy()
            changed[-5:, index] = value
            self.assertIsNone(features.horizontal_stroke(changed, Gesture.BACKGROUND, 20))

    def test_pinch_requires_both_fingers_close_to_thumb(self):
        seq = np.zeros((20, 44), dtype=np.float32)
        seq[:, 16] = np.linspace(1.7, 0.54, 20)
        seq[:, 24] = np.linspace(1.8, 0.87, 20)
        self.assertFalse(features.pinch_complete(seq))
        seq[-1, 16] = 0.12
        self.assertFalse(features.pinch_complete(seq))
        seq[-1, 24] = 0.42
        self.assertTrue(features.pinch_complete(seq))

    def test_background_right_turn_requires_wrist_and_four_extended_fingers(self):
        seq = np.zeros((20, 44), dtype=np.float32)
        tips = [16, 24, 32, 40]
        seq[-8:, tips] = np.linspace(-0.2, 1.05, 8)[:, None]
        seq[-8:, -2] = np.linspace(0, 0.05, 8)
        self.assertEqual(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20), Gesture.SWIPE_RIGHT)
        for other in (seq[::-1], seq[-1:].repeat(20, axis=0)):
            self.assertIsNone(features.horizontal_stroke(other, Gesture.BACKGROUND, 20))
        open_palm = seq.copy()
        open_palm[:-2, [17, 25, 33, 41]] = -1.0
        self.assertIsNone(features.horizontal_stroke(open_palm, Gesture.BACKGROUND, 20))
        self.assertIsNone(features.horizontal_stroke(seq, Gesture.SWIPE_LEFT, 20))
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        motion = features._prediction_motion(seq, Gesture.BACKGROUND, config, startup_window=True)
        self.assertNotIn("horizontal_stroke", motion)
        seq[:, -2] = 0
        self.assertIsNone(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20))
        seq[-8:, -2] = np.linspace(0, 0.05, 8)
        seq[:, 40] = 0
        self.assertIsNone(features.horizontal_stroke(seq, Gesture.BACKGROUND, 20))

    def test_horizontal_release_requires_still_wrist_and_fingertips(self):
        seq = np.zeros((20, 44), dtype=np.float32)
        self.assertTrue(features.horizontal_hand_still(seq, 20))
        seq[-5:, -2] = np.linspace(0, 0.04, 5)
        self.assertFalse(features.horizontal_hand_still(seq, 20))
        seq.fill(0)
        seq[-5:, [16, 24, 32, 40]] = np.linspace(0, 0.5, 5)[:, None]
        self.assertFalse(features.horizontal_hand_still(seq, 20))

    def test_compact_horizontal_turn_checks_direction_and_rejects_held_pose(self):
        for direction, sign in ((Gesture.SWIPE_LEFT, -1), (Gesture.SWIPE_RIGHT, 1)):
            with self.subTest(direction=direction):
                seq = np.zeros((20, 44), dtype=np.float32)
                seq[:, [16, 24, 32, 40]] = sign * 0.4
                seq[-8:, [16, 24, 32, 40]] = sign * np.linspace(0.4, 1.2, 8)[:, None]
                self.assertTrue(features.compact_horizontal_turn(seq, direction, 20))
                self.assertFalse(features.compact_horizontal_turn(seq, Gesture.BACKGROUND, 20))
                self.assertFalse(features.compact_horizontal_turn(seq[-1:].repeat(20, axis=0), direction, 20))
                self.assertFalse(features.compact_horizontal_turn(seq[::-1], direction, 20))
                seq[-8:, -2] = -sign * np.linspace(0, 0.16, 8)
                self.assertFalse(features.compact_horizontal_turn(seq, direction, 20))

    def test_prediction_keeps_compact_turn_when_flick_also_matches(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        seq = np.zeros((20, 44), dtype=np.float32)
        seq[:, [16, 24, 32, 40]] = -0.35
        seq[-8:, [16, 24, 32, 40]] = np.linspace(-0.35, 1.55, 8)[:, None]
        motion = features._prediction_motion(seq, Gesture.SWIPE_RIGHT, config, startup_window=False)
        self.assertTrue(motion["horizontal_flick"])
        self.assertTrue(motion["compact_horizontal_turn"])
        self.assertEqual(motion["horizontal_stroke"], Gesture.SWIPE_RIGHT)

    def test_right_recovery_requires_short_gap_and_consistent_right_pose(self):
        def pose(x, y=0.0, wrist_x=0.60, wrist_y=0.50):
            v = np.zeros(44, dtype=np.float32)
            v[[16, 24, 32, 40]] = x
            v[[17, 25, 33, 41]] = y
            v[-2:] = wrist_x, wrist_y
            return v

        for elapsed, missing, result in ((200, (50, 100, 150), 0), (240, (50, 100, 150), None),
                                         (200, (30, 75, 120, 160), None)):
            with self.subTest(elapsed=elapsed, missing=missing):
                track = RightRecovery()
                track.push(-50, pose(-0.35))
                track.push(0, pose(-0.35))
                for t in missing:
                    self.assertIsNone(track.push(t, None))
                self.assertIsNone(track.push(elapsed, pose(1.3, -0.2, 0.66)))
                self.assertEqual(track.push(elapsed + 50, pose(1.25, -0.2, 0.66)), result)
                self.assertIsNone(track.push(elapsed + 100, pose(0.2)))
                self.assertIsNone(track.push(elapsed + 150, pose(1.3)))

        for endpoint in (pose(-1.3), pose(0.1, -1.5), pose(1.3, wrist_x=0.80), pose(1.3, wrist_y=0.63)):
            track = RightRecovery()
            track.push(0, pose(-0.35))
            track.push(50, pose(-0.35))
            track.push(100, None)
            self.assertIsNone(track.push(150, endpoint))
            self.assertIsNone(track.push(200, endpoint))

    def test_throw_motion_support_checks_recent_wrist_direction_and_finger_turn(self):
        sequence = np.zeros((20, 44), dtype=np.float32)
        sequence[-12:, -2] = np.linspace(0, 0.09, 12)
        self.assertTrue(features.throw_motion_support(sequence, Gesture.SWIPE_RIGHT, 20))
        self.assertFalse(features.throw_motion_support(sequence, Gesture.SWIPE_DOWN, 20))
        sequence[-12:, -2] = np.tile((0, 0.09), 6)
        self.assertFalse(features.throw_motion_support(sequence, Gesture.SWIPE_RIGHT, 20))

        tips = np.array([8, 12, 16, 20]) * 2
        for label, axis in ((Gesture.SWIPE_RIGHT, 0), (Gesture.SWIPE_DOWN, 1)):
            with self.subTest(label=label):
                sequence.fill(0)
                sequence[-12:, tips + axis] = np.linspace(-1.2, 0.8, 12)[:, None]
                self.assertTrue(features.throw_motion_support(sequence, label, 20))
                sequence[-12:, tips + axis] = 0.8
                self.assertFalse(features.throw_motion_support(sequence, label, 20))

        sequence[-12:, tips + 1] = np.linspace(-1.2, 0.8, 12)[:, None]
        sequence[-12:, -1] = np.linspace(0, 0.18, 12)
        self.assertFalse(features.throw_motion_support(sequence, Gesture.SWIPE_DOWN, 20))

    def test_zoom_hold_looks_only_at_recent_finger_aperture_in_either_pose(self):
        sequence = np.zeros((20, 44), dtype=np.float32)
        for start, end in ((0.2, 1.0), (1.0, 0.2)):
            with self.subTest(start=start, end=end):
                sequence[:, 16] = sequence[:, 24] = np.linspace(start, end, len(sequence))
                self.assertFalse(features.zoom_fingers_still(sequence, 20))
                sequence[-4:, 16] = sequence[-4:, 24] = end
                self.assertTrue(features.zoom_fingers_still(sequence, 20))

    def test_zoom_aperture_checks_thumb_and_index_with_a_still_wrist(self):
        sequence = np.zeros((20, 44), dtype=np.float32)
        sequence[:, 24] = 0.7
        for start, end, label in ((0.2, 1.4, Gesture.ZOOM_IN), (1.4, 0.2, Gesture.ZOOM_OUT)):
            with self.subTest(label=label):
                sequence[:, 16] = np.r_[np.full(12, start), np.linspace(start, end, 6), np.full(2, end)]
                self.assertEqual(features.zoom_aperture_gesture(sequence, 20), label)
        sequence[-10:, -2] = np.linspace(0.0, 0.10, 10)
        self.assertIsNone(features.zoom_aperture_gesture(sequence, 20))
        sequence[:, -2] = 0.0
        sequence[:, 16] = np.tile((0.2, 1.4), 10)
        self.assertIsNone(features.zoom_aperture_gesture(sequence, 20))


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.buffer_type = getattr(features, "SequenceBuffer", None)
        self.assertTrue(callable(self.buffer_type), "SequenceBuffer is not implemented")

    def test_startup_window_uses_only_current_samples_and_has_full_model_shape(self):
        buffer = self.buffer_type(length=5, sample_rate_hz=20, min_samples=3)
        self.assertIsNone(buffer.push(0, np.full(44, 7)))
        self.assertIsNone(buffer.push(50, np.full(44, 8)))
        result = buffer.push(100, np.full(44, 9))
        self.assertEqual(buffer.size, 3)
        self.assertEqual(result.shape, (5, 44))
        np.testing.assert_array_equal(result[:, 0], [7, 7, 7, 8, 9])
        self.assertIsNone(buffer.push(125, np.full(44, 9.5)))
        np.testing.assert_array_equal(buffer.push(150, np.full(44, 10))[:, 0], [7, 7, 8, 9, 10])
        np.testing.assert_array_equal(buffer.push(200, np.full(44, 11))[:, 0], [7, 8, 9, 10, 11])

        buffer.reset()
        self.assertIsNone(buffer.push(250, np.full(44, 3)))
        self.assertIsNone(buffer.push(300, np.full(44, 4)))
        np.testing.assert_array_equal(buffer.push(350, np.full(44, 5))[:, 0], [3, 3, 3, 4, 5])

    def test_interpolates_only_available_observations_onto_50ms_grid(self):
        buffer = self.buffer_type(length=3, sample_rate_hz=20)
        self.assertIsNone(buffer.push(0, np.zeros(44)))
        self.assertIsNone(buffer.push(40, np.full(44, 4)))
        self.assertIsNone(buffer.push(80, np.full(44, 8)))
        sequence = buffer.push(120, np.full(44, 12))
        self.assertEqual(sequence.shape, (3, 44))
        np.testing.assert_allclose(sequence[:, 0], [0, 5, 10])

    def test_fast_camera_does_not_duplicate_temporal_samples(self):
        buffer = self.buffer_type(length=3, sample_rate_hz=20)
        for timestamp in range(0, 50, 10):
            self.assertIsNone(buffer.push(timestamp, np.ones(44)))
        self.assertEqual(buffer.size, 1)
        buffer.push(50, np.ones(44))
        self.assertEqual(buffer.size, 2)

    def test_long_gap_starts_a_fresh_sequence(self):
        buffer = self.buffer_type(length=3)
        buffer.push(0, np.zeros(44))
        buffer.push(50, np.ones(44))
        self.assertIsNone(buffer.push(200, np.full(44, 2)))
        self.assertEqual(buffer.size, 1)

    def test_grace_bridges_109_and_110_ms_between_valid_frames(self):
        for gap in (109, 110):
            with self.subTest(gap=gap):
                buffer = self.buffer_type(length=3, valid_frame_gap_grace_ms=10)
                buffer.push(0, np.zeros(44))
                buffer.push(50, np.ones(44))
                timestamp = 50 + gap
                result = buffer.push(timestamp, np.full(44, timestamp / 50))
                np.testing.assert_allclose(result[:, 0], [1, 2, 3])

    def test_grace_excludes_missed_observations_and_gaps_over_110_ms(self):
        for gap, missing in ((110, True), (111, False)):
            with self.subTest(gap=gap, missing=missing):
                buffer = self.buffer_type(length=3, valid_frame_gap_grace_ms=10)
                buffer.push(0, np.zeros(44))
                buffer.push(50, np.ones(44))
                if missing:
                    buffer.bridge_missing(100)
                    self.assertEqual(buffer.size, 2)
                self.assertIsNone(buffer.push(50 + gap, np.ones(44)))
                self.assertEqual(buffer.size, 1)

    def test_missing_hand_clears_previous_samples(self):
        buffer = self.buffer_type(length=3)
        buffer.push(0, np.zeros(44))
        buffer.push(50, np.ones(44))
        buffer.push(100, None)
        self.assertEqual(buffer.size, 0)
        self.assertIsNone(buffer.push(150, np.ones(44)))
        self.assertEqual(buffer.size, 1)

    def test_short_missing_gap_can_be_bridged_only_after_tracking_returns(self):
        buffer = self.buffer_type(length=3, sample_rate_hz=20)
        buffer.push(0, np.zeros(44))
        buffer.push(50, np.ones(44))
        self.assertIsNone(buffer.bridge_missing(100))
        self.assertEqual(buffer.size, 2)
        result = buffer.push(150, np.full(44, 3))
        np.testing.assert_allclose(result[:, 0], [1, 2, 3])

        self.assertIsNone(buffer.bridge_missing(251))
        self.assertEqual(buffer.size, 0)
        self.assertIsNone(buffer.push(280, np.ones(44)))
        self.assertEqual(buffer.size, 1)

    def test_invalid_or_out_of_order_input_cannot_leave_a_ready_sequence(self):
        for timestamp, vector in ((0, np.ones(44)), (50, np.full(44, np.nan)), (50, np.ones(43))):
            buffer = self.buffer_type(length=1)
            buffer.push(0, np.zeros(44))
            with self.subTest(timestamp=timestamp, shape=vector.shape), self.assertRaises(ValueError):
                buffer.push(timestamp, vector)
            self.assertEqual(buffer.size, 0)


if __name__ == "__main__":
    unittest.main()
