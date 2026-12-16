"""Prevent lost global motion, distorted image axes and stale temporal samples."""

import unittest

import numpy as np

from hand_tracking import features
from hand_tracking.labels import Gesture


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
