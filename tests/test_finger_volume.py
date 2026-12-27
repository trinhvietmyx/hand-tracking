import unittest

import numpy as np

from hand_tracking.finger_volume import FingerVolumeStream
from hand_tracking.labels import Gesture


def _pose(distance, wrist_x=0.5):
    vector = np.zeros(44, dtype=np.float32)
    vector[16] = distance
    vector[24] = distance + 0.03
    vector[32] = 1.1
    vector[-2:] = wrist_x, 0.5
    return vector


class FingerVolumeTests(unittest.TestCase):
    def test_open_and_pinch_confirm_directly_from_finger_motion(self):
        stream = FingerVolumeStream()
        distances = (0.1, 0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.4, 1.45, 1.45,
                     1.45, 1.45, 1.45, 1.45, 1.45, 1.45, 1.45, 0.9, 0.5, 0.1, 0.1, 0.1, 0.1)
        results = []
        for index, distance in enumerate(distances):
            gesture = stream.push(index * 50, _pose(distance))
            if gesture is not None:
                results.append((index * 50, gesture))
        self.assertEqual(results, [(350, Gesture.ZOOM_IN), (1000, Gesture.ZOOM_OUT)])

    def test_wrist_motion_or_whole_hand_motion_prevents_confirmation(self):
        for wrist_span, other_finger_motion in ((0.12, 0.0), (0.0, 1.0)):
            with self.subTest(wrist_span=wrist_span, other_finger_motion=other_finger_motion):
                stream = FingerVolumeStream()
                distances = (0.1, 0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.4, 1.45, 1.45)
                for index, distance in enumerate(distances):
                    wrist = 0.5 + min(max(index - 3, 0), 4) * wrist_span / 4
                    vector = _pose(distance, wrist)
                    vector[[32, 40]] += distance * other_finger_motion
                    self.assertIsNone(stream.push(index * 50, vector))

    def test_reset_discards_a_transition_across_f8_or_missing_tracking(self):
        for toggled in (True, False):
            with self.subTest(toggled=toggled):
                stream = FingerVolumeStream()
                for index in range(4):
                    self.assertIsNone(stream.push(index * 50, _pose(0.1)))
                self.assertIsNone(stream.push(200, _pose(0.55)))
                if toggled:
                    stream.reset_for_control_toggle(250)
                else:
                    self.assertIsNone(stream.push(250, None))
                for timestamp in (300, 350, 400, 450):
                    self.assertIsNone(stream.push(timestamp, _pose(1.45)))

    def test_f8_preserves_a_held_pose_for_a_motion_starting_immediately(self):
        stream = FingerVolumeStream()
        for timestamp in (0, 50, 100):
            self.assertIsNone(stream.push(timestamp, _pose(0.1)))
        stream.reset_for_control_toggle(150)
        for timestamp, distance in ((150, 0.55), (200, 0.9), (250, 1.3)):
            self.assertIsNone(stream.push(timestamp, _pose(distance)))
        self.assertEqual(stream.push(300, _pose(1.4)), Gesture.ZOOM_IN)

    def test_gradual_spread_and_pinch_each_confirm_once(self):
        stream = FingerVolumeStream()
        distances = (0.1, 0.1, 0.1, *np.linspace(0.1, 1.4, 23), 1.4, 1.4, 1.4,
                     *np.linspace(1.4, 0.1, 10), 0.1, 0.1, 0.1)
        results = [
            gesture
            for index, distance in enumerate(distances)
            if (gesture := stream.push(index * 50, _pose(distance))) is not None
        ]
        self.assertEqual(results, [Gesture.ZOOM_IN, Gesture.ZOOM_OUT])

    def test_paused_pinch_requires_a_tight_finish_and_steady_wrist(self):
        for gap, drift, fold, expected in ((0.14, 0.01, 0.26, [Gesture.ZOOM_OUT]),
                                           (0.23, 0.01, 0.26, []), (0.14, 0.03, 0.26, []),
                                           (0.14, 0.01, 0.48, [])):
            stream = FingerVolumeStream()
            spread = (0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.45) + (1.45,) * 22
            distances = spread + (1.0,) * 11 + (0.72, 0.45, gap, gap, gap)
            results = []
            for i, distance in enumerate(distances):
                progress = 0 if i < len(spread) else (1.45 - distance) / (1.45 - gap)
                vector = _pose(distance, 0.5 + drift * progress)
                vector[26] = 0.5
                vector[32] -= fold * progress
                gesture = stream.push(i * 50, vector)
                if i >= len(spread) and gesture is not None:
                    results.append(gesture)
            self.assertEqual(results, expected)

    def test_pinch_can_start_from_a_held_spread_that_did_not_confirm(self):
        for intermediate, expected in (((), [Gesture.ZOOM_OUT]), ((0.80, 0.65), [])):
            with self.subTest(intermediate=intermediate):
                stream = FingerVolumeStream()
                opening = (0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.4, 1.45, 1.45, 1.45)
                distances = opening + (0.9, *intermediate, 0.5, 0.1, 0.1)
                results = []
                for index, distance in enumerate(distances):
                    vector = _pose(distance)
                    extension = min(1.0, distance - 0.1) if index < 6 else 1.0
                    vector[[32, 40]] += extension
                    if (gesture := stream.push(index * 50, vector)) is not None:
                        results.append(gesture)
                self.assertEqual(results, expected)

    def test_early_return_blocks_an_uneven_pinch_but_allows_a_clear_reverse(self):
        for middle_gap, target in ((0.55, []), (0.18, [Gesture.ZOOM_OUT])):
            with self.subTest(middle_gap=middle_gap):
                stream = FingerVolumeStream()
                opening = (0.1, 0.1, 0.1, 0.45, 0.9, 1.30, 1.45, 1.45, 1.45, 1.45)
                results = [gesture for index, distance in enumerate(opening)
                           if (gesture := stream.push(index * 50, _pose(distance))) is not None]
                self.assertEqual(results, [Gesture.ZOOM_IN])

                for time, distance, middle in ((500, 0.82, 0.83), (550, 0.45, 0.70),
                                               (600, 0.15, middle_gap), (650, 0.10, 0.19)):
                    vector = _pose(distance)
                    vector[24] = middle
                    gesture = stream.push(time, vector)
                    if gesture is not None:
                        results.append(gesture)
                self.assertEqual(results[1:], target)

    def test_tight_pinch_allows_moderate_adjacent_movement_after_a_confirmed_spread(self):
        for confirmed_spread in (True, False):
            with self.subTest(confirmed_spread=confirmed_spread):
                stream = FingerVolumeStream()
                opening = (0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.45, 1.45) if confirmed_spread else (1.45,) * 8
                for index, distance in enumerate(opening + (1.45,) * 18):
                    stream.push(index * 50, _pose(distance))
                results = []
                for index, distance in enumerate((0.9, 0.52, 0.13, 0.13, 0.13)):
                    vector = _pose(distance)
                    vector[[32, 40]] += min(0.47, (1.45 - distance) * 0.36)
                    if (gesture := stream.push(1300 + index * 50, vector)) is not None:
                        results.append(gesture)
                self.assertEqual(results, [Gesture.ZOOM_OUT] if confirmed_spread else [])

    def test_pinch_rejects_folding_the_outer_fingers_while_keeps_isolated_pinches(self):
        for fold, expected in ((0.0, [Gesture.ZOOM_OUT]), (1.0, [])):
            with self.subTest(fold=fold):
                stream = FingerVolumeStream()
                distances = (1.45, 1.45, 1.45, 1.45, 0.9, 0.5, 0.15, 0.15, 0.15)
                gestures = []
                for index, distance in enumerate(distances):
                    vector = _pose(distance)
                    vector[26] = 0.65
                    travel = (1.45 - distance) / 1.30
                    vector[32] = 1.10 - (0.06 + 0.21 * fold) * travel
                    vector[40] = 0.22 - (0.02 + 0.05 * fold) * travel
                    if (gesture := stream.push(index * 50, vector)) is not None:
                        gestures.append(gesture)
                self.assertEqual(gestures, expected)
