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
