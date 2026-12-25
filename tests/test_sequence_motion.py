import unittest

import numpy as np

from hand_tracking.config import DEFAULT_CONFIG, load_config
from hand_tracking.control import GestureGate
from hand_tracking.labels import Gesture
from hand_tracking.runtime_replay import replay_gate_stream
from hand_tracking.sequence_motion import SequenceMotion


def pose(gap=.2, wrist=.6, reach=(0., -.8)):
    v = np.zeros(44, dtype=np.float32)
    v[42] = wrist
    v[8] = -1.
    for i in (16, 24, 32, 40):
        v[i] = gap - 1
        v[i-6:i-4] = v[i:i+2] - reach
    return v


class SequenceTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config("configs/ipn_hands_stream7_e5.json")
        self.stream = SequenceMotion()

    def test_closed_open_closed_requires_held_endpoints(self):
        gaps = [.2]*4 + [.9] + [2.]*8 + [1., .7] + [.15]*4
        signals = []
        for i, gap in enumerate(gaps):
            g = self.stream.push(40*i, pose(gap))
            if g:
                signals.append(dict(timestamp_ms=40*i, sequence_motion=g.name,
                                    sequence_startup=self.stream.startup))
        self.assertEqual([x["gesture"] for x in replay_gate_stream(signals, self.config)],
                         ["ZOOM_IN", "ZOOM_OUT"])
        self.assertEqual(replay_gate_stream(signals, load_config(DEFAULT_CONFIG)), [])

    def test_one_frame_peak_or_long_loss_cannot_create_a_pair(self):
        for values in ([.2]*5 + [2.] + [.1]*5, [.2]*5 + [None]*7 + [2.]*5):
            self.stream.reset()
            for i, gap in enumerate(values):
                self.assertIsNone(self.stream.push(40*i, None if gap is None else pose(gap)))

    def test_left_after_short_tracking_gap_requires_wrist_and_orientation(self):
        for x, reach, expected in [(.45, (-1.2, 0.), Gesture.SWIPE_LEFT),
                                   (.60, (-1.2, 0.), None), (.45, (0., -.9), None)]:
            self.stream.reset()
            for i in range(4):
                self.assertIsNone(self.stream.push(40*i, pose()))
            self.stream.push(160, None)
            self.assertIsNone(self.stream.push(240, pose(wrist=x, reach=reach)))
            self.assertEqual(self.stream.push(280, pose(wrist=x, reach=reach)), expected)
            self.assertIsNone(self.stream.push(320, pose(wrist=x, reach=reach)))

    def test_toggle_reset_discards_old_start_pose(self):
        for t in range(0, 200, 40):
            self.stream.push(t, pose())
        self.stream.reset()
        for t in range(200, 600, 40):
            self.assertIsNone(self.stream.push(t, pose(wrist=.45, reach=(-1.2, 0.))))

    def test_quick_return_and_same_direction_are_blocked(self):
        gate = GestureGate(self.config)
        self.assertIsNone(gate.confirm_sequence_motion(Gesture.ZOOM_OUT, 0, startup=True))
        self.assertEqual(gate.confirm_sequence_motion(Gesture.ZOOM_IN, 0, startup=True), Gesture.ZOOM_IN)
        self.assertIsNone(gate.confirm_sequence_motion(Gesture.ZOOM_OUT, 200, startup=True))
        self.assertIsNone(gate.confirm_sequence_motion(Gesture.ZOOM_IN, 400, startup=True))
        self.assertEqual(gate.confirm_sequence_motion(Gesture.ZOOM_OUT, 500, startup=True), Gesture.ZOOM_OUT)
        self.assertIsNone(gate.confirm_sequence_motion(Gesture.SWIPE_LEFT, 700, startup=False))

    def test_only_e5_releases_previous_zoom_after_long_absence(self):
        for config in (self.config, load_config(DEFAULT_CONFIG)):
            gate = GestureGate(config)
            gate.confirm_finger_volume(Gesture.ZOOM_IN, 0)
            gate.observe_hand_presence(100, no_hand=True)
            gate.observe_hand_presence(500, no_hand=False)
            self.assertTrue(gate.zoom_reverse_needs_hold(Gesture.ZOOM_OUT))
            gate.observe_hand_presence(600, no_hand=True)
            gate.observe_hand_presence(1700, no_hand=False)
            self.assertEqual(gate.zoom_reverse_needs_hold(Gesture.ZOOM_OUT), not config.sequence_motion)
