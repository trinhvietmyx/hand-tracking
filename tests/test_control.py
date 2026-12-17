"""Verify the slide navigation keys without sending desktop input."""

import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hand_tracking.control import GestureGate, send_gesture_action
from hand_tracking.labels import Gesture


class RightMotionGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = GestureGate(SimpleNamespace(
            confidence_threshold=0.98, stable_ms=150, min_predictions=3,
            cooldown_ms=1000, background_ms=300,
            gesture_switch_stable_ms=None,
            up_motion_min_displacement=0.0,
            right_motion_min_displacement=0.04,
            right_motion_confidence_threshold=0.9, right_motion_stable_ms=75,
        ))

    def test_accepts_only_three_stable_motion_backed_right_predictions(self):
        scores = (0.958, 0.952, 0.949)
        results = [self.gate.update(Gesture.SWIPE_RIGHT, score, t, rightward_motion=True)
                   for t, score in zip((0, 50, 100), scores)]

        self.assertEqual(results, [None, None, Gesture.SWIPE_RIGHT])
        self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 150, rightward_motion=True))

    def test_does_not_relax_threshold_for_unsupported_or_stationary_predictions(self):
        for label, motion, stationary in (
            (Gesture.SWIPE_RIGHT, False, False),
            (Gesture.SWIPE_UP, True, False),
            (Gesture.SWIPE_RIGHT, True, True),
        ):
            with self.subTest(label=label, motion=motion, stationary=stationary):
                self.gate.reset()
                for t in (0, 50, 100, 150, 200):
                    self.assertIsNone(self.gate.update(
                        label, 0.95, t, stationary_wrist=stationary, rightward_motion=motion,
                    ))

    def test_lost_tracking_clears_motion_evidence(self):
        for t in (0, 50):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))
        self.gate.update(None, 0.0, 70)
        for t in (100, 150):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))
        self.assertEqual(
            self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 200, rightward_motion=True),
            Gesture.SWIPE_RIGHT,
        )

    def test_motion_backed_right_can_follow_other_direction_after_cooldown(self):
        for t in (0, 75):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_UP, 0.995, t))
        self.assertEqual(self.gate.update(Gesture.SWIPE_UP, 0.995, 150), Gesture.SWIPE_UP)
        for t in (1000, 1050, 1100, 1150, 1200):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))

        self.assertEqual(
            self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 1250, rightward_motion=True),
            Gesture.SWIPE_RIGHT,
        )

    def test_same_right_motion_cannot_repeat_after_cooldown_or_label_flicker(self):
        for t in (0, 50):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))
        self.assertEqual(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 100, rightward_motion=True),
                         Gesture.SWIPE_RIGHT)
        for t in range(150, 2400, 50):
            # The classifier calls part of the same continuous motion BACKGROUND.
            label = Gesture.BACKGROUND if 900 <= t <= 1300 else Gesture.SWIPE_RIGHT
            self.assertIsNone(self.gate.update(label, 0.995, t, rightward_motion=True))

    def test_two_rights_are_separate_after_tracked_release_without_background_label(self):
        for t in (0, 50):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))
        self.assertEqual(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 100, rightward_motion=True),
                         Gesture.SWIPE_RIGHT)

        for t in range(850, 1151, 50):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_UP, 0.85, t, rightward_motion=False))
        for t in (1200, 1250):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True))
        self.assertEqual(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 1300, rightward_motion=True),
                         Gesture.SWIPE_RIGHT)

    def test_lost_tracking_does_not_count_as_right_motion_release(self):
        for t in (0, 50):
            self.gate.update(Gesture.SWIPE_RIGHT, 0.95, t, rightward_motion=True)
        self.assertEqual(self.gate.update(Gesture.SWIPE_RIGHT, 0.95, 100, rightward_motion=True),
                         Gesture.SWIPE_RIGHT)
        self.gate.update(Gesture.SWIPE_UP, 0.85, 200)
        self.gate.update(None, 0.0, 250)
        for t in (1200, 1250, 1300, 1350):
            self.assertIsNone(self.gate.update(Gesture.SWIPE_RIGHT, 0.995, t, rightward_motion=True))


class SlideNavigationTests(unittest.TestCase):
    def test_vertical_throws_send_opposite_scroll_directions(self):
        for label, delta, action in (
            (Gesture.SWIPE_UP, 360, "SCROLL UP"),
            (Gesture.SWIPE_DOWN, -360, "SCROLL DOWN"),
        ):
            with self.subTest(label=label):
                scroll = Mock()
                with (
                    patch.dict(sys.modules, {"pyautogui": SimpleNamespace(scroll=scroll)}),
                    patch("hand_tracking.control.sys.platform", "win32"),
                ):
                    self.assertEqual(send_gesture_action(label, scroll_steps=3), action)
                scroll.assert_called_once_with(delta, _pause=False)

    def test_zoom_gestures_send_system_volume_keys(self):
        for label, key, action in (
            (Gesture.ZOOM_IN, "volumeup", "VOLUME UP"),
            (Gesture.ZOOM_OUT, "volumedown", "VOLUME DOWN"),
        ):
            with self.subTest(label=label):
                press = Mock()
                with patch.dict(sys.modules, {"pyautogui": SimpleNamespace(press=press)}):
                    result = send_gesture_action(label, scroll_steps=3)
                press.assert_called_once_with(key, _pause=False)
                self.assertEqual(result, action)

    def test_horizontal_swipes_send_matching_arrow_keys(self):
        for gesture, key, action in (
            (Gesture.SWIPE_LEFT, "left", "PREV SLIDE"),
            (Gesture.SWIPE_RIGHT, "right", "NEXT SLIDE"),
        ):
            with self.subTest(gesture=gesture):
                press = Mock()
                with patch.dict(sys.modules, {"pyautogui": SimpleNamespace(press=press)}):
                    result = send_gesture_action(gesture, scroll_steps=3)

                press.assert_called_once_with(key, _pause=False)
                self.assertEqual(result, action)
