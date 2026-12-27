"""Use real features and time sampling while replacing camera/ML I/O."""

from pathlib import Path
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import cv2

from hand_tracking import app, camera, landmarks
from hand_tracking.config import load_config


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "collection.json"


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.preview = getattr(app, "run_preview", None)
        self.assertTrue(callable(self.preview), "run_preview is not implemented")

    def test_missing_hand_resets_the_real_sequence_and_closes_resources(self):
        class Stream:
            count = 0
            closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def read(self):
                timestamp = self.count * 50
                self.count += 1
                return camera.CameraFrame(timestamp, np.zeros((480, 640, 3), dtype=np.uint8))

        class Tracker:
            count = 0
            closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def detect(self, image, timestamp_ms):
                self.count += 1
                if self.count == 21:
                    return landmarks.HandObservation(None, 0, None, "no_hand")
                points = np.tile([0.25, 0.5], (21, 1)).astype(np.float32)
                points[[5, 9, 13, 17], 0] = 0.375
                return landmarks.HandObservation(points, 1, "Right", None)

        stream, tracker = Stream(), Tracker()
        with patch.object(app, "Camera", return_value=stream), patch.object(
            app, "HandTracker", return_value=tracker
        ):
            summary = self.preview(load_config(CONFIG), headless=True, max_frames=25)
        self.assertEqual(summary["frames"], 25)
        self.assertEqual(summary["valid_hand_frames"], 24)
        self.assertEqual(summary["sequences_ready"], 1)
        self.assertEqual(summary["buffer_size"], 4)
        self.assertFalse(summary["control_enabled"])
        self.assertTrue(stream.closed)
        self.assertTrue(tracker.closed)

    def test_camera_failure_still_closes_camera_and_tracker(self):
        class Resource:
            closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.closed = True

            def read(self):
                raise camera.CameraError("Disconnected camera")

        stream, tracker = Resource(), Resource()
        with patch.object(app, "Camera", return_value=stream), patch.object(
            app, "HandTracker", return_value=tracker
        ):
            with self.assertRaises(camera.CameraError):
                self.preview(load_config(CONFIG), headless=True, max_frames=1)
        self.assertTrue(stream.closed)
        self.assertTrue(tracker.closed)

    def test_preview_polls_without_sleeping_and_preserves_quit_keys(self):
        for key in (27, ord("q")):
            with patch("cv2.pollKey", return_value=key), patch("cv2.waitKey") as wait:
                self.assertEqual(app.poll_key("preview"), key)
                wait.assert_not_called()

    def test_closed_native_window_property_error_is_a_normal_exit(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        stream = SimpleNamespace(read=lambda: camera.CameraFrame(0, image))
        tracker = SimpleNamespace(detect=lambda *_: landmarks.HandObservation(None, 0, None, "no_hand"))
        with patch.object(app, "Camera", return_value=nullcontext(stream)), patch.object(
            app, "HandTracker", return_value=nullcontext(tracker)
        ), patch("cv2.namedWindow"), patch("cv2.imshow"), patch("cv2.pollKey", return_value=-1), patch(
            "cv2.getWindowProperty", side_effect=cv2.error("Native window no longer exists")
        ), patch("cv2.destroyAllWindows"):
            try:
                summary = self.preview(load_config(CONFIG), max_frames=1)
            except cv2.error:
                self.fail("Closing the native window should end preview without an OpenCV traceback")
        self.assertEqual(summary["frames"], 1)

    def test_long_ipn_footer_fits_the_camera_frame(self):
        config = replace(load_config(CONFIG.with_name("ipn_hands_stream7.json")), finger_volume_stream=False)
        image = np.zeros((config.frame_height, config.frame_width, 3), dtype=np.uint8)
        observation = landmarks.HandObservation(None, 0, None, "no_hand")
        footer = "Control OFF | Now: NOG - Non-gesture / other 100.0% | Last confirmed: SCROLL DOWN (9999)"
        with patch.object(app.cv2, "putText") as draw_text:
            app.draw_preview(image, observation, "no_hand", 0, config, fps=20, footer=footer)

        _, text, (x, _), font, scale, _, thickness, _ = draw_text.call_args.args
        (width, _), _ = cv2.getTextSize(text, font, scale, thickness)
        self.assertEqual(text, footer)
        self.assertLessEqual(x + width, config.frame_width)

    def test_stream_preview_replaces_sample_counters_with_controls(self):
        config = load_config(CONFIG.with_name("ipn_hands_stream7.json"))
        image = np.zeros((config.frame_height, config.frame_width, 3), dtype=np.uint8)
        observation = landmarks.HandObservation(None, 0, None, "no_hand")
        with patch.object(app.cv2, "putText") as draw_text:
            app.draw_preview(image, observation, "no_hand", 0, config, fps=20, footer="Control OFF")
        self.assertEqual([item.args[1] for item in draw_text.call_args_list],
                         ["Show one hand | F8 control | F9 exit", "Control OFF"])


if __name__ == "__main__":
    unittest.main()
