"""Regression tests for opt-in, privacy-preserving runtime evaluation logs."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand_tracking.app import run_preview
from hand_tracking.camera import CameraFrame
from hand_tracking.config import load_config
from hand_tracking.labels import Gesture
from hand_tracking.runtime_evaluation import RuntimeEventLog


class RuntimeEventLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "nested" / "session.jsonl"

    def read_events(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_writes_versioned_header_events_and_terminal_summary(self):
        with RuntimeEventLog(self.path, {"session_id": "pilot_01", "control_enabled": False}) as log:
            log.write("frame", timestamp_ms=1234, valid_hand=False, prediction=None)
            log.close({"frames": 1, "average_fps": 20.0})

        events = self.read_events()
        self.assertEqual(events[0]["event"], "session_started")
        self.assertEqual(events[0]["schema_version"], 1)
        self.assertEqual(events[1], {
            "event": "frame", "timestamp_ms": 1234,
            "valid_hand": False, "prediction": None,
        })
        self.assertEqual(events[-1]["event"], "session_ended")
        self.assertEqual(events[-1]["status"], "completed")
        self.assertEqual(events[-1]["summary"]["frames"], 1)

    def test_refuses_existing_path_without_changing_its_contents(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("preserve this session\n", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            RuntimeEventLog(self.path, {})

        self.assertEqual(self.path.read_text(encoding="utf-8"), "preserve this session\n")

    def test_context_manager_marks_uncaught_exception_as_failed(self):
        with self.assertRaisesRegex(RuntimeError, "camera stopped"):
            with RuntimeEventLog(self.path, {"session_id": "pilot_02"}):
                raise RuntimeError("camera stopped")

        events = self.read_events()
        self.assertEqual(events[-1]["event"], "session_ended")
        self.assertEqual(events[-1]["status"], "failed")
        self.assertEqual(events[-1]["error_type"], "RuntimeError")


def _wrist_sequence(travel: float) -> np.ndarray:
    sequence = np.zeros((20, 44), dtype=np.float32)
    sequence[:, 42] = 0.4 + np.linspace(0.0, travel, 20)
    sequence[:, 43] = 0.3
    return sequence


class RuntimePreviewEvaluationTests(unittest.TestCase):
    def test_model_load_failure_is_written_as_failed_evaluation_session(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "ipn_hands_candidate.json")

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model-failure.jsonl"
            with patch(
                "hand_tracking.model.load_gesture_model",
                side_effect=FileNotFoundError("missing checkpoint"),
            ):
                with self.assertRaisesRegex(FileNotFoundError, "missing checkpoint"):
                    run_preview(config, predict=True, evaluation_log=path)

            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["event"], "session_started")
            self.assertEqual(events[-1]["event"], "session_ended")
            self.assertEqual(events[-1]["status"], "failed")
            self.assertEqual(events[-1]["error_type"], "FileNotFoundError")

    def test_control_off_logs_confirmed_gesture_as_dry_run_without_sending_action(self):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "ipn_hands_candidate.json")
        config = replace(config, stable_ms=1, min_predictions=1)
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        class FakeCamera:
            def __init__(self):
                self.timestamps = iter((1000, 1100, 1200))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return CameraFrame(next(self.timestamps), image.copy())

        class FakeTracker:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect(self, frame, timestamp_ms):
                return SimpleNamespace(reason=None, landmarks_xy=np.zeros((21, 2), dtype=np.float32))

        class ImmediateBuffer:
            size = 20

            def __init__(self, *args):
                pass

            def push(self, timestamp_ms, vector):
                return _wrist_sequence(0.06)

            def reset(self):
                pass

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "runtime.jsonl"
            with (
                patch("hand_tracking.app.Camera", return_value=FakeCamera()),
                patch("hand_tracking.app.HandTracker", return_value=FakeTracker()),
                patch("hand_tracking.app.SequenceBuffer", ImmediateBuffer),
                patch("hand_tracking.model.load_gesture_model", return_value=(object(), {})),
                patch("hand_tracking.model.predict_gesture", return_value=(Gesture.SWIPE_LEFT, 0.99)),
                patch("hand_tracking.control.send_gesture_action") as send_action,
            ):
                summary = run_preview(
                    config, headless=True, max_frames=3, predict=True,
                    evaluation_log=path,
                )

            send_action.assert_not_called()
            self.assertEqual(summary["frames"], 3)
            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            metadata = events[0]["metadata"]
            frames = [record for record in events if record["event"] == "frame"]
            confirmations = [record for record in events if record["event"] == "gesture_confirmed"]
            self.assertEqual(metadata["dataset_source"], "ipn_hands")
            self.assertEqual(len(metadata["checkpoint_sha256"]), 64)
            self.assertEqual(len(frames), 3)
            self.assertTrue(confirmations)
            self.assertTrue(all(record["control_enabled"] is False for record in confirmations))
            self.assertTrue(all(record["action_dispatched"] is False for record in confirmations))
            self.assertEqual(summary["runtime_evaluation"]["inference_latency"]["count"], 3)
            self.assertEqual(summary["runtime_evaluation"]["processing_latency"]["count"], 3)
            self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
            self.assertEqual(summary["runtime_evaluation"]["actions_dispatched"], 0)
            self.assertFalse(any("image" in record for record in events))

    def _run_control_on(self, wrist_travel, model_label, confidence=0.995, *, sequence=None):
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "ipn_hands_candidate.json")
        image = np.zeros((480, 640, 3), dtype=np.uint8)

        class FakeCamera:
            def __init__(self):
                self.timestamps = iter((1000, 1100, 1200, 1300))

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return CameraFrame(next(self.timestamps), image.copy())

        class FakeTracker:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def detect(self, frame, timestamp_ms):
                return SimpleNamespace(reason=None, landmarks_xy=np.ones((21, 2), dtype=np.float32))

        class ImmediateBuffer:
            size = 20

            def __init__(self, *args):
                pass

            def push(self, timestamp_ms, vector):
                return sequence if sequence is not None else _wrist_sequence(wrist_travel)

            def reset(self):
                pass

        class FakeHotkeys:
            def __init__(self, handlers):
                self.handlers = handlers

            def __enter__(self):
                self.handlers[f"<{config.toggle_key}>"]()
                return self

            def __exit__(self, *args):
                return False

        fake_keyboard = SimpleNamespace(GlobalHotKeys=FakeHotkeys)
        fake_pyautogui = SimpleNamespace(FailSafeException=type("FailSafeException", (Exception,), {}))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "control-on.jsonl"
            with (
                patch.dict(sys.modules, {
                    "pynput": SimpleNamespace(keyboard=fake_keyboard),
                    "pynput.keyboard": fake_keyboard,
                    "pyautogui": fake_pyautogui,
                }),
                patch("hand_tracking.app.Camera", return_value=FakeCamera()),
                patch("hand_tracking.app.HandTracker", return_value=FakeTracker()),
                patch("hand_tracking.app.SequenceBuffer", ImmediateBuffer),
                patch("hand_tracking.app.extract_features", return_value=np.zeros(44, dtype=np.float32)),
                patch("hand_tracking.app.draw_preview") as draw_preview,
                patch("hand_tracking.app.poll_key", return_value=0),
                patch("hand_tracking.app.cv2.namedWindow"),
                patch("hand_tracking.app.cv2.imshow"),
                patch("hand_tracking.app.cv2.destroyAllWindows"),
                patch("hand_tracking.model.load_gesture_model", return_value=(object(), {})),
                patch("hand_tracking.model.predict_gesture", return_value=(model_label, confidence)),
                patch("hand_tracking.control.send_gesture_action", return_value={
                    Gesture.SWIPE_RIGHT: "NEXT SLIDE",
                    Gesture.SWIPE_UP: "SCROLL UP",
                }.get(model_label, "PREV SLIDE")) as send_action,
                patch("hand_tracking.app.monotonic_ns", side_effect=(1_220_000_000, 1_240_000_000), create=True),
            ):
                summary = run_preview(
                    config, headless=False, max_frames=4, predict=True,
                    evaluation_log=path,
                )

            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            return config, summary, events, draw_preview.call_args.kwargs["footer"], send_action

    def test_control_on_logs_dispatch_separately_from_gate_confirmation(self):
        config, summary, events, footer, send_action = self._run_control_on(0.06, Gesture.SWIPE_LEFT)
        send_action.assert_called_once_with(Gesture.SWIPE_LEFT, config.scroll_steps)
        self.assertIn("TLT - Throw left", footer)
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
        self.assertEqual(summary["runtime_evaluation"]["actions_dispatched"], 1)
        self.assertEqual([record["event"] for record in events].count("control_toggled"), 1)
        action_event = next(record for record in events if record["event"] == "action_dispatched")
        self.assertEqual(action_event["gesture"], "SWIPE_LEFT")
        self.assertEqual(action_event["action"], "PREV SLIDE")
        self.assertEqual(action_event["timestamp_ms"], 1200)
        self.assertEqual(action_event["dispatch_ms"], 20.0)
        self.assertEqual(action_event["dispatched_at_monotonic_ms"], 1240.0)

    def test_still_hand_shows_non_gesture_and_blocks_high_confidence_throw(self):
        _, summary, events, footer, send_action = self._run_control_on(0.002, Gesture.SWIPE_UP)
        self.assertIn("Control ON | Non-gesture | Confirmed: - (0)", footer)
        send_action.assert_not_called()
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 0)
        frame = next(record for record in events if record["event"] == "frame")
        self.assertEqual(frame["prediction"]["label"], "SWIPE_UP")
        self.assertEqual(frame["prediction"]["decision"], "BACKGROUND")
        self.assertTrue(frame["prediction"]["stationary_wrist"])

    def test_right_prediction_below_general_threshold_requires_rightward_wrist_motion(self):
        for travel, expected_actions in ((0.08, 1), (-0.08, 0)):
            with self.subTest(wrist_travel=travel):
                config, summary, events, _, send_action = self._run_control_on(
                    travel, Gesture.SWIPE_RIGHT, confidence=0.952,
                )
                frame = next(record for record in events if record["event"] == "frame")
                self.assertEqual(frame["prediction"]["rightward_motion"], travel > 0)
                self.assertEqual(summary["runtime_evaluation"]["actions_dispatched"], expected_actions)
                if expected_actions:
                    send_action.assert_called_once_with(Gesture.SWIPE_RIGHT, config.scroll_steps)
                    confirmation = next(record for record in events if record["event"] == "gesture_confirmed")
                    self.assertEqual(confirmation["confidence"], 0.952)
                else:
                    send_action.assert_not_called()

    def test_small_shake_shows_non_gesture_even_when_model_predicts_up(self):
        sequence = _wrist_sequence(0.0)
        sequence[:, -1] += np.tile((-0.008, 0.008), 10)
        _, summary, events, footer, send_action = self._run_control_on(
            0.0, Gesture.SWIPE_UP, sequence=sequence,
        )

        send_action.assert_not_called()
        self.assertIn("Control ON | Non-gesture | Confirmed: - (0)", footer)
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 0)
        prediction = next(record["prediction"] for record in events if record["event"] == "frame")
        self.assertEqual(prediction["label"], "SWIPE_UP")
        self.assertFalse(prediction["stationary_wrist"])
        self.assertFalse(prediction["upward_motion"])
        self.assertEqual(prediction["decision"], "BACKGROUND")

    def test_upward_burst_can_be_confirmed_after_wrist_returns_to_start(self):
        sequence = _wrist_sequence(0.0)
        sequence[:, -1] = np.concatenate((
            np.full(4, 0.3), np.linspace(0.3, 0.24, 7),
            np.linspace(0.24, 0.3, 5), np.full(4, 0.3),
        ))
        config, summary, events, footer, send_action = self._run_control_on(
            0.0, Gesture.SWIPE_UP, sequence=sequence,
        )

        send_action.assert_called_once_with(Gesture.SWIPE_UP, config.scroll_steps)
        self.assertIn("TUP - Throw up", footer)
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
        prediction = next(record["prediction"] for record in events if record["event"] == "frame")
        self.assertTrue(prediction["upward_motion"])


if __name__ == "__main__":
    unittest.main()
