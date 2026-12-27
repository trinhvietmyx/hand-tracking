"""Regression tests for opt-in, privacy-preserving runtime evaluation logs."""

import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand_tracking.app import run_preview
from hand_tracking import model as gesture_model
from hand_tracking.camera import CameraFrame
from hand_tracking.config import load_config
from hand_tracking.labels import Gesture
from hand_tracking.runtime_evaluation import RuntimeEventLog


STREAM_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json"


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


def _mock_preview_resources(timestamps, landmark_value, next_sequence):
    timestamps = iter(timestamps)
    image = np.zeros((480, 640, 3), dtype=np.uint8)

    def detect_hand(*_):
        points = np.full((21, 2), landmark_value, dtype=np.float32)
        return SimpleNamespace(reason=None, landmarks_xy=points)

    camera = nullcontext(SimpleNamespace(read=lambda: CameraFrame(next(timestamps), image.copy())))
    tracker = nullcontext(SimpleNamespace(detect=detect_hand))
    buffer = SimpleNamespace(size=20, push=lambda *_: next_sequence(), reset=lambda: None)
    return camera, tracker, buffer


class RuntimePreviewEvaluationTests(unittest.TestCase):
    def test_finger_volume_stream_confirms_before_the_normal_startup_window(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        distances = (0.1, 0.1, 0.1, 0.1, 0.5, 0.9, 1.3, 1.4)
        vectors = np.zeros((len(distances), 44), dtype=np.float32)
        vectors[:, 16] = distances
        vectors[:, 24] = np.asarray(distances) + 0.03
        vectors[:, 32] = 1.1
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        observation = SimpleNamespace(reason=None, landmarks_xy=np.zeros((21, 2), dtype=np.float32))
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("hand_tracking.app.Camera") as camera,
            patch("hand_tracking.app.HandTracker") as tracker,
            patch("hand_tracking.app.extract_features", side_effect=list(vectors)),
            patch.object(gesture_model, "load_gesture_model", return_value=(object(), 19)),
            patch.object(gesture_model, "predict_gesture") as predict,
        ):
            camera.return_value.__enter__.return_value.read.side_effect = [
                CameraFrame(index * 50, image) for index in range(len(distances))
            ]
            tracker.return_value.__enter__.return_value.detect.return_value = observation
            path = Path(temporary) / "volume-stream.jsonl"
            run_preview(config, headless=True, max_frames=len(distances), predict=True, evaluation_log=path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            predict.assert_not_called()

        confirmed = [row for row in rows if row["event"] == "gesture_confirmed"]
        self.assertEqual([(row["gesture"], row["source"], row["timestamp_ms"]) for row in confirmed],
                         [("ZOOM_IN", "finger_motion", 350)])
        last_frame = [row for row in rows if row["event"] == "frame"][-1]
        self.assertEqual(last_frame["buffer_size"], 8)
        self.assertEqual(last_frame["finger_motion"], "ZOOM_IN")
        self.assertIsNone(last_frame["sequence_motion"])
        self.assertFalse(any(row["event"] == "action_dispatched" for row in rows))

    def test_sequence_motion_logs_stroke_on_frame_and_confirmation_events(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7_e5.json")
        config = replace(config, finger_volume_stream=False, throw_motion_assist=False)

        def make_pose(gap=0.2, wrist=0.6, reach=(0.0, -0.8)):
            v = np.zeros(44, dtype=np.float32)
            v[42] = wrist
            v[8] = -1.0
            for i in (16, 24, 32, 40):
                v[i] = gap - 1.0
                v[i - 6:i - 4] = v[i:i + 2] - reach
            return v

        vectors = [make_pose() for _ in range(4)] + [make_pose(wrist=0.45, reach=(-1.2, 0.0)) for _ in range(2)]
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        observation = SimpleNamespace(reason=None, landmarks_xy=np.zeros((21, 2), dtype=np.float32))
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch("hand_tracking.app.Camera") as camera,
            patch("hand_tracking.app.HandTracker") as tracker,
            patch("hand_tracking.app.extract_features", side_effect=vectors),
            patch.object(gesture_model, "load_gesture_model", return_value=(object(), 10)),
            patch.object(gesture_model, "predict_gesture") as predict,
        ):
            camera.return_value.__enter__.return_value.read.side_effect = [
                CameraFrame(index * 40, image) for index in range(len(vectors))
            ]
            tracker.return_value.__enter__.return_value.detect.return_value = observation
            path = Path(temporary) / "sequence-stream.jsonl"
            run_preview(config, headless=True, max_frames=len(vectors), predict=True, evaluation_log=path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            predict.assert_not_called()

        confirmed = [row for row in rows if row["event"] == "gesture_confirmed"]
        self.assertEqual([(row["gesture"], row["source"], row["timestamp_ms"]) for row in confirmed],
                         [("SWIPE_LEFT", "sequence_motion", 200)])
        last_frame = [row for row in rows if row["event"] == "frame"][-1]
        self.assertEqual(last_frame["sequence_motion"], "SWIPE_LEFT")

    def test_startup_and_f8_confirm_before_twenty_samples_from_fresh_motion(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json")
        callbacks = {}
        tick = iter(range(36))
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        observation = SimpleNamespace(reason=None, landmarks_xy=np.zeros((21, 2), dtype=np.float32))

        def register_hotkeys(handlers):
            callbacks.update(handlers)
            return nullcontext()

        def read_frame():
            index = next(tick)
            if index == 20:
                callbacks["<f8>"]()
            return CameraFrame(index * 50, image)

        vectors = np.zeros((36, 44), dtype=np.float32)
        vectors[:20, 42] = 0.50 - np.arange(20) * 0.006
        vectors[20:, 42] = 0.75 - np.arange(16) * 0.006
        keyboard = SimpleNamespace(GlobalHotKeys=register_hotkeys)
        pyautogui = SimpleNamespace(FailSafeException=RuntimeError)
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict(sys.modules, {"pynput": SimpleNamespace(keyboard=keyboard),
                                     "pynput.keyboard": keyboard, "pyautogui": pyautogui}),
            patch("hand_tracking.app.Camera", return_value=nullcontext(SimpleNamespace(read=read_frame))),
            patch("hand_tracking.app.HandTracker", return_value=nullcontext(SimpleNamespace(detect=lambda *_: observation))),
            patch("hand_tracking.app.extract_features", side_effect=list(vectors)),
            patch("hand_tracking.app.cv2.namedWindow"),
            patch("hand_tracking.app.cv2.imshow"),
            patch("hand_tracking.app.cv2.destroyAllWindows"),
            patch("hand_tracking.app.poll_key", return_value=0),
            patch.object(gesture_model, "load_gesture_model", return_value=(object(), 19)),
            patch.object(gesture_model, "predict_gesture", return_value=(Gesture.SWIPE_LEFT, 0.999)),
            patch("hand_tracking.control.send_gesture_action", return_value="PREV SLIDE") as send,
        ):
            path = Path(temporary) / "startup.jsonl"
            run_preview(config, max_frames=36, predict=True, evaluation_log=path)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

        confirmed = [row["timestamp_ms"] for row in rows if row["event"] == "gesture_confirmed"]
        sent = [row["timestamp_ms"] for row in rows if row["event"] == "action_dispatched"]
        self.assertEqual(confirmed, [750, 1750])
        self.assertEqual(sent, [1750])
        send.assert_called_once_with(Gesture.SWIPE_LEFT, config.scroll_steps)

    def test_stream7_infers_after_110_ms_between_valid_frames(self):
        root = Path(__file__).resolve().parents[1]
        config = replace(load_config(root / "configs" / "ipn_hands_stream7.json"),
                         startup_min_samples=None, finger_volume_stream=False)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        timestamps = (*range(0, 950, 50), 1010)
        observation = SimpleNamespace(reason=None, landmarks_xy=np.ones((21, 2), dtype=np.float32))
        with (
            patch("hand_tracking.app.Camera") as camera,
            patch("hand_tracking.app.HandTracker") as tracker,
            patch("hand_tracking.app.extract_features", return_value=np.zeros(44, dtype=np.float32)),
            patch.object(gesture_model, "load_gesture_model", return_value=(object(), 19)),
            patch.object(gesture_model, "predict_gesture", return_value=(Gesture.BACKGROUND, 0.999))
            as predict,
        ):
            camera.return_value.__enter__.return_value.read.side_effect = [
                CameraFrame(timestamp, image) for timestamp in timestamps
            ]
            tracker.return_value.__enter__.return_value.detect.return_value = observation
            result = run_preview(config, headless=True, max_frames=len(timestamps), predict=True)

        self.assertEqual(result["buffer_size"], 20)
        self.assertEqual(result["sequences_ready"], 1)
        predict.assert_called_once()

    def test_stream7_bridges_only_one_ambiguous_frame_with_continuous_hand(self):
        config = replace(load_config(STREAM_CONFIG), finger_volume_stream=False)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        hand = SimpleNamespace(reason=None, landmarks_xy=np.ones((21, 2)), handedness="Right")
        ambiguous = SimpleNamespace(reason="multiple_hands", landmarks_xy=None, handedness=None)
        for count, gap, dx, side, expected in (
            (1, 109, 0.03, "Right", 1), (2, 109, 0.03, "Right", 0),
            (1, 111, 0.03, "Right", 0), (1, 109, 0.3, "Right", 0),
            (1, 109, 0.03, "Left", 0),
        ):
            times = [*range(0, 650, 50), *[640, 680][:count], 600 + gap]
            last = SimpleNamespace(reason=None, landmarks_xy=hand.landmarks_xy, handedness=side)
            with (
                self.subTest(count=count, gap=gap, dx=dx, side=side),
                patch("hand_tracking.app.Camera") as camera,
                patch("hand_tracking.app.HandTracker") as tracker,
                patch("hand_tracking.app.extract_features",
                      side_effect=[np.zeros(44)] * 13 + [np.r_[np.zeros(42), dx, 0]]),
                patch.object(gesture_model, "load_gesture_model", return_value=(object(), 19)),
                patch.object(gesture_model, "predict_gesture", return_value=(Gesture.BACKGROUND, 0.999)) as predict,
            ):
                camera.return_value.__enter__.return_value.read.side_effect = [CameraFrame(t, image) for t in times]
                tracker.return_value.__enter__.return_value.detect.side_effect = [hand] * 13 + [ambiguous] * count + [last]
                result = run_preview(config, headless=True, max_frames=len(times), predict=True)
                self.assertEqual(result["sequences_ready"], expected)
                self.assertEqual(predict.call_count, expected)

    def test_model_load_failure_is_written_as_failed_evaluation_session(self):
        config = load_config(STREAM_CONFIG)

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
        config = load_config(STREAM_CONFIG)
        config = replace(config, stable_ms=1, min_predictions=1)
        camera, tracker, buffer = _mock_preview_resources(
            (1000, 1100, 1200), 0.0, lambda: _wrist_sequence(0.06),
        )

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "runtime.jsonl"
            with (
                patch("hand_tracking.app.Camera", return_value=camera),
                patch("hand_tracking.app.HandTracker", return_value=tracker),
                patch("hand_tracking.app.SequenceBuffer", return_value=buffer),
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

    def _run_mock_preview(
        self, wrist_travel, model_label, confidence=0.995, *,
        sequence=None, config=None, enable_control=True, following_label=None,
    ):
        if config is None:
            config = self._plain_model_config()
        camera, tracker, buffer = _mock_preview_resources(
            (1000, 1100, 1200, 1300), 1.0,
            lambda: sequence if sequence is not None else _wrist_sequence(wrist_travel),
        )

        class FakeHotkeys:
            def __init__(self, handlers):
                self.handlers = handlers

            def __enter__(self):
                if enable_control:
                    self.handlers[f"<{config.toggle_key}>"]()
                return self

            def __exit__(self, *args):
                return False

        fake_keyboard = SimpleNamespace(GlobalHotKeys=FakeHotkeys)
        fake_pyautogui = SimpleNamespace(FailSafeException=type("FailSafeException", (Exception,), {}))
        predictions = None
        if following_label is not None:
            predictions = [(model_label, confidence)] * 3 + [(following_label, confidence)]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "runtime.jsonl"
            with (
                patch.dict(sys.modules, {
                    "pynput": SimpleNamespace(keyboard=fake_keyboard),
                    "pynput.keyboard": fake_keyboard,
                    "pyautogui": fake_pyautogui,
                }),
                patch("hand_tracking.app.Camera", return_value=camera),
                patch("hand_tracking.app.HandTracker", return_value=tracker),
                patch("hand_tracking.app.SequenceBuffer", return_value=buffer),
                patch("hand_tracking.app.extract_features", return_value=np.zeros(44, dtype=np.float32)),
                patch("hand_tracking.app.draw_preview") as draw_preview,
                patch("hand_tracking.app.poll_key", return_value=0),
                patch("hand_tracking.app.cv2.namedWindow"),
                patch("hand_tracking.app.cv2.imshow"),
                patch("hand_tracking.app.cv2.destroyAllWindows"),
                patch.object(gesture_model, "load_gesture_model", return_value=(object(), {})),
                patch.object(gesture_model, "predict_gesture",
                             return_value=(model_label, confidence), side_effect=predictions),
                patch("hand_tracking.control.send_gesture_action", return_value={
                    Gesture.SWIPE_RIGHT: "NEXT SLIDE",
                    Gesture.SWIPE_UP: "SCROLL UP",
                    Gesture.ZOOM_IN: "VOLUME UP",
                    Gesture.ZOOM_OUT: "VOLUME DOWN",
                }.get(model_label, "PREV SLIDE")) as send_action,
                patch("hand_tracking.app.monotonic_ns", side_effect=(1_220_000_000, 1_240_000_000), create=True),
            ):
                summary = run_preview(
                    config, headless=False, max_frames=4, predict=True,
                    evaluation_log=path,
                )

            events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            return config, summary, events, draw_preview.call_args.kwargs["footer"], send_action

    def _plain_model_config(self):
        return replace(
            load_config(STREAM_CONFIG), finger_volume_stream=False, throw_motion_assist=False,
            zoom_in_motion_confidence_threshold=None, gesture_switch_stable_ms=None,
            zoom_aperture_fallback=False, zoom_rearm_hold_ms=None, up_motion_confidence_threshold=None,
        )

    def test_throw_confirmation_is_visible_in_control_off_preview(self):
        _, summary, events, footer, send_action = self._run_mock_preview(
            0.06, Gesture.SWIPE_LEFT, enable_control=False,
        )
        self.assertIn("Control OFF", footer)
        self.assertIn("Last confirmed: TLT - Throw left (1)", footer)
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
        self.assertNotIn("action_dispatched", [event["event"] for event in events])
        send_action.assert_not_called()

    def test_palm_sweep_matches_replay_without_using_background_confidence(self):
        from hand_tracking.runtime_replay import replay_gate_stream

        config = load_config(STREAM_CONFIG)
        for direction, sign in ((Gesture.SWIPE_LEFT, -1), (Gesture.SWIPE_RIGHT, 1)):
            sequence = _wrist_sequence(0)
            sequence[-8:, 42] += sign * np.linspace(0, 0.22, 8)
            sequence[:, [17, 25, 33, 41]] = -1
            _, _, events, footer, send = self._run_mock_preview(
                0, Gesture.BACKGROUND, config=config, sequence=sequence, enable_control=False,
            )
            actual = [e for e in events if e["event"] == "gesture_confirmed"]
            self.assertEqual(len(actual), 1)
            self.assertEqual(actual[0]["gesture"], direction.name)
            self.assertEqual(actual[0]["source"], "horizontal_stroke")
            self.assertIsNone(actual[0]["confidence"])
            self.assertIn("Seen:", footer)
            send.assert_not_called()
            steps = [dict(timestamp_ms=e["timestamp_ms"], prediction="BACKGROUND", confidence=0.995,
                          horizontal_stroke=e["prediction"]["horizontal_stroke"])
                     for e in events if e["event"] == "frame"]
            replay = replay_gate_stream(steps, config)
            fields = ("timestamp_ms", "gesture", "source", "confidence")
            self.assertEqual([[e[k] for k in fields] for e in replay], [[actual[0][k] for k in fields]])

    def test_current_horizontal_prediction_is_distinct_from_last_throw_up(self):
        sequence = _wrist_sequence(0.0)
        sequence[:, -1] = np.linspace(0.30, 0.22, 20)
        for direction, name in ((Gesture.SWIPE_LEFT, "TLT - Throw left"),
                                (Gesture.SWIPE_RIGHT, "TRT - Throw right")):
            with self.subTest(direction=direction):
                _, _, events, footer, _ = self._run_mock_preview(
                    0.0, Gesture.SWIPE_UP, sequence=sequence,
                    enable_control=False, following_label=direction,
                )
                self.assertIn(f"Now: {name} 99.5%", footer)
                self.assertIn("Last confirmed: TUP - Throw up (1)", footer)
                self.assertEqual([row["gesture"] for row in events if row["event"] == "gesture_confirmed"],
                                 ["SWIPE_UP"])

    def test_control_on_logs_dispatch_separately_from_gate_confirmation(self):
        config, summary, events, footer, send_action = self._run_mock_preview(0.06, Gesture.SWIPE_LEFT)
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
        _, summary, events, footer, send_action = self._run_mock_preview(0.002, Gesture.SWIPE_UP)
        self.assertIn("Control ON | Now: Non-gesture | Last confirmed: - (0)", footer)
        send_action.assert_not_called()
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 0)
        frame = next(record for record in events if record["event"] == "frame")
        self.assertEqual(frame["prediction"]["label"], "SWIPE_UP")
        self.assertEqual(frame["prediction"]["decision"], "BACKGROUND")
        self.assertTrue(frame["prediction"]["stationary_wrist"])

    def test_right_prediction_below_general_threshold_requires_rightward_wrist_motion(self):
        for travel, expected_actions in ((0.08, 1), (-0.08, 0)):
            with self.subTest(wrist_travel=travel):
                config, summary, events, _, send_action = self._run_mock_preview(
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
        _, summary, events, footer, send_action = self._run_mock_preview(
            0.0, Gesture.SWIPE_UP, sequence=sequence,
        )

        send_action.assert_not_called()
        self.assertIn("Control ON | Now: Non-gesture | Last confirmed: - (0)", footer)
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
        config, summary, events, footer, send_action = self._run_mock_preview(
            0.0, Gesture.SWIPE_UP, sequence=sequence,
        )

        send_action.assert_called_once_with(Gesture.SWIPE_UP, config.scroll_steps)
        self.assertIn("TUP - Throw up", footer)
        self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
        prediction = next(record["prediction"] for record in events if record["event"] == "frame")
        self.assertTrue(prediction["upward_motion"])

    def test_stream7_throw_up_scrolls_on_clear_rise_but_ignores_light_shake(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json"
        config = load_config(path)
        for trajectory, confidence, expected in (
            (np.r_[np.full(10, 0.30), np.linspace(0.30, 0.22, 10)], 0.95, True),
            (0.30 + np.tile((-0.013, 0.013), 10), 0.999, False),
            (np.linspace(0.22, 0.30, 20), 0.999, False),
        ):
            with self.subTest(confidence=confidence, start=trajectory[0]):
                sequence = _wrist_sequence(0.0)
                sequence[:, -1] = trajectory
                _, summary, events, footer, send_action = self._run_mock_preview(
                    0.0, Gesture.SWIPE_UP, confidence=confidence, sequence=sequence, config=config,
                )
                self.assertEqual(summary["runtime_evaluation"]["actions_dispatched"], int(expected))
                if expected:
                    send_action.assert_called_once_with(Gesture.SWIPE_UP, config.scroll_steps)
                    dispatch = next(event for event in events if event["event"] == "action_dispatched")
                    self.assertEqual(dispatch["action"], "SCROLL UP")
                else:
                    send_action.assert_not_called()
                    self.assertEqual(footer, "Control ON | Open or pinch | Last: -")

    def test_zoom_in_motion_support_rejects_jitter_and_large_wrist_travel(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json"
        config = replace(load_config(path), zoom_in_motion_confidence_threshold=0.97)
        for wrist_travel, jitter, expected_actions in (
            (0.0, 0.0, 1), (0.0, 0.2, 0), (0.22, 0.0, 0),
        ):
            with self.subTest(wrist_travel=wrist_travel, jitter=jitter):
                sequence = _wrist_sequence(wrist_travel)
                trace = np.linspace(0.35, 1.20, len(sequence)) + np.tile((jitter, -jitter), 10)
                sequence[:, 16] = sequence[:, 24] = trace
                _, summary, events, _, _ = self._run_mock_preview(
                    wrist_travel, Gesture.ZOOM_IN, confidence=0.98, sequence=sequence, config=config,
                )
                prediction = next(record["prediction"] for record in events if record["event"] == "frame")
                self.assertTrue(prediction["zoom_motion"])
                self.assertEqual(prediction["steady_finger_spread"], bool(expected_actions))
                self.assertEqual(summary["runtime_evaluation"]["actions_dispatched"], expected_actions)

    def test_zoom_can_confirm_with_a_still_wrist_only_when_fingers_move(self):
        config = self._plain_model_config()
        for label, start, end, banner in (
            (Gesture.ZOOM_IN, 0.2, 1.0, "ZIN - Zoom in"),
            (Gesture.ZOOM_OUT, 1.0, 0.2, "ZOT - Zoom out"),
        ):
            with self.subTest(label=label):
                sequence = _wrist_sequence(0.0)
                sequence[:, 16] = sequence[:, 24] = np.linspace(start, end, len(sequence))
                _, summary, events, footer, send_action = self._run_mock_preview(
                    0.0, label, sequence=sequence, config=config,
                )
                send_action.assert_called_once_with(label, config.scroll_steps)
                self.assertIn(banner, footer)
                self.assertEqual(summary["runtime_evaluation"]["gesture_confirmations"], 1)
                prediction = next(record["prediction"] for record in events if record["event"] == "frame")
                self.assertTrue(prediction["stationary_wrist"])
                self.assertTrue(prediction["zoom_motion"])

                sequence[:, 16] = sequence[:, 24] = end
                _, held_summary, _, held_footer, held_action = self._run_mock_preview(
                    0.0, label, sequence=sequence, config=config,
                )
                held_action.assert_not_called()
                self.assertIn("Non-gesture", held_footer)
                self.assertEqual(held_summary["runtime_evaluation"]["gesture_confirmations"], 0)

    def test_stream_volume_preview_shows_the_dispatched_action(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "ipn_hands_stream7.json"
        config = load_config(path)
        sequence = _wrist_sequence(0.0)
        sequence[:, 16] = sequence[:, 24] = np.linspace(0.2, 1.3, len(sequence))
        for score, footer_text, dispatched in (
            (0.8, "Last: -", False),
            (0.995, "Last: VOLUME UP", True),
        ):
            with self.subTest(score=score):
                _, _, events, footer, send_action = self._run_mock_preview(
                    0.0, Gesture.ZOOM_IN, confidence=score, sequence=sequence, config=config,
                )
                self.assertIn(footer_text, footer)
                self.assertEqual(send_action.called, dispatched)
                self.assertEqual(
                    [event["action"] for event in events if event["event"] == "action_dispatched"],
                    ["VOLUME UP"] if dispatched else [],
                )


if __name__ == "__main__":
    unittest.main()
