"""Camera, landmark and feature preview with optional gesture prediction."""

from contextlib import nullcontext
import hashlib
from importlib import metadata as package_metadata
from pathlib import Path
import platform
from queue import SimpleQueue
from threading import Event
from time import monotonic_ns, perf_counter, perf_counter_ns
import sys

import cv2
import numpy as np

from .camera import Camera
from . import __version__
from .config import ProjectConfig
from .features import SequenceBuffer, extract_features, wrist_is_stationary, wrist_moving_right, wrist_moving_up
from .labels import Gesture
from .landmarks import HandTracker
from .runtime_evaluation import RuntimeEventLog


HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def draw_preview(image, observation, state, buffer_size, config, fps,
                 footer="PREVIEW ONLY | Q / ESC / close window: exit"):
    if observation.landmarks_xy is not None:
        height, width = image.shape[:2]
        points = observation.landmarks_xy * [width, height]
        points = np.clip(points, [0, 0], [width - 1, height - 1]).astype(int)
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, tuple(points[start]), tuple(points[end]), (70, 200, 100), 2)
        for point in points:
            cv2.circle(image, tuple(point), 3, (70, 220, 240), -1)
    cv2.rectangle(image, (0, 0), (image.shape[1], 88), (25, 25, 25), -1)
    lines = (
        f"Hand: {state} | FPS: {fps:.1f} | Mirror: {config.mirror}",
        f"Features: 44 | Samples: {buffer_size}/{config.sequence_length} @ {config.sample_rate_hz} Hz",
        footer,
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    margin = 10
    available_width = max(1, image.shape[1] - 2 * margin)
    (footer_width, _), _ = cv2.getTextSize(footer, font, font_scale, 1)
    footer_scale = font_scale
    if footer_width > available_width:
        footer_scale *= available_width / footer_width
    scales = (font_scale, font_scale, footer_scale)
    for index, (text, scale) in enumerate(zip(lines, scales, strict=True)):
        cv2.putText(
            image, text, (margin, 23 + index * 26), font, scale,
            (240, 240, 240), 1, cv2.LINE_AA,
        )


def poll_key(window: str) -> int:
    """Return a key, treating a closed native window as Escape."""
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        return key
    try:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return 27
    except cv2.error:
        return 27
    return key


def _runtime_log_metadata(config: ProjectConfig, path: Path) -> dict:
    checkpoint_hash = None
    if config.checkpoint_path.is_file():
        digest = hashlib.sha256()
        with config.checkpoint_path.open("rb") as checkpoint:
            for block in iter(lambda: checkpoint.read(1024 * 1024), b""):
                digest.update(block)
        checkpoint_hash = digest.hexdigest()
    package_versions = {}
    for package in ("opencv-contrib-python", "mediapipe", "torch"):
        try:
            package_versions[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            package_versions[package] = None
    return {
        "session_id": path.stem,
        "project_version": __version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "package_versions": package_versions,
        "dataset_source": config.dataset_source,
        "landmark_source": config.landmark_source,
        "checkpoint_name": config.checkpoint_path.name,
        "checkpoint_sha256": checkpoint_hash,
        "camera_index": config.camera_index,
        "frame_size": [config.frame_width, config.frame_height],
        "mirror": config.mirror,
        "sequence_length": config.sequence_length,
        "sample_rate_hz": config.sample_rate_hz,
        "feature_dim": config.feature_dim,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "confidence_threshold": config.confidence_threshold,
        "stationary_wrist_threshold": config.stationary_wrist_threshold,
        "up_motion_min_displacement": config.up_motion_min_displacement,
        "right_motion_min_displacement": config.right_motion_min_displacement,
        "right_motion_confidence_threshold": config.right_motion_confidence_threshold,
        "right_motion_stable_ms": config.right_motion_stable_ms,
        "right_motion_release_ms": config.background_ms if config.right_motion_min_displacement > 0 else None,
        "stable_ms": config.stable_ms,
        "min_predictions": config.min_predictions,
        "cooldown_ms": config.cooldown_ms,
        "background_ms": config.background_ms,
        "control_starts_off": True,
    }


def _latency_summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    return {
        "count": len(values),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def run_preview(
    config: ProjectConfig,
    headless: bool = False,
    max_frames: int | None = None,
    *,
    predict: bool = False,
    evaluation_log: str | Path | None = None,
) -> dict:
    """Preview frames in memory and dispatch confirmed gestures when enabled."""
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive.")
    if headless and max_frames is None:
        raise ValueError("Headless preview requires max_frames to avoid an endless run.")
    footer = "PREVIEW ONLY | Q / ESC / close window: exit"
    hotkeys = nullcontext()
    toggle_requests = SimpleQueue()
    stop_requested = Event()
    control_enabled = False
    control_status = "OFF"
    event_log = None
    gesture_confirmations = 0
    actions_dispatched = 0
    action_errors = 0

    if evaluation_log is not None:
        log_path = Path(evaluation_log)
        event_log = RuntimeEventLog(log_path, _runtime_log_metadata(config, log_path))

    try:
        if predict:
            from .control import GestureGate, send_gesture_action
            from .model import load_gesture_model, predict_gesture

            model, _ = load_gesture_model(config)
            gate = GestureGate(config)
            display_names = {}
            if config.dataset_source == "ipn_hands":
                from .ipn_hands import ipn_display_names

                display_names = ipn_display_names(mirror=config.mirror)
            last_confirmed = "-"
            confirmed_count = 0
            footer = "Control OFF | Collecting samples..."

            if not headless:
                from pynput.keyboard import GlobalHotKeys
                from pyautogui import FailSafeException

                hotkeys = GlobalHotKeys({
                    f"<{config.toggle_key}>": lambda: toggle_requests.put(None),
                    f"<{config.stop_key}>": stop_requested.set,
                })
    except Exception as error:
        if event_log is not None:
            event_log.close(status="failed", error_type=type(error).__name__)
        raise

    buffer = SequenceBuffer(config.sequence_length, config.sample_rate_hz)
    frames = valid_frames = ready_count = 0
    inference_times_ms = []
    processing_times_ms = []
    frame_intervals_ms = []
    frame_gaps_over_100ms = 0
    previous_frame_timestamp_ms = None
    state = "starting"
    window = "Hand-Tracking | camera and features"
    window_created = False
    stop_reason = "frame_limit" if max_frames is not None else "window_or_hotkey"
    started = perf_counter()
    try:
        with hotkeys, HandTracker(config.landmarker_path) as tracker, Camera(config) as camera:
            started = perf_counter()
            if not headless:
                cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
                window_created = True
            while max_frames is None or frames < max_frames:
                frame = camera.read()
                frame_started_ns = perf_counter_ns()
                frame_interval_ms = None
                if previous_frame_timestamp_ms is not None:
                    frame_interval_ms = frame.timestamp_ms - previous_frame_timestamp_ms
                    frame_intervals_ms.append(float(frame_interval_ms))
                    if frame_interval_ms > 100:
                        frame_gaps_over_100ms += 1
                previous_frame_timestamp_ms = frame.timestamp_ms
                if stop_requested.is_set():
                    stop_reason = "stop_hotkey"
                    if event_log is not None:
                        event_log.write("stop_requested", timestamp_ms=frame.timestamp_ms,
                                        mechanism="hotkey")
                    break

                while not toggle_requests.empty():
                    toggle_requests.get_nowait()
                    control_enabled = not control_enabled
                    control_status = "ON" if control_enabled else "OFF"
                    buffer.reset()
                    gate.reset()
                    last_confirmed = "-"
                    footer = f"Control {control_status} | Collecting samples..."
                    if event_log is not None:
                        event_log.write(
                            "control_toggled",
                            timestamp_ms=frame.timestamp_ms,
                            control_enabled=control_enabled,
                        )

                observation = tracker.detect(frame.image, frame.timestamp_ms)
                vector = None
                state = observation.reason or "one_hand"
                if observation.landmarks_xy is not None:
                    height, width = frame.image.shape[:2]
                    try:
                        vector = extract_features(observation.landmarks_xy, (width, height))
                    except ValueError:
                        state = "invalid_landmarks"
                sequence = buffer.push(frame.timestamp_ms, vector)
                prediction = None
                inference_ms = None
                if predict:
                    if sequence is not None:
                        inference_started_ns = perf_counter_ns()
                        label, confidence = predict_gesture(model, sequence)
                        inference_ms = (perf_counter_ns() - inference_started_ns) / 1_000_000
                        inference_times_ms.append(inference_ms)
                        stationary_wrist = wrist_is_stationary(
                            sequence, config.stationary_wrist_threshold
                        )
                        rightward_motion = wrist_moving_right(sequence, config.right_motion_min_displacement)
                        upward_motion = label == Gesture.SWIPE_UP and wrist_moving_up(
                            sequence, config.up_motion_min_displacement, config.sample_rate_hz,
                        )
                        show_background = stationary_wrist or gate.rejects_up_motion(label, upward_motion)
                        decision = Gesture.BACKGROUND if show_background else label
                        prediction = {
                            "label": label.name,
                            "confidence": float(confidence),
                            "decision": decision.name,
                            "stationary_wrist": stationary_wrist,
                            "rightward_motion": rightward_motion,
                            "upward_motion": upward_motion,
                        }

                        if control_enabled or event_log is not None:
                            confirmed = gate.update(
                                label, confidence, frame.timestamp_ms,
                                stationary_wrist=stationary_wrist, rightward_motion=rightward_motion,
                                upward_motion=upward_motion,
                            )
                            if confirmed is not None:
                                gesture_confirmations += 1
                                if event_log is not None:
                                    event_log.write(
                                        "gesture_confirmed",
                                        timestamp_ms=frame.timestamp_ms,
                                        gesture=confirmed.name,
                                        confidence=float(confidence),
                                        control_enabled=control_enabled,
                                        action_dispatched=False,
                                    )
                                if (control_enabled and not stop_requested.is_set()
                                        and toggle_requests.empty()):
                                    dispatch_started_ns = monotonic_ns()
                                    try:
                                        action = send_gesture_action(
                                            confirmed, config.scroll_steps
                                        )
                                    except FailSafeException as error:
                                        action_errors += 1
                                        if event_log is not None:
                                            event_log.write(
                                                "action_error",
                                                timestamp_ms=frame.timestamp_ms,
                                                gesture=confirmed.name,
                                                error_type=type(error).__name__,
                                            )
                                        print("PyAutoGUI fail-safe triggered. Stopping.")
                                        break

                                    dispatch_ended_ns = monotonic_ns()
                                    dispatch_ms = (dispatch_ended_ns - dispatch_started_ns) / 1_000_000
                                    if event_log is not None:
                                        event_log.write(
                                            "action_dispatched",
                                            timestamp_ms=frame.timestamp_ms,
                                            gesture=confirmed.name,
                                            action=action,
                                            dispatch_ms=dispatch_ms,
                                            dispatched_at_monotonic_ms=dispatch_ended_ns / 1_000_000,
                                        )
                                    actions_dispatched += 1
                                    last_confirmed = action
                                    confirmed_count += 1
                        if show_background:
                            display_prediction = "Non-gesture"
                        else:
                            display_label = display_names.get(label, label.name)
                            display_prediction = f"{display_label} {confidence:.1%}"
                        footer = (
                            f"Control {control_status} | {display_prediction} | "
                            f"Confirmed: {last_confirmed} ({confirmed_count})"
                        )
                    elif buffer.size < config.sequence_length:
                        gate.update(None, 0.0, frame.timestamp_ms)
                        footer = (
                            f"Control {control_status} | Collecting samples... | "
                            f"Confirmed: {confirmed_count}"
                        )
                frames += 1
                valid_frames += int(vector is not None)
                ready_count += int(sequence is not None)
                processing_ms = (perf_counter_ns() - frame_started_ns) / 1_000_000
                processing_times_ms.append(processing_ms)
                if event_log is not None:
                    event_log.write(
                        "frame",
                        timestamp_ms=frame.timestamp_ms,
                        interval_ms=frame_interval_ms,
                        state=state,
                        valid_hand=vector is not None,
                        buffer_size=buffer.size,
                        sequence_ready=sequence is not None,
                        prediction=prediction,
                        inference_ms=inference_ms,
                        processing_ms=processing_ms,
                        control_enabled=control_enabled,
                    )
                if not headless:
                    fps = frames / max(perf_counter() - started, 1e-9)
                    draw_preview(
                        frame.image, observation, state, buffer.size, config, fps,
                        footer=footer,
                    )
                    cv2.imshow(window, frame.image)
                    if poll_key(window) in (27, ord("q")):
                        stop_reason = "preview_window_closed"
                        if event_log is not None:
                            event_log.write("stop_requested", timestamp_ms=frame.timestamp_ms,
                                            mechanism="preview_window")
                        break
    except KeyboardInterrupt:
        if event_log is not None:
            event_log.close(status="interrupted", error_type="KeyboardInterrupt")
        raise
    except Exception as error:
        if event_log is not None:
            event_log.close(status="failed", error_type=type(error).__name__)
        raise
    finally:
        if window_created:
            cv2.destroyAllWindows()
    elapsed = max(perf_counter() - started, 1e-9)
    summary = {
        "mode": "preview",
        "frames": frames,
        "valid_hand_frames": valid_frames,
        "average_processing_fps": round(frames / elapsed, 2),
        "buffer_size": buffer.size,
        "sequences_ready": ready_count,
        "last_sequence_shape": [config.sequence_length, 44] if buffer.size == config.sequence_length else None,
        "last_state": state,
        "control_enabled": control_enabled,
        "recording_enabled": False,
    }
    if event_log is not None:
        summary["runtime_evaluation"] = {
            "session_id": Path(evaluation_log).stem,
            "inference_latency": _latency_summary(inference_times_ms),
            "processing_latency": _latency_summary(processing_times_ms),
            "frame_interval": _latency_summary(frame_intervals_ms),
            "frame_gaps_over_100ms": frame_gaps_over_100ms,
            "gesture_confirmations": gesture_confirmations,
            "actions_dispatched": actions_dispatched,
            "action_errors": action_errors,
            "stop_reason": stop_reason,
        }
        event_log.close(summary=summary["runtime_evaluation"])
    return summary
