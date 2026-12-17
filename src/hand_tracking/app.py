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
from .down_flick import DownFlickStream
from .features import (
    SequenceBuffer, clear_horizontal_wrist_motion, extract_features, has_recent_gesture_motion, horizontal_throw_flick,
    vertical_throw_flick, wrist_is_stationary,
    throw_motion_support, wrist_moving_right, wrist_up_motion, zoom_aperture_gesture, zoom_finger_motion, zoom_fingers_still,
)
from .finger_volume import FingerVolumeStream
from .labels import Gesture, ZOOM_GESTURES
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
    if config.finger_volume_stream:
        hand_status = {"one_hand": "Hand tracked", "multiple_hands": "Show only one hand"}.get(state, "Show one hand")
        lines = (f"{hand_status} | F8 control | F9 exit", footer)
    else:
        lines = (
            f"Hand: {state} | FPS: {fps:.1f} | Mirror: {config.mirror}",
            f"Features: 44 | Samples: {buffer_size}/{config.sequence_length} @ {config.sample_rate_hz} Hz",
            footer,
        )
    cv2.rectangle(image, (0, 0), (image.shape[1], 10 + 26 * len(lines)), (25, 25, 25), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    margin = 10
    available_width = max(1, image.shape[1] - 2 * margin)
    (footer_width, _), _ = cv2.getTextSize(footer, font, font_scale, 1)
    footer_scale = font_scale
    if footer_width > available_width:
        footer_scale *= available_width / footer_width
    scales = (font_scale,) * (len(lines) - 1) + (footer_scale,)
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
        "startup_min_samples": config.startup_min_samples,
        "startup_confidence_threshold": config.startup_confidence_threshold,
        "finger_volume_stream": config.finger_volume_stream,
        "finger_volume_detector": "landmark_transition" if config.finger_volume_stream else None,
        "bridge_tracking_gap": config.bridge_tracking_gap,
        "valid_frame_gap_grace_ms": config.valid_frame_gap_grace_ms,
        "class_names": list(config.class_names),
        "sample_rate_hz": config.sample_rate_hz,
        "feature_dim": config.feature_dim,
        "hidden_size": config.hidden_size,
        "num_layers": config.num_layers,
        "confidence_threshold": config.confidence_threshold,
        "stationary_wrist_threshold": config.stationary_wrist_threshold,
        "up_motion_min_displacement": config.up_motion_min_displacement,
        "up_motion_confidence_threshold": config.up_motion_confidence_threshold,
        "right_motion_min_displacement": config.right_motion_min_displacement,
        "right_motion_confidence_threshold": config.right_motion_confidence_threshold,
        "right_motion_stable_ms": config.right_motion_stable_ms,
        "throw_motion_assist": config.throw_motion_assist,
        "zoom_in_motion_confidence_threshold": config.zoom_in_motion_confidence_threshold,
        "zoom_in_recent_motion_confidence_threshold": config.zoom_in_recent_motion_confidence_threshold,
        "zoom_out_recent_motion_confidence_threshold": config.zoom_out_recent_motion_confidence_threshold,
        "zoom_out_rearmed_confidence_threshold": config.zoom_out_rearmed_confidence_threshold,
        "zoom_out_confidence_ema_alpha": config.zoom_out_confidence_ema_alpha,
        "zoom_rearm_hold_ms": config.zoom_rearm_hold_ms,
        "zoom_reacquire_ms": config.zoom_reacquire_ms,
        "zoom_aperture_fallback": config.zoom_aperture_fallback,
        "right_motion_release_ms": config.background_ms if config.right_motion_min_displacement > 0 else None,
        "stable_ms": config.stable_ms,
        "min_predictions": config.min_predictions,
        "cooldown_ms": config.cooldown_ms,
        "background_ms": config.background_ms,
        "gesture_switch_stable_ms": config.gesture_switch_stable_ms,
        "late_switch_motion_predictions": config.late_switch_motion_predictions,
        "horizontal_after_up_min_displacement": config.horizontal_after_up_min_displacement,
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

                display_names = ipn_display_names(mirror=config.mirror, include_zoom=config.includes_zoom)
            last_confirmed = "-"
            confirmed_count = 0
            footer = "Control OFF | Now: Collecting samples... | Last confirmed: - (0)"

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

    finger_stream = FingerVolumeStream() if predict and config.finger_volume_stream else None
    down_stream = DownFlickStream() if predict and config.throw_motion_assist else None
    min_samples = (config.startup_min_samples or config.sequence_length) if predict else config.sequence_length
    buffer = SequenceBuffer(
        config.sequence_length, config.sample_rate_hz,
        valid_frame_gap_grace_ms=config.valid_frame_gap_grace_ms,
        min_samples=min_samples,
    )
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
                    if finger_stream is not None:
                        finger_stream.reset_for_control_toggle(frame.timestamp_ms)
                    if down_stream is not None:
                        down_stream.reset()
                    last_confirmed = "-"
                    footer = (
                        f"Control {control_status} | Now: Collecting samples... | "
                        f"Last confirmed: - ({confirmed_count})"
                    )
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
                if config.bridge_tracking_gap and state == "no_hand":
                    buffer.bridge_missing(frame.timestamp_ms)
                    sequence = None
                else:
                    sequence = buffer.push(frame.timestamp_ms, vector)
                prediction = None
                inference_ms = None
                finger_motion = None
                down_motion = False
                down_return = False
                strong_down_flick = False
                if down_stream is not None:
                    if state == "invalid_landmarks":
                        down_stream.reset()
                    else:
                        down_motion = down_stream.push(
                            frame.timestamp_ms, vector, ambiguous_hand=state == "multiple_hands",
                        )
                        down_return = down_stream.returning
                        strong_down_flick = down_stream.strong
                if predict:
                    gate.observe_hand_presence(frame.timestamp_ms, no_hand=state == "no_hand")
                    model_prediction = None
                    confirmed = None
                    confirmation_source = "model"
                    confirmation_confidence = None
                    display_prediction = None
                    if finger_stream is not None:
                        finger_motion = finger_stream.push(frame.timestamp_ms, vector)
                        if finger_motion is not None:
                            confirmed = gate.confirm_finger_volume(finger_motion, frame.timestamp_ms)
                            if confirmed is not None:
                                confirmation_source = "finger_motion"
                    if confirmed is None and sequence is not None:
                        inference_started_ns = perf_counter_ns()
                        model_prediction = predict_gesture(model, sequence)
                        inference_ms = (perf_counter_ns() - inference_started_ns) / 1_000_000
                        inference_times_ms.append(inference_ms)
                    if confirmed is None and down_motion:
                        confirmed = gate.confirm_down_flick(frame.timestamp_ms, model_prediction, strong=strong_down_flick)
                        if confirmed is not None:
                            confirmation_source = "down_flick"

                    if confirmed is None and model_prediction is not None and buffer.size >= min_samples:
                        label, confidence = model_prediction
                        startup_window = buffer.size < config.sequence_length
                        stationary_wrist = wrist_is_stationary(
                            sequence, config.stationary_wrist_threshold
                        )
                        rightward_motion = wrist_moving_right(sequence, config.right_motion_min_displacement)
                        upward_motion, strong_upward_motion = False, False
                        if label == Gesture.SWIPE_UP:
                            upward_motion, strong_upward_motion = wrist_up_motion(
                                sequence, config.up_motion_min_displacement, config.sample_rate_hz,
                                check_steady=config.up_motion_confidence_threshold is not None,
                            )
                        zoom_motion, steady_finger_spread = False, False
                        if label in ZOOM_GESTURES:
                            zoom_motion, steady_finger_spread = zoom_finger_motion(
                                sequence, spreading=label == Gesture.ZOOM_IN,
                            )
                        recent_gesture_motion = ((startup_window or config.gesture_switch_stable_ms is not None)
                                                 and has_recent_gesture_motion(sequence, label, config.sample_rate_hz))
                        startup_rejected = startup_window and not gate.allows_startup_prediction(
                            label, confidence, recent_gesture_motion,
                        )
                        clear_horizontal_motion = clear_horizontal_wrist_motion(
                            sequence, label, config.sample_rate_hz, config.horizontal_after_up_min_displacement,
                        )
                        throw_motion_supported = config.throw_motion_assist and throw_motion_support(
                            sequence, label, config.sample_rate_hz,
                        )
                        horizontal_flick = config.throw_motion_assist and horizontal_throw_flick(
                            sequence, label, config.sample_rate_hz,
                        )
                        vertical_flick = config.throw_motion_assist and vertical_throw_flick(
                            sequence, label, config.sample_rate_hz,
                        )
                        fingers_still = None
                        if config.zoom_rearm_hold_ms is not None:
                            fingers_still = zoom_fingers_still(sequence, config.sample_rate_hz)
                        aperture_zoom = None
                        if (not startup_window and label == Gesture.BACKGROUND
                                and gate.aperture_zoom_expected(frame.timestamp_ms) is not None):
                            aperture_zoom = zoom_aperture_gesture(sequence, config.sample_rate_hz)
                        show_background = startup_rejected or (
                            not zoom_motion if label in ZOOM_GESTURES else
                            (stationary_wrist and not (throw_motion_supported or horizontal_flick or vertical_flick))
                            or gate.rejects_up_motion(label, upward_motion or vertical_flick)
                        )
                        decision = Gesture.BACKGROUND if show_background else label
                        prediction = {
                            "label": label.name,
                            "confidence": float(confidence),
                            "decision": decision.name,
                            "startup_window": startup_window,
                            "stationary_wrist": stationary_wrist,
                            "rightward_motion": rightward_motion,
                            "upward_motion": upward_motion,
                            "strong_upward_motion": strong_upward_motion,
                            "zoom_motion": zoom_motion,
                            "steady_finger_spread": steady_finger_spread,
                            "recent_gesture_motion": recent_gesture_motion,
                            "clear_horizontal_motion": clear_horizontal_motion,
                            "throw_motion_supported": throw_motion_supported,
                            "horizontal_flick": horizontal_flick,
                            "vertical_flick": vertical_flick,
                            "zoom_fingers_still": fingers_still,
                        }
                        if aperture_zoom is not None:
                            prediction["aperture_zoom"] = aperture_zoom.name

                        if control_enabled or event_log is not None or config.zoom_rearm_hold_ms is not None:
                            confirmed = gate.update(
                                label, confidence, frame.timestamp_ms,
                                stationary_wrist=stationary_wrist, rightward_motion=rightward_motion,
                                upward_motion=upward_motion,
                                strong_upward_motion=strong_upward_motion,
                                zoom_motion=zoom_motion,
                                steady_finger_spread=steady_finger_spread,
                                recent_gesture_motion=recent_gesture_motion,
                                zoom_fingers_still=fingers_still,
                                aperture_zoom=aperture_zoom,
                                clear_horizontal_motion=clear_horizontal_motion,
                                throw_motion_supported=throw_motion_supported,
                                horizontal_flick=horizontal_flick,
                                vertical_flick=vertical_flick,
                                down_return=down_return,
                                startup_window=startup_window,
                            )
                        prediction["zoom_reverse_needs_hold"] = gate.zoom_reverse_needs_hold(label)
                        preview_label = label
                        if confirmed is not None:
                            if gate.confirmed_from_aperture:
                                preview_label = confirmed
                                prediction["decision"] = confirmed.name
                                confirmation_source = "aperture"
                            else:
                                confirmation_confidence = float(confidence)
                        if startup_rejected:
                            display_prediction = "Collecting samples..."
                        elif config.zoom_rearm_hold_ms is not None and preview_label in ZOOM_GESTURES:
                            if confirmed == preview_label:
                                display_prediction = display_names[preview_label]
                            elif prediction["zoom_reverse_needs_hold"]:
                                display_prediction = "Volume: hold fingers steady"
                            else:
                                display_prediction = "Volume: waiting for confirmation"
                        elif show_background:
                            display_prediction = "Non-gesture"
                        else:
                            display_label = display_names.get(label, label.name)
                            display_prediction = f"{display_label} {confidence:.1%}"
                    elif confirmed is not None:
                        display_prediction = display_names[confirmed]
                    elif vector is None or buffer.size < min_samples:
                        gate.update(None, 0.0, frame.timestamp_ms)
                        display_prediction = "Collecting samples..."

                    if confirmed is not None:
                        if not control_enabled:
                            last_confirmed = display_names.get(confirmed, confirmed.name)
                            confirmed_count += 1
                        gesture_confirmations += 1
                        if event_log is not None:
                            event_log.write(
                                "gesture_confirmed",
                                timestamp_ms=frame.timestamp_ms,
                                gesture=confirmed.name,
                                confidence=confirmation_confidence,
                                source=confirmation_source,
                                horizontal_after_up=gate.confirmed_horizontal_after_up,
                                control_enabled=control_enabled,
                                action_dispatched=False,
                            )
                        if control_enabled and not stop_requested.is_set() and toggle_requests.empty():
                            dispatch_started_ns = monotonic_ns()
                            try:
                                action = send_gesture_action(confirmed, config.scroll_steps)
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
                    if finger_stream is not None:
                        result = "Last" if control_enabled else "Seen"
                        footer = f"Control {control_status} | Open or pinch | {result}: {last_confirmed}"
                    elif display_prediction is not None:
                        footer = (
                            f"Control {control_status} | Now: {display_prediction} | "
                            f"Last confirmed: {last_confirmed} ({confirmed_count})"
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
                        finger_motion=finger_motion.name if finger_motion is not None else None,
                        down_flick=down_motion,
                        strong_down_flick=strong_down_flick,
                        down_return=down_return,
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
        "last_sequence_shape": [config.sequence_length, 44] if buffer.size >= min_samples else None,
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
