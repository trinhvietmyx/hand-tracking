"""Validation-only replay of the causal webcam buffer and gesture gate."""

from dataclasses import replace
import csv
import json
from math import isfinite
from statistics import fmean, stdev
from typing import Iterable

import numpy as np
import torch
from zipfile import ZipFile

from .control import GestureGate
from .dataset import load_split
from .down_flick import DownFlickStream
from .features import _prediction_motion, pinch_complete, wrist_is_stationary, zoom_aperture_gesture
from .finger_volume import FingerVolumeStream
from .ipn_hands import SOURCE_FPS, _segments, action_label, frame_features, read_manifest, stream_window_samples
from .ipn_sources import checksum, source_archive, verify_mediapipe_hands, verify_sources
from .labels import CLASS_NAMES, Gesture
from .model import load_gesture_model
from .right_recovery import RightRecovery
from .sequence_motion import SequenceMotion


DEFAULT_THRESHOLDS = (0.80, 0.85, 0.90, 0.95, 0.98)
EVENT_MATCH_GRACE_MS = 500.0


def _percentiles(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    return {
        "count": len(values),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def always_background_metrics(targets: Iterable[int], *, class_names=CLASS_NAMES) -> dict:
    """Score the trivial BACKGROUND-only classifier on the same validation rows."""
    targets = np.asarray(list(targets), dtype=np.int64)
    class_count = len(class_names)
    if (targets.ndim != 1 or not len(targets)
            or np.any(targets < 0) or np.any(targets >= class_count)):
        raise ValueError("targets must be a non-empty vector of valid class IDs")
    support = np.bincount(targets, minlength=class_count)
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    confusion[:, 0] = support
    precision = np.divide(
        confusion.diagonal(), confusion.sum(axis=0),
        out=np.zeros(class_count, dtype=np.float64), where=confusion.sum(axis=0) > 0,
    )
    recall = np.divide(
        confusion.diagonal(), support,
        out=np.zeros(class_count, dtype=np.float64), where=support > 0,
    )
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(class_count, dtype=np.float64), where=(precision + recall) > 0,
    )
    return {
        "classifier": "always_BACKGROUND",
        "samples": int(len(targets)),
        "support": {name: int(support[index]) for index, name in enumerate(class_names)},
        "accuracy": float(confusion.trace() / len(targets)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": confusion.tolist(),
    }


def score_events(events: Iterable[dict], confirmations: Iterable[dict],
                 background_duration_ms_by_video: dict[str, float], *,
                 match_grace_ms: float = EVENT_MATCH_GRACE_MS, class_names=CLASS_NAMES) -> dict:
    """Match gate confirmations to annotated gestures and summarize errors.

    A direction is a detected event when a matching confirmation falls from
    the annotated onset through 500 ms after its annotated end. One confirmation
    can match only one event. Further matching confirmations are duplicates.
    """
    if not isfinite(match_grace_ms) or match_grace_ms < 0:
        raise ValueError("match_grace_ms must be finite and non-negative")
    action_names = tuple(name for name in class_names if name != "BACKGROUND")
    events = list(events)
    confirmations = sorted(confirmations, key=lambda row: (row["video_id"], row["timestamp_ms"]))
    by_video = {}
    for event in events:
        if event["label"] not in action_names:
            raise ValueError(f"Not an action label: {event['label']}")
        if event["end_ms"] < event["start_ms"]:
            raise ValueError("Event end must not precede its start")
        by_video.setdefault(event["video_id"], []).append(event)

    matched_at = {}
    latencies = []
    delays_after_end = []
    early_count = 0
    wrong_direction = 0
    duplicates = 0
    background_false = 0
    for confirmation in confirmations:
        timestamp = float(confirmation["timestamp_ms"])
        gesture = confirmation["gesture"]
        if gesture not in action_names:
            raise ValueError(f"Not an action confirmation: {gesture}")
        candidates = [
            event for event in by_video.get(confirmation["video_id"], ())
            if event["subject_id"] == confirmation["subject_id"]
            and event["start_ms"] <= timestamp <= event["end_ms"] + match_grace_ms
        ]
        current = [event for event in candidates if timestamp <= event["end_ms"]]
        exact = [event for event in candidates if event["label"] == gesture]
        unmatched_exact = [event for event in exact if event["event_id"] not in matched_at]

        if unmatched_exact:
            event = min(unmatched_exact, key=lambda item: (
                0 if item in current else 1,
                max(0.0, item["start_ms"] - timestamp),
                abs(timestamp - item["end_ms"]),
            ))
            matched_at[event["event_id"]] = timestamp
            latency = timestamp - float(event["end_ms"])
            latencies.append(latency)
            delays_after_end.append(max(0.0, latency))
            early_count += int(latency < 0)
        elif any(event["label"] == gesture for event in current):
            duplicates += 1
        elif current:
            wrong_direction += 1
        elif exact:
            duplicates += 1
        elif confirmation.get("actual_label", "BACKGROUND") in action_names:
            wrong_direction += 1
        else:
            background_false += 1

    detected = len(matched_at)
    per_gesture = {}
    for label in action_names:
        label_events = [event for event in events if event["label"] == label]
        count = len(label_events)
        label_detected = sum(event["event_id"] in matched_at for event in label_events)
        per_gesture[label] = {
            "events": count,
            "detected": label_detected,
            "missed": count - label_detected,
            "recall": label_detected / count if count else None,
        }
    recalls = [row["recall"] for row in per_gesture.values() if row["recall"] is not None]
    background_ms = float(sum(background_duration_ms_by_video.values()))
    background_minutes = background_ms / 60_000
    transitions = [event for event in events if "previous_adjacent_event_id" in event]
    both_detected = sum(matched_at.get(event["previous_adjacent_event_id"], float("inf"))
                        < matched_at.get(event["event_id"], float("-inf")) for event in transitions)
    return {
        "gesture_events": len(events),
        "detected_events": detected,
        "missed_events": len(events) - detected,
        "event_recall": detected / len(events) if events else None,
        "event_macro_recall": fmean(recalls) if recalls else None,
        "per_gesture": per_gesture,
        "adjacent_distinct_gestures": {
            "pairs": len(transitions),
            "second_detected": sum(event["event_id"] in matched_at for event in transitions),
            "both_detected_in_order": both_detected,
        },
        "confirmation_count": len(confirmations),
        "wrong_direction_confirmations": wrong_direction,
        "duplicate_confirmations": duplicates,
        "background_false_activations": background_false,
        "background_duration_minutes": background_minutes,
        "false_activations_per_background_minute": (
            background_false / background_minutes if background_minutes > 0 else None
        ),
        "early_confirmations": early_count,
        "signed_latency_ms": _percentiles(latencies),
        "delay_after_event_end_ms": _percentiles(delays_after_end),
    }


def select_threshold(rows: list[dict]) -> dict:
    """Select within subject-level one-SE, then minimize background activations."""
    prepared = []
    for row in rows:
        subject_scores = [float(value) for value in row["subject_macro_recall"]]
        if not subject_scores or any(not isfinite(value) for value in subject_scores):
            raise ValueError("Each threshold needs finite subject macro-recall values")
        mean = fmean(subject_scores)
        standard_error = stdev(subject_scores) / len(subject_scores) ** 0.5 if len(subject_scores) > 1 else 0.0
        false_rate = row["false_activations_per_background_minute"]
        if false_rate is None or not isfinite(float(false_rate)) or false_rate < 0:
            raise ValueError("Each threshold needs a finite false activation rate")
        prepared.append({**row, "mean_subject_macro_recall": mean,
                         "subject_standard_error": standard_error})
    if not prepared:
        raise ValueError("At least one threshold result is required")
    best_mean = max(row["mean_subject_macro_recall"] for row in prepared)
    best = max(prepared, key=lambda row: row["mean_subject_macro_recall"])
    cutoff = best_mean - best["subject_standard_error"]
    for row in prepared:
        row["eligible_one_se"] = row["mean_subject_macro_recall"] >= cutoff
    eligible = [row for row in prepared if row["eligible_one_se"]]
    selected = min(eligible, key=lambda row: (
        row["false_activations_per_background_minute"],
        -row["mean_subject_macro_recall"],
        row["threshold"],
    ))
    return {"threshold": selected["threshold"],
            "selected_threshold": selected["threshold"],
            "one_se_cutoff": cutoff,
            "eligible_one_se": selected["eligible_one_se"],
            "results": prepared}


def replay_gate_stream(stream: Iterable[dict], config) -> list[dict]:
    """Apply the live GestureGate to ordered reset/prediction steps."""
    gate = GestureGate(config)
    confirmations = []
    for step in stream:
        timestamp_ms = step["timestamp_ms"]
        if "no_hand" in step:
            gate.observe_hand_presence(timestamp_ms, no_hand=step["no_hand"])
            continue
        finger_motion = step.get("finger_motion")
        if finger_motion is not None or step.get("down_flick") or step.get("sequence_motion"):
            confirmed = None
            source = "finger_motion"
            if finger_motion is not None:
                confirmed = gate.confirm_finger_volume(Gesture[finger_motion], timestamp_ms)
            if confirmed is None and step.get("sequence_motion"):
                confirmed = gate.confirm_sequence_motion(
                    Gesture[step["sequence_motion"]], timestamp_ms, startup=step["sequence_startup"])
                source = "sequence_motion"
            if confirmed is None and step.get("down_flick"):
                prediction = None
                if "prediction" in step:
                    prediction = Gesture[step["prediction"]], float(step["confidence"])
                confirmed = gate.confirm_down_flick(timestamp_ms, prediction, strong=step.get("strong_down_flick", False))
                source = "down_flick"
            if confirmed is not None:
                confirmations.append({
                    "timestamp_ms": timestamp_ms,
                    "gesture": confirmed.name,
                    "confidence": None,
                    "source": source,
                    "horizontal_after_up": False,
                    "actual_label": step.get("actual_label", "BACKGROUND"),
                })
                continue
        if step.get("reset") or step.get("finger_check_only"):
            gate.update(None, 0.0, timestamp_ms)
            continue
        if "prediction" not in step:
            continue
        aperture_zoom = step.get("aperture_zoom")
        stroke = step.get("horizontal_stroke")
        confirmed = gate.update(
            Gesture[step["prediction"]], float(step["confidence"]), timestamp_ms,
            stationary_wrist=step.get("stationary_wrist", False),
            rightward_motion=step.get("rightward_motion", False),
            upward_motion=step.get("upward_motion", False),
            strong_upward_motion=step.get("strong_upward_motion", False),
            zoom_motion=step.get("zoom_motion", False),
            steady_finger_spread=step.get("steady_finger_spread", False),
            recent_gesture_motion=step.get("recent_gesture_motion", False),
            zoom_fingers_still=step.get("zoom_fingers_still"),
            aperture_zoom=Gesture[aperture_zoom] if aperture_zoom is not None else None,
            clear_horizontal_motion=step.get("clear_horizontal_motion", False),
            throw_motion_supported=step.get("throw_motion_supported", False),
            startup_window=step.get("startup_window", False),
            horizontal_flick=step.get("horizontal_flick", False),
            horizontal_stroke=Gesture(stroke) if stroke is not None else None,
            horizontal_hand_still=step.get("horizontal_hand_still"),
            compact_horizontal_turn=step.get("compact_horizontal_turn", False),
            right_recovery_started_ms=step.get("right_recovery_started_ms"),
            pinch_complete=step.get("pinch_complete", True),
            vertical_flick=step.get("vertical_flick", False),
            down_return=step.get("down_return", False),
            strong_down_flick=step.get("strong_down_flick", False),
        )
        if confirmed is not None:
            confirmations.append({
                "timestamp_ms": timestamp_ms,
                "gesture": confirmed.name,
                "confidence": float(step["confidence"]) if step["prediction"] == confirmed.name else None,
                "source": ("right_tracking_recovery" if gate.confirmed_from_right_recovery else
                           "horizontal_stroke" if gate.confirmed_from_stroke else
                           "aperture" if gate.confirmed_from_aperture else "model"),
                "horizontal_after_up": gate.confirmed_horizontal_after_up,
                "actual_label": step.get("actual_label", "BACKGROUND"),
            })
    return confirmations


def _add_landmark_motion(stream, frames, video, timeline, config):
    finger_stream = FingerVolumeStream() if config.finger_volume_stream else None
    down_stream = DownFlickStream() if config.throw_motion_assist else None
    right_recovery = RightRecovery() if down_stream is not None else None
    short_stream = SequenceMotion() if getattr(config, "sequence_motion", False) else None
    active_hand = "Right" if video.split("_")[2] == "R" else "Left"
    frame_steps = {step["timestamp_ms"]: step for step in stream if "no_hand" not in step}
    for endpoint, target in enumerate(timeline, start=1):
        timestamp_ms = (endpoint - 1) * 1000.0 / SOURCE_FPS
        frame = frames[f"{video}_{endpoint:06d}.jpg"]
        vector = frame_features(frame, active_hand, mirror=config.mirror)
        step = frame_steps.get(timestamp_ms)
        if right_recovery is not None:
            recovered_at = right_recovery.push(timestamp_ms, vector)
            if recovered_at is not None and step is not None and step.get("prediction") == "SWIPE_RIGHT":
                step["right_recovery_started_ms"] = recovered_at
        gesture = finger_stream.push(timestamp_ms, vector) if finger_stream is not None else None
        down_flick = down_stream is not None and down_stream.push(timestamp_ms, vector)
        if down_stream is not None and down_stream.returning and timestamp_ms in frame_steps:
            frame_steps[timestamp_ms]["down_return"] = True
        if short_stream is not None and vector is None and frame.get("hand_landmarks"):
            short_stream.reset()
        stroke = short_stream.push(timestamp_ms, vector) if short_stream is not None else None
        if gesture is not None or down_flick or stroke is not None:
            step = frame_steps.get(timestamp_ms)
            if step is None:
                step = {"timestamp_ms": timestamp_ms}
                stream.append(step)
            step["actual_label"] = Gesture(int(target)).name
            if gesture is not None:
                step["finger_motion"] = gesture.name
            if stroke is not None:
                step["sequence_motion"] = stroke.name
                step["sequence_startup"] = short_stream.startup
            if down_flick:
                step["down_flick"] = True
                if down_stream.strong:
                    step["strong_down_flick"] = True
    stream.sort(key=lambda step: (step["timestamp_ms"], "no_hand" not in step))


def _run_video(video: str, subject: str, frame_count: int, segments: list[tuple[int, int, int]],
               landmarks: ZipFile, model, config) -> tuple[list[dict], list[dict], float, dict]:
    timeline = np.zeros(frame_count, dtype=np.int64)
    events, background_ms = [], 0.0
    previous_action = None
    for segment_index, (source, start, end) in enumerate(segments):
        gesture = action_label(source, mirror=config.mirror)
        timeline[start - 1:end] = int(gesture)
        if gesture == Gesture.BACKGROUND:
            background_ms += (end - start + 1) * 1000.0 / SOURCE_FPS
            previous_action = None
        else:
            event = {"subject_id": subject, "video_id": video,
                     "event_id": f"{video}:{segment_index}", "label": gesture.name,
                     "start_ms": (start - 1) * 1000.0 / SOURCE_FPS,
                     "end_ms": (end - 1) * 1000.0 / SOURCE_FPS}
            if previous_action is not None and previous_action["label"] != gesture.name:
                event["previous_adjacent_event_id"] = previous_action["event_id"]
            events.append(event)
            previous_action = event

    member = f"landmarks_mp_hands/{video}.json"
    frames = json.loads(landmarks.read(member))
    if len(frames) != frame_count:
        raise ValueError(f"Landmark frame count differs for validation video {video}.")
    sequences, stream = [], []
    min_samples = config.startup_min_samples or config.sequence_length
    for endpoint, sequence, sample_count in stream_window_samples(
        frames, video, frame_count, config, min_samples=min_samples,
    ):
        timestamp_ms = (endpoint - 1) * 1000.0 / SOURCE_FPS
        if sequence is None:
            stream.append({"timestamp_ms": timestamp_ms, "reset": True})
        else:
            stream.append({"timestamp_ms": timestamp_ms,
                           "sequence_index": len(sequences),
                           "startup_window": sample_count < config.sequence_length,
                           "stationary_wrist": wrist_is_stationary(sequence, config.stationary_wrist_threshold),
                           "actual_label": Gesture(int(timeline[endpoint - 1])).name})
            sequences.append(sequence)
    if config.zoom_reacquire_ms is not None:
        no_hand = False
        for endpoint in range(1, frame_count + 1):
            missing = frames[f"{video}_{endpoint:06d}.jpg"].get("hand_landmarks") == []
            if missing != no_hand:
                no_hand = missing
                stream.append({"timestamp_ms": (endpoint - 1) * 1000.0 / SOURCE_FPS, "no_hand": no_hand})
        stream.sort(key=lambda step: (step["timestamp_ms"], "no_hand" not in step))
    labels, confidences = [], []
    if sequences:
        inputs = np.stack(sequences)
        with torch.inference_mode():
            for offset in range(0, len(inputs), 256):
                probabilities = model(torch.from_numpy(inputs[offset:offset + 256])).softmax(dim=1)
                confidence, label_ids = probabilities.max(dim=1)
                labels.extend(label_ids.tolist())
                confidences.extend(confidence.tolist())
    for step in stream:
        if "sequence_index" in step:
            index = step.pop("sequence_index")
            label = Gesture(int(labels[index]))
            step["prediction"] = label.name
            step["confidence"] = float(confidences[index])
            step.update(_prediction_motion(sequences[index], label, config, startup_window=step["startup_window"]))
            if config.zoom_aperture_fallback and label == Gesture.BACKGROUND and not step["startup_window"]:
                aperture_zoom = zoom_aperture_gesture(sequences[index], config.sample_rate_hz)
                if aperture_zoom is not None:
                    step["aperture_zoom"] = aperture_zoom.name
            if label == Gesture.ZOOM_OUT or step.get("aperture_zoom") == "ZOOM_OUT":
                step["pinch_complete"] = pinch_complete(sequences[index])
    if config.finger_volume_stream or config.throw_motion_assist or config.sequence_motion:
        _add_landmark_motion(stream, frames, video, timeline, config)
    return events, stream, background_ms, {
        "frames": frame_count,
        "valid_mp_hands_sequences": len(sequences),
        "direction_events": len(events),
        "background_minutes": background_ms / 60_000,
    }


def replay_validation(config, *, thresholds: tuple[float, ...] | None = None) -> dict:
    """Run causal streaming-window inference/gate replay on validation videos only."""
    if config.dataset_source != "ipn_hands" or config.landmark_source != "mediapipe_hands":
        raise ValueError("Runtime replay requires the IPN HandS MediaPipe Hands candidate config.")
    if thresholds is None:
        thresholds = (config.confidence_threshold,) if config.gesture_gate else DEFAULT_THRESHOLDS
    if not thresholds or any(not 0 < value <= 1 for value in thresholds):
        raise ValueError("Thresholds must be a non-empty sequence in (0, 1].")
    if config.gesture_gate and tuple(thresholds) != (config.confidence_threshold,):
        raise ValueError("Use --global-only to sweep thresholds without per-action rules.")
    manifest = read_manifest(config)
    annotation_path = source_archive(config.raw_dir, "IPN_HandS_annotations.zip")
    landmark_path = source_archive(config.raw_dir, "IPN_HandS_landmarks_MPHands.zip")
    source_provenance = verify_sources(config.raw_dir)
    mp_provenance = verify_mediapipe_hands(config.raw_dir)
    model, epoch = load_gesture_model(config)
    checkpoint_hash = checksum(config.checkpoint_path)
    manifest_hash = checksum(config.processed_dir / "manifest.json")
    _, validation_targets, _ = load_split(config, "validation")
    baseline = always_background_metrics(validation_targets, class_names=config.class_names)

    with ZipFile(annotation_path) as annotations, ZipFile(landmark_path) as landmarks:
        frame_counts = {
            row["video"]: int(row["frames_ipnhands"])
            for row in csv.DictReader(annotations.read("frame_counts.csv").decode().splitlines())
        }
        video_ids = sorted(video for video, split in manifest["video_splits"].items()
                           if split == "validation")
        all_events, streams, background_by_video, video_summaries = [], {}, {}, {}
        subject_by_video = {
            row["session_id"]: row["subject_id"] for row in manifest["rows"]
            if row["split"] == "validation"
        }
        for video in video_ids:
            if video not in frame_counts:
                raise ValueError(f"Missing frame count for validation video {video}.")
            segments = _segments(annotations, video, frame_counts[video])
            events, stream, background_ms, video_summary = _run_video(
                video, subject_by_video[video],
                frame_counts[video], segments, landmarks, model, config,
            )
            all_events.extend(events)
            streams[video] = stream
            background_by_video[video] = background_ms
            video_summaries[video] = {**video_summary, "subject_id": subject_by_video[video]}

    threshold_results = []
    for threshold in thresholds:
        threshold_config = replace(config, confidence_threshold=float(threshold))
        confirmations = []
        for video, stream in streams.items():
            video_confirmations = replay_gate_stream(stream, threshold_config)
            for confirmation in video_confirmations:
                confirmations.append({
                    "subject_id": subject_by_video[video], "video_id": video,
                    **confirmation,
                })
        overall = score_events(all_events, confirmations, background_by_video, class_names=config.class_names)
        subject_metrics = {}
        for subject_id in sorted({event["subject_id"] for event in all_events}):
            subject_events = [event for event in all_events if event["subject_id"] == subject_id]
            subject_confirmations = [row for row in confirmations if row["subject_id"] == subject_id]
            subject_background = {
                video: duration for video, duration in background_by_video.items()
                if subject_by_video[video] == subject_id
            }
            subject_metrics[subject_id] = score_events(
                subject_events, subject_confirmations, subject_background, class_names=config.class_names,
            )
        recalls = [metric["event_macro_recall"] for metric in subject_metrics.values()
                   if metric["event_macro_recall"] is not None]
        threshold_results.append({
            "threshold": float(threshold),
            "subject_macro_recall": recalls,
            "false_activations_per_background_minute": overall[
                "false_activations_per_background_minute"],
            "overall": overall,
            "per_subject": subject_metrics,
        })
    selection = select_threshold(threshold_results)
    return {
        "schema_version": 1,
        "evaluation": "validation_only_causal_gate_replay",
        "independent_real_time_validation": False,
        "test_arrays_loaded": False,
        "test_labels_used_for_metrics_or_selection": False,
        "manifest_loader_validated_metadata_for_all_splits": True,
        "validation_npz_loaded_for_always_background_reference": True,
        "validation_subjects": sorted({row["subject_id"] for row in manifest["rows"]
                                        if row["split"] == "validation"}),
        "validation_videos": video_ids,
        "sequence_length": config.sequence_length,
        "class_names": list(config.class_names),
        "sample_rate_hz": config.sample_rate_hz,
        "checkpoint_epoch": epoch,
        "checkpoint_sha256": checkpoint_hash,
        "validation_manifest_sha256": manifest_hash,
        "window_level_baseline": baseline,
        "source_archives": {**source_provenance,
                            "IPN_HandS_landmarks_MPHands.zip": mp_provenance},
        "runtime_gate": {
            "gesture_gate": getattr(config, "gesture_gate", None),
            "sequence_motion": config.sequence_motion,
            "bridge_tracking_gap": config.bridge_tracking_gap,
            "valid_frame_gap_grace_ms": config.valid_frame_gap_grace_ms,
            "startup_min_samples": config.startup_min_samples,
            "startup_confidence_threshold": config.startup_confidence_threshold,
            "finger_volume_stream": config.finger_volume_stream,
            "stable_ms": config.stable_ms,
            "min_predictions": config.min_predictions,
            "cooldown_ms": config.cooldown_ms,
            "background_ms": config.background_ms,
            "gesture_switch_stable_ms": config.gesture_switch_stable_ms,
            "late_switch_motion_predictions": config.late_switch_motion_predictions,
            "horizontal_after_up_min_displacement": config.horizontal_after_up_min_displacement,
            "stationary_wrist_threshold": config.stationary_wrist_threshold,
            "up_motion_min_displacement": config.up_motion_min_displacement,
            "up_motion_confidence_threshold": config.up_motion_confidence_threshold,
            "right_motion_min_displacement": config.right_motion_min_displacement,
            "throw_motion_assist": config.throw_motion_assist,
            "right_motion_confidence_threshold": config.right_motion_confidence_threshold,
            "right_motion_stable_ms": config.right_motion_stable_ms,
            "zoom_in_motion_confidence_threshold": config.zoom_in_motion_confidence_threshold,
            "zoom_in_recent_motion_confidence_threshold": config.zoom_in_recent_motion_confidence_threshold,
            "zoom_out_recent_motion_confidence_threshold": config.zoom_out_recent_motion_confidence_threshold,
            "zoom_out_rearmed_confidence_threshold": config.zoom_out_rearmed_confidence_threshold,
            "zoom_out_confidence_ema_alpha": config.zoom_out_confidence_ema_alpha,
            "zoom_rearm_hold_ms": config.zoom_rearm_hold_ms,
            "zoom_reacquire_ms": config.zoom_reacquire_ms,
            "zoom_aperture_fallback": config.zoom_aperture_fallback,
            "right_motion_release_ms": config.background_ms if config.right_motion_min_displacement > 0 else None,
            "event_match_grace_ms": EVENT_MATCH_GRACE_MS,
        },
        "video_summaries": video_summaries,
        "selection": selection,
    }
