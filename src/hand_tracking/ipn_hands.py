"""Prepare official IPN HandS landmarks for the application gesture classes."""

from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .features import FEATURE_VERSION, SequenceBuffer, extract_features
from .ipn_sources import checksum, source_archive, verify_mediapipe_hands, verify_sources
from .labels import Gesture

PROTOCOL_VERSION = "ipn_hands_actions_causal_v1"
ZOOM_PROTOCOL_VERSION = "ipn_hands_zoom_actions_causal_v1"
STREAM_PROTOCOL_VERSION = "ipn_hands_zoom_stream_training_v1"
CONTINUOUS_PROTOCOL_VERSION = "ipn_hands_zoom_continuous_training_v1"
SOURCE_FPS = 30
DIRECTION_IDS = {5, 6, 7, 8}
ZOOM_LABELS = {12: Gesture.ZOOM_IN, 13: Gesture.ZOOM_OUT}
_IPN_CLASS_CODES = (
    "NOG", "P1F", "P2F", "C1F", "C2F", "TUP", "TDN", "TLT",
    "TRT", "OP2", "2C1", "2C2", "ZIN", "ZOT", "GRB",
)
EXPECTED_CODES = list(_IPN_CLASS_CODES)
LANDMARK_ARCHIVES = {
    "ground_truth": ("IPN_HandS_landmarks_GT.zip", "landmarks_gt"),
    "mediapipe_hands": ("IPN_HandS_landmarks_MPHands.zip", "landmarks_mp_hands"),
}


def subject_id(video: str) -> str:
    parts = video.split("_")
    if len(parts) != 4 or parts[2] not in ("R", "L") or not parts[3].startswith("#"):
        raise ValueError(f"Invalid IPN HandS video ID: {video}")
    return "_".join(parts[:2])


def subject_splits(train, test, *, validation_subjects=7, seed=42) -> dict:
    if len(set(train + test)) != len(train + test):
        raise ValueError("Duplicate video in official split lists.")
    train_people = sorted({subject_id(video) for video in train})
    test_people = {subject_id(video) for video in test}
    if set(train_people) & test_people:
        raise ValueError("Official train/test subject overlap.")
    if not 0 < validation_subjects < len(train_people):
        raise ValueError("Validation subject count must leave nonempty training subjects.")
    random.Random(seed).shuffle(train_people)
    validation = set(train_people[:validation_subjects])
    return {
        **{video: "validation" if subject_id(video) in validation else "train" for video in train},
        **{video: "test" for video in test},
    }


def preparation_protocol(config) -> str:
    if config.ipn_continuous_training:
        return CONTINUOUS_PROTOCOL_VERSION
    if config.ipn_stream_training:
        return STREAM_PROTOCOL_VERSION
    return ZOOM_PROTOCOL_VERSION if config.includes_zoom else PROTOCOL_VERSION


def action_label(source_id: int, *, mirror: bool, include_zoom: bool = False) -> Gesture:
    if not 0 <= source_id < len(EXPECTED_CODES):
        raise ValueError("Unknown IPN HandS class ID.")
    if include_zoom and source_id in ZOOM_LABELS:
        return ZOOM_LABELS[source_id]
    horizontal = {7: Gesture.SWIPE_LEFT, 8: Gesture.SWIPE_RIGHT}
    if not mirror:
        horizontal = {7: Gesture.SWIPE_RIGHT, 8: Gesture.SWIPE_LEFT}
    return {5: Gesture.SWIPE_UP, 6: Gesture.SWIPE_DOWN, **horizontal}.get(
        source_id, Gesture.BACKGROUND
    )


def ipn_display_names(*, mirror: bool, include_zoom: bool = False) -> dict[Gesture, str]:
    """Name the active application outputs using the source annotations."""
    source_names = {5: "Throw up", 6: "Throw down", 7: "Throw left", 8: "Throw right"}
    if include_zoom:
        source_names.update({12: "Zoom in", 13: "Zoom out"})
    names = {Gesture.BACKGROUND: f"{EXPECTED_CODES[0]} - Non-gesture / other"}
    names.update({
        action_label(source_id, mirror=mirror, include_zoom=include_zoom): f"{EXPECTED_CODES[source_id]} - {name}"
        for source_id, name in source_names.items()
    })
    return names


def landmark_member(landmark_source: str, video: str) -> tuple[str, str]:
    """Return the source ZIP and per-video member for a validated source ID."""
    if landmark_source not in LANDMARK_ARCHIVES:
        raise ValueError("Unknown IPN HandS landmark source.")
    subject_id(video)
    archive_name, directory = LANDMARK_ARCHIVES[landmark_source]
    return archive_name, f"{directory}/{video}.json"


def _select_hand(frame: dict, handedness: str) -> tuple[np.ndarray | None, str]:
    if not isinstance(frame, dict) or not isinstance(frame.get("hand_landmarks"), list):
        return None, "invalid"
    matches = [hand for hand in frame["hand_landmarks"]
               if isinstance(hand, dict) and hand.get("handedness") == handedness]
    if not matches:
        return None, "missing"
    if len(matches) != 1:
        return None, "ambiguous"
    landmarks = matches[0].get("landmarks")
    if not isinstance(landmarks, dict):
        return None, "invalid"
    try:
        points = np.asarray([landmarks[str(index)][:2] for index in range(21)], dtype=np.float64)
    except (KeyError, TypeError, ValueError, IndexError):
        return None, "invalid"
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None, "invalid"
    return points, "ok"


def frame_features(frame: dict, handedness: str, *, mirror: bool):
    points, _ = _select_hand(frame, handedness)
    if points is None:
        return None
    if mirror:
        points[:, 0] = 1.0 - points[:, 0]
    try:
        return extract_features(points, (640, 480))
    except ValueError:
        return None


def sample_window(features: np.ndarray, *, end_frame: int, config):
    end_ms = (end_frame - 1) * 1000 / SOURCE_FPS
    times = end_ms - np.arange(config.sequence_length - 1, -1, -1) * 1000 / config.sample_rate_hz
    if times[0] < -1e-6 or end_frame > len(features):
        return None
    first = max(0, math.floor(times[0] * SOURCE_FPS / 1000))
    last = end_frame - 1
    observed = np.flatnonzero(np.isfinite(features[first:last + 1]).all(axis=1)) + first
    if len(observed) < 2:
        return None
    source_times = observed * 1000 / SOURCE_FPS
    if source_times[0] > times[0] + 1e-6 or source_times[-1] < times[-1] - 1e-6:
        return None
    if np.any(np.diff(source_times) > 100 + 1e-6):
        return None
    return np.column_stack([
        np.interp(times, source_times, features[observed, dimension])
        for dimension in range(config.feature_dim)
    ]).astype(np.float32)


def _parse_timeline(text: str, *, frame_count: int, class_count: int,
                    video: str | None = None) -> list[tuple[int, int, int]]:
    segments = []
    next_frame = 1
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            source, start, end = (int(value.strip()) for value in line.split(","))
        except (ValueError, TypeError) as error:
            if video is not None:
                raise
            raise ValueError(f"Malformed timeline row {line_number}.") from error
        if source not in range(class_count) or start != next_frame or end < start:
            if video is None:
                raise ValueError(f"Timeline is not contiguous at row {line_number}.")
            raise ValueError(f"Invalid or overlapping IPN HandS timeline in {video}.")
        segments.append((source, start, end))
        next_frame = end + 1
    if next_frame != frame_count + 1:
        if video is None:
            raise ValueError("Timeline must be contiguous and cover every frame.")
        raise ValueError(f"Frame count differs from the refined timeline in {video}.")
    return segments


def _segments(archive, video, frame_count):
    video_name = str(video)
    text = archive.read(f"temporal_annotations/{video_name}.txt").decode("utf-8-sig")
    return _parse_timeline(text, frame_count=frame_count, class_count=len(_IPN_CLASS_CODES),
                           video=video_name)


def action_endpoints(start: int, end: int, *, streaming: bool) -> list[int]:
    """Sample the latter half every 100 ms, anchored at the annotated end."""
    if not streaming:
        return [end]
    midpoint = start + (end - start) // 2
    return list(reversed(range(end, midpoint - 1, -SOURCE_FPS // 10)))


def stream_windows(frames, video, frame_count, config):
    """Yield full training windows and tracking breaks at their observed source frame."""
    for endpoint, sequence, _ in stream_window_samples(frames, video, frame_count, config):
        yield endpoint, sequence


def stream_window_samples(frames, video, frame_count, config, *, min_samples=None):
    """Yield source-frame windows with the number of observed grid samples."""
    active_hand = "Right" if video.split("_")[2] == "R" else "Left"
    buffer = SequenceBuffer(
        config.sequence_length, config.sample_rate_hz,
        valid_frame_gap_grace_ms=config.valid_frame_gap_grace_ms,
        min_samples=min_samples,
    )
    reset_recorded = False
    for endpoint in range(1, frame_count + 1):
        frame = frames[f"{video}_{endpoint:06d}.jpg"]
        timestamp_ms = (endpoint - 1) * 1000.0 / SOURCE_FPS
        vector = frame_features(frame, active_hand, mirror=config.mirror)
        if config.bridge_tracking_gap and vector is None and frame.get("hand_landmarks") == []:
            buffer.bridge_missing(timestamp_ms)
            sequence = None
        else:
            sequence = buffer.push(timestamp_ms, vector)
        if sequence is not None:
            yield endpoint, sequence, buffer.size
            reset_recorded = False
        elif (vector is None or buffer.size < buffer.min_samples) and not reset_recorded:
            yield endpoint, None, buffer.size
            reset_recorded = True


def continuous_training_windows(windows, segments, target_ids, window_frames):
    """Keep old motion in context and teach the label at the window's latest observation."""
    ready = {endpoint: sequence for endpoint, sequence in windows if sequence is not None}
    endpoints = sorted(ready)
    previous_source = None
    for source, start, end in segments:
        is_action = source in target_ids
        first = start + (end - start) // 2 if is_action else start
        available = endpoints[bisect_left(endpoints, first):bisect_right(endpoints, end)]
        stride = SOURCE_FPS // 10 if is_action else window_frames
        selected = []
        next_endpoint = end
        for endpoint in reversed(available):
            if endpoint <= next_endpoint:
                selected.append(endpoint)
                next_endpoint = endpoint - stride
        # Include one example with the previous action still visible in a background window.
        if not is_action and previous_source in target_ids:
            after_action = bisect_left(available, start + math.ceil(0.150 * SOURCE_FPS))
            if after_action < len(available) and available[after_action] < start + window_frames - 1:
                boundary = available[after_action]
                if not selected or selected[-1] - boundary >= stride // 2:
                    selected.append(boundary)
        for endpoint in sorted(selected):
            yield source, start, end, endpoint, ready[endpoint]
        previous_source = source


def annotated_windows(frames, video, timeline, segments, target_ids, window_frames, split, config, excluded):
    features = np.full((len(timeline), config.feature_dim), np.nan, dtype=np.float32)
    active_hand = "Right" if video.split("_")[2] == "R" else "Left"
    for index in range(len(timeline)):
        vector = frame_features(frames[f"{video}_{index + 1:06d}.jpg"], active_hand, mirror=config.mirror)
        if vector is not None:
            features[index] = vector
    for source, start, end in segments:
        if source in target_ids:
            endpoints = action_endpoints(start, end, streaming=config.ipn_stream_training and split == "train")
        else:
            endpoints = [*range(start + window_frames - 1, end, window_frames), end]
        for endpoint in endpoints:
            start_index = max(0, endpoint - window_frames)
            other_targets = set(timeline[start_index:endpoint]) & target_ids
            if other_targets - {source}:
                excluded[f"{split}:other_direction"] += 1
                continue
            sequence = sample_window(features, end_frame=endpoint, config=config)
            if sequence is None:
                excluded[f"{split}:missing_hand_or_short_context"] += 1
                continue
            yield source, start, end, endpoint, sequence


def prepare_dataset(config, *, validation_subjects=7, seed=42) -> dict:
    if config.dataset_source != "ipn_hands":
        raise ValueError("ipn-prepare requires the IPN HandS configuration.")
    if config.processed_dir.exists():
        raise ValueError("Prepared dataset already exists. Use a new processed_dir for a new protocol.")
    provenance = verify_sources(config.raw_dir)
    if config.landmark_source == "mediapipe_hands":
        provenance["selected_landmarks"] = verify_mediapipe_hands(config.raw_dir)
    landmark_archive_name, _ = LANDMARK_ARCHIVES[config.landmark_source]
    annotation_path = source_archive(config.raw_dir, "IPN_HandS_annotations.zip")
    landmark_path = source_archive(config.raw_dir, landmark_archive_name)
    target_ids = DIRECTION_IDS | ZOOM_LABELS.keys() if config.includes_zoom else DIRECTION_IDS
    class_names = config.class_names
    window_frames = math.ceil((config.sequence_length - 1) * SOURCE_FPS / config.sample_rate_hz) + 1
    with ZipFile(annotation_path) as annotations, ZipFile(landmark_path) as landmarks:
        classes = list(csv.DictReader(io.StringIO(annotations.read("classes.txt").decode())))
        if ([row["code"] for row in classes] != EXPECTED_CODES
                or [int(row["id"]) for row in classes] != list(range(15))):
            raise ValueError("Official IPN HandS classes differ from the pinned taxonomy.")
        train = annotations.read("splits/train_list.txt").decode().splitlines()
        test = annotations.read("splits/test_list.txt").decode().splitlines()
        assignments = subject_splits(train, test, validation_subjects=validation_subjects, seed=seed)
        counts = {row["video"]: int(row["frames_ipnhands"]) for row in csv.DictReader(
            io.StringIO(annotations.read("frame_counts.csv").decode())
        )}
        if set(counts) != set(assignments):
            raise ValueError("Official video lists and frame-count metadata differ.")

        config.processed_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ipn-prepare-", dir=config.processed_dir.parent) as folder:
            temporary = Path(folder)
            arrays = {split: [] for split in ("train", "validation", "test")}
            labels = {split: [] for split in arrays}
            rows = []
            source_counts, excluded = Counter(), Counter()
            continuous_contexts = Counter()
            total_frames = 0
            for position, video in enumerate(sorted(assignments), 1):
                _, landmark_path = landmark_member(config.landmark_source, video)
                frames = json.loads(landmarks.read(landmark_path))
                frame_count = counts[video]
                if len(frames) != frame_count:
                    raise ValueError(f"Landmark frame count differs for {video}.")
                segments = _segments(annotations, video, frame_count)
                total_frames += frame_count
                timeline = np.zeros(frame_count, dtype=np.int64)
                for source, start, end in segments:
                    timeline[start - 1:end] = source
                    source_counts[str(source)] += 1
                split = assignments[video]
                continuous = config.ipn_continuous_training and split == "train"
                if continuous:
                    samples = continuous_training_windows(
                        stream_windows(frames, video, frame_count, config), segments, target_ids, window_frames,
                    )
                else:
                    samples = annotated_windows(
                        frames, video, timeline, segments, target_ids, window_frames, split, config, excluded,
                    )
                for source, start, end, endpoint, sequence in samples:
                    label = action_label(source, mirror=config.mirror, include_zoom=config.includes_zoom)
                    if continuous:
                        history = timeline[max(0, endpoint - window_frames):endpoint]
                        prior_actions = (set(history) & target_ids) - {source}
                        if prior_actions:
                            context = "background_after_action" if label == Gesture.BACKGROUND else "mixed_actions"
                            continuous_contexts[context] += 1
                    index = len(arrays[split])
                    arrays[split].append(sequence)
                    labels[split].append(int(label))
                    rows.append({
                        "clip_id": f"ipn-{video}-{endpoint:06d}",
                        "session_id": video, "subject_id": subject_id(video), "split": split,
                        "label_id": int(label), "label": label.name,
                        "source_label_id": source, "source_code": EXPECTED_CODES[source],
                        "segment_start_frame": start, "segment_end_frame": end,
                        "window_end_frame": endpoint, "array_index": index,
                        "raw_path": str(landmark_path),
                        "processed_path": f"{split}.npz",
                    })
                del frames
                if position % 20 == 0:
                    print(f"IPN HandS prepared {position}/{len(assignments)} videos", flush=True)
            summary = {
                "protocol": preparation_protocol(config), "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "landmark_source": config.landmark_source,
                "archives": provenance, "source_segments_by_id": dict(source_counts),
                "source_frames": total_frames, "videos": len(assignments),
                "split_seed": seed, "video_splits": assignments,
                "excluded_candidates": dict(excluded),
                "feature_contract": {"feature_version": FEATURE_VERSION,
                    "sequence_length": config.sequence_length, "sample_rate_hz": config.sample_rate_hz,
                    "feature_dim": config.feature_dim, "mirror": config.mirror,
                    "landmark_source": config.landmark_source,
                    "class_names": list(class_names)},
                "splits": {},
            }
            if config.ipn_continuous_training:
                summary["training_window_contexts"] = dict(continuous_contexts)
            for split in arrays:
                targets = np.asarray(labels[split], dtype=np.int64)
                if set(targets.tolist()) != set(range(config.num_classes)):
                    raise ValueError(f"Split {split} does not contain all {config.num_classes} target classes.")
                np.savez_compressed(temporary / f"{split}.npz", features=np.stack(arrays[split]), labels=targets)
                summary["splits"][split] = {
                    "samples": len(targets),
                    "counts": {name: int((targets == index).sum()) for index, name in enumerate(class_names)},
                    "subjects": sorted({row["subject_id"] for row in rows if row["split"] == split}),
                    "artifact_sha256": checksum(temporary / f"{split}.npz"),
                }
            manifest = {"schema_version": 1, **summary, "rows": rows}
            (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            temporary.rename(config.processed_dir)
    return summary


def read_manifest(config) -> dict:
    path = config.processed_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != preparation_protocol(config):
        raise ValueError("Unknown IPN HandS preparation protocol.")
    expected = {"feature_version": FEATURE_VERSION, "sequence_length": config.sequence_length,
                "sample_rate_hz": config.sample_rate_hz, "feature_dim": config.feature_dim,
                "mirror": config.mirror, "landmark_source": config.landmark_source,
                "class_names": list(config.class_names)}
    actual_contract = dict(manifest["feature_contract"])
    actual_contract.setdefault("landmark_source", "ground_truth")
    if actual_contract != expected:
        raise ValueError("IPN HandS preprocessing differs from the current configuration.")
    seen = {}
    for video, split in manifest["video_splits"].items():
        subject = subject_id(video)
        if split not in ("train", "validation", "test"):
            raise ValueError("Invalid split in IPN manifest.")
        if seen.setdefault(subject, split) != split:
            raise ValueError("IPN subject occurs in multiple splits.")
    identifiers = set()
    for row in manifest["rows"]:
        if (row["clip_id"] in identifiers
                or row["subject_id"] != subject_id(row["session_id"])
                or row["split"] != manifest["video_splits"].get(row["session_id"])
                or not 0 <= row["label_id"] < config.num_classes
                or row["label"] != config.class_names[row["label_id"]]
                or row["label_id"] != int(action_label(row["source_label_id"], mirror=config.mirror,
                                                       include_zoom=config.includes_zoom))):
            raise ValueError("Invalid IPN manifest record or subject leakage.")
        identifiers.add(row["clip_id"])
    return manifest


def load_ipn_split(config, split):
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown dataset split.")
    manifest = read_manifest(config)
    path = config.processed_dir / f"{split}.npz"
    if checksum(path) != manifest["splits"][split]["artifact_sha256"]:
        raise ValueError(f"IPN artifact checksum mismatch for {split}.")
    with np.load(path, allow_pickle=False) as archive:
        features = archive["features"]
        labels = archive["labels"]
    rows = [row for row in manifest["rows"] if row["split"] == split]
    if (features.dtype != np.float32 or labels.dtype != np.int64
            or features.shape != (len(rows), config.sequence_length, config.feature_dim)
            or not np.isfinite(features).all()
            or labels.tolist() != [row["label_id"] for row in rows]
            or [row["array_index"] for row in rows] != list(range(len(rows)))):
        raise ValueError(f"IPN arrays and manifest are inconsistent for {split}.")
    return features, labels, rows
