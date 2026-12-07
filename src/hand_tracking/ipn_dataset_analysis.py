"""Integrity checks and source-level analysis for the released IPN HandS ZIPs."""

from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .ipn_hands import action_label, subject_id
from .ipn_sources import SOURCES, checksum


EXPECTED_CODES = (
    "NOG", "P1F", "P2F", "C1F", "C2F", "TUP", "TDN", "TLT",
    "TRT", "OP2", "2C1", "2C2", "ZIN", "ZOT", "GRB",
)
IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480
MPHANDS_SHA256 = "e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598"
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def parse_segments(text: str, *, frame_count: int) -> list[tuple[int, int, int]]:
    """Parse contiguous, 1-based inclusive segments covering a whole video."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("frame_count must be a positive integer.")
    segments = []
    next_frame = 1
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, start, end = (int(value.strip()) for value in line.split(","))
        except (ValueError, TypeError) as error:
            raise ValueError(f"Malformed timeline row {line_number}.") from error
        if class_id not in range(len(EXPECTED_CODES)) or start != next_frame or end < start:
            raise ValueError(f"Timeline is not contiguous at row {line_number}.")
        segments.append((class_id, start, end))
        next_frame = end + 1
    if not segments or next_frame != frame_count + 1:
        raise ValueError("Timeline must be contiguous and cover every frame.")
    return segments


def application_mapping(*, mirror: bool) -> dict[int, str]:
    """Return the app-label mapping from the same rule used by preprocessing."""
    if type(mirror) is not bool:
        raise ValueError("mirror must be a boolean.")
    return {source_id: action_label(source_id, mirror=mirror).name
            for source_id in range(len(EXPECTED_CODES))}


def coverage_given_gt_percent(*, gt_active_frames: int, matched_frames: int) -> float | None:
    """Recall-like coverage; a frame counts only when both active hands are valid."""
    if (type(gt_active_frames) is not int or gt_active_frames < 0
            or type(matched_frames) is not int or not 0 <= matched_frames <= gt_active_frames):
        raise ValueError("Matched frames must be between zero and valid GT frames.")
    return matched_frames / gt_active_frames * 100 if gt_active_frames else None


def select_hand(frame: dict, handedness: str) -> tuple[np.ndarray | None, str]:
    """Select exactly one finite 21-point hand with the requested handedness."""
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


def compare_frame(
    ground_truth: dict,
    prediction: dict,
    *,
    active_hand: str,
    width: int = IMAGE_WIDTH,
    height: int = IMAGE_HEIGHT,
) -> dict:
    """Compare the active hand on one shared frame; retain missingness as status."""
    if type(width) is not int or width < 1 or type(height) is not int or height < 1:
        raise ValueError("Image dimensions must be positive integers.")
    gt_points, gt_status = select_hand(ground_truth, active_hand)
    mp_points, mp_status = select_hand(prediction, active_hand)
    result = {
        "status": "matched",
        "gt_status": gt_status,
        "mp_status": mp_status,
        "error_px": None,
        "normalized_error_percent_of_diagonal": None,
        "gt_out_of_frame_landmarks": 0,
        "mp_out_of_frame_landmarks": 0,
    }
    if gt_points is not None:
        result["gt_out_of_frame_landmarks"] = int(
            ((gt_points[:, 0] < 0) | (gt_points[:, 0] > 1)
             | (gt_points[:, 1] < 0) | (gt_points[:, 1] > 1)).sum()
        )
    if mp_points is not None:
        result["mp_out_of_frame_landmarks"] = int(
            ((mp_points[:, 0] < 0) | (mp_points[:, 0] > 1)
             | (mp_points[:, 1] < 0) | (mp_points[:, 1] > 1)).sum()
        )
    if gt_status != "ok":
        result["status"] = f"gt_{gt_status}"
        return result
    if mp_status != "ok":
        result["status"] = f"mp_{mp_status}"
        return result
    delta = (mp_points - gt_points) * np.array([width, height], dtype=np.float64)
    error_px = float(np.linalg.norm(delta, axis=1).mean())
    result["error_px"] = error_px
    result["normalized_error_percent_of_diagonal"] = (
        error_px / math.hypot(width, height) * 100
    )
    return result


def _class_rows(archive: ZipFile) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(archive.read("classes.txt").decode("utf-8-sig"))))
    rows.sort(key=lambda row: int(row["id"]))
    if ([int(row["id"]) for row in rows] != list(range(15))
            or [row["code"] for row in rows] != list(EXPECTED_CODES)):
        raise ValueError("Source class taxonomy differs from the pinned IPN HandS schema.")
    return rows


def _frame_counts(archive: ZipFile) -> dict[str, int]:
    rows = csv.DictReader(io.StringIO(archive.read("frame_counts.csv").decode("utf-8-sig")))
    result = {}
    for row in rows:
        video = row["video"]
        if video in result:
            raise ValueError(f"Duplicate frame-count row for {video}.")
        result[video] = int(row["frames_ipnhands"])
    return result


def _frame_keys(video: str, frame_count: int) -> set[str]:
    return {f"{video}_{index:06d}.jpg" for index in range(1, frame_count + 1)}


def _hand_count(frame: dict) -> int:
    hands = frame.get("hand_landmarks") if isinstance(frame, dict) else None
    if not isinstance(hands, list):
        raise ValueError("Landmark frame has no hand_landmarks list.")
    return len(hands)


def _new_bucket() -> dict:
    return {
        "frames": 0,
        "segments": 0,
        "segment_frames": 0,
        "segment_durations": [],
        "gt_hand_count": Counter(),
        "mp_hand_count": Counter(),
        "gt_active_status": Counter(),
        "mp_active_status": Counter(),
        "gt_active_frames": 0,
        "mp_active_frames": 0,
        "matched_frames": 0,
        "errors_px": [],
        "gt_out_of_frame_landmarks": 0,
        "mp_out_of_frame_landmarks": 0,
    }


def _finish_bucket(bucket: dict) -> dict:
    errors = np.asarray(bucket["errors_px"], dtype=np.float64)
    durations = np.asarray(bucket["segment_durations"], dtype=np.float64)
    gt_frames = bucket["gt_active_frames"]
    return {
        "frames": bucket["frames"],
        "segments": bucket["segments"],
        "segment_frames": bucket["segment_frames"],
        "segment_duration_frames_mean": float(durations.mean()) if len(durations) else None,
        "segment_duration_frames_std": float(durations.std(ddof=0)) if len(durations) else None,
        "segment_duration_frames_min": int(durations.min()) if len(durations) else None,
        "segment_duration_frames_max": int(durations.max()) if len(durations) else None,
        "gt_hand_count": {str(key): bucket["gt_hand_count"].get(key, 0) for key in (0, 1, 2, "3+")},
        "mp_hand_count": {str(key): bucket["mp_hand_count"].get(key, 0) for key in (0, 1, 2, "3+")},
        "gt_active_status": dict(bucket["gt_active_status"]),
        "mp_active_status": dict(bucket["mp_active_status"]),
        "gt_active_frames": gt_frames,
        "mp_active_frames": bucket["mp_active_frames"],
        "mp_coverage_given_gt_percent": coverage_given_gt_percent(
            gt_active_frames=gt_frames, matched_frames=bucket["matched_frames"]
        ),
        "matched_frames": bucket["matched_frames"],
        "keypoint_error_px_mean": float(errors.mean()) if len(errors) else None,
        "keypoint_error_px_median": float(np.median(errors)) if len(errors) else None,
        "keypoint_error_px_p95": float(np.percentile(errors, 95)) if len(errors) else None,
        "keypoint_error_percent_image_diagonal_mean": (
            float(errors.mean() / math.hypot(IMAGE_WIDTH, IMAGE_HEIGHT) * 100)
            if len(errors) else None
        ),
        "gt_out_of_frame_landmarks": bucket["gt_out_of_frame_landmarks"],
        "mp_out_of_frame_landmarks": bucket["mp_out_of_frame_landmarks"],
    }


def analyze_archives(
    annotation_path: str | Path,
    ground_truth_path: str | Path,
    mediapipe_hands_path: str | Path,
    processed_manifest_path: str | Path,
) -> dict:
    """Analyze all annotated frames and compare matching active hands in GT/MP ZIPs."""
    annotation_path, ground_truth_path = Path(annotation_path), Path(ground_truth_path)
    mediapipe_hands_path, processed_manifest_path = Path(mediapipe_hands_path), Path(processed_manifest_path)
    processed = json.loads(processed_manifest_path.read_text(encoding="utf-8"))
    split_by_video = processed.get("video_splits")
    if not isinstance(split_by_video, dict):
        raise ValueError("Prepared manifest has no video_splits mapping.")
    feature_contract = processed.get("feature_contract")
    if not isinstance(feature_contract, dict) or type(feature_contract.get("mirror")) is not bool:
        raise ValueError("Prepared manifest has no valid mirror feature contract.")
    app_mapping = application_mapping(mirror=feature_contract["mirror"])

    expected_hashes = {
        "annotations": SOURCES["IPN_HandS_annotations.zip"]["sha256"],
        "ground_truth": SOURCES["IPN_HandS_landmarks_GT.zip"]["sha256"],
        "mediapipe_hands": MPHANDS_SHA256,
    }
    archive_paths = {
        "annotations": annotation_path,
        "ground_truth": ground_truth_path,
        "mediapipe_hands": mediapipe_hands_path,
    }
    archive_hashes = {name: checksum(path) for name, path in archive_paths.items()}
    for name, expected in expected_hashes.items():
        if archive_hashes[name] != expected:
            raise ValueError(f"Unrecognized SHA-256 for {name}: {archive_hashes[name]}")

    with ZipFile(annotation_path) as annotations, ZipFile(ground_truth_path) as ground_truth, ZipFile(
        mediapipe_hands_path
    ) as mediapipe:
        for name, archive in (("annotations", annotations), ("ground_truth", ground_truth),
                              ("mediapipe_hands", mediapipe)):
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"CRC failure in {name} ZIP member {bad_member}.")
        classes = _class_rows(annotations)
        frame_counts = _frame_counts(annotations)
        train = [video for video in annotations.read("splits/train_list.txt").decode().splitlines() if video]
        test = [video for video in annotations.read("splits/test_list.txt").decode().splitlines() if video]
        if len(set(train + test)) != len(train) + len(test):
            raise ValueError("Duplicate video in official train/test lists.")
        videos = set(train + test)
        if videos != set(frame_counts) or videos != set(split_by_video):
            raise ValueError("Video lists, frame counts and prepared manifest do not agree.")
        if set(split_by_video[video] for video in test) != {"test"}:
            raise ValueError("Prepared split differs from the official test video list.")
        if any(split_by_video[video] not in ("train", "validation") for video in train):
            raise ValueError("An official training video is not in train or validation.")
        expected_gt = {f"landmarks_gt/{video}.json" for video in videos}
        expected_mp = {f"landmarks_mp_hands/{video}.json" for video in videos}
        if set(ground_truth.namelist()) != expected_gt:
            raise ValueError("GT ZIP members do not match the 200 annotated videos.")
        if set(mediapipe.namelist()) != expected_mp:
            raise ValueError("MPHands ZIP members do not match the 200 annotated videos.")

        counters = {"videos": len(videos), "frames": 0, "segments": 0,
                    "by_class": {str(index): _new_bucket() for index in range(15)},
                    "by_split_class": {split: {str(index): _new_bucket() for index in range(15)}
                                        for split in ("train", "validation", "test")}}
        example = None
        source_segment_counts = Counter()
        source_segment_frames = Counter()
        for video in sorted(videos):
            frame_count = frame_counts[video]
            timeline = parse_segments(
                annotations.read(f"temporal_annotations/{video}.txt").decode("utf-8-sig"),
                frame_count=frame_count,
            )
            gt_frames = json.loads(ground_truth.read(f"landmarks_gt/{video}.json"))
            mp_frames = json.loads(mediapipe.read(f"landmarks_mp_hands/{video}.json"))
            expected_keys = _frame_keys(video, frame_count)
            if set(gt_frames) != expected_keys or set(mp_frames) != expected_keys:
                raise ValueError(f"Frame keys do not match the HandS timeline for {video}.")
            split = split_by_video[video]
            active_hand = "Right" if video.split("_")[2] == "R" else "Left"
            segment_index = 0
            for source_id, start, end in timeline:
                duration = end - start + 1
                source_segment_counts[source_id] += 1
                source_segment_frames[source_id] += duration
                counters["segments"] += 1
                class_bucket = counters["by_class"][str(source_id)]
                split_bucket = counters["by_split_class"][split][str(source_id)]
                for bucket in (class_bucket, split_bucket):
                    bucket["segments"] += 1
                    bucket["segment_frames"] += duration
                    bucket["segment_durations"].append(duration)
            for frame_index in range(1, frame_count + 1):
                while frame_index > timeline[segment_index][2]:
                    segment_index += 1
                source_id = timeline[segment_index][0]
                key = f"{video}_{frame_index:06d}.jpg"
                gt_frame, mp_frame = gt_frames[key], mp_frames[key]
                result = compare_frame(gt_frame, mp_frame, active_hand=active_hand)
                for bucket in (counters["by_class"][str(source_id)],
                               counters["by_split_class"][split][str(source_id)]):
                    bucket["frames"] += 1
                    gt_count, mp_count = _hand_count(gt_frame), _hand_count(mp_frame)
                    bucket["gt_hand_count"][gt_count if gt_count < 3 else "3+"] += 1
                    bucket["mp_hand_count"][mp_count if mp_count < 3 else "3+"] += 1
                    bucket["gt_active_status"][result["gt_status"]] += 1
                    bucket["mp_active_status"][result["mp_status"]] += 1
                    bucket["gt_active_frames"] += int(result["gt_status"] == "ok")
                    bucket["mp_active_frames"] += int(result["mp_status"] == "ok")
                    bucket["matched_frames"] += int(result["status"] == "matched")
                    if result["error_px"] is not None:
                        bucket["errors_px"].append(result["error_px"])
                    bucket["gt_out_of_frame_landmarks"] += result["gt_out_of_frame_landmarks"]
                    bucket["mp_out_of_frame_landmarks"] += result["mp_out_of_frame_landmarks"]
                counters["frames"] += 1
                if (example is None and split == "test" and source_id in (5, 6, 7, 8)
                        and frame_index == start + min(5, duration // 3)
                        and result["status"] == "matched"):
                    example = {"video": video, "class_id": source_id,
                               "start_frame": start, "end_frame": end,
                               "example_frame": frame_index}
            del gt_frames, mp_frames

    class_summary = {}
    for row in classes:
        class_id = int(row["id"])
        bucket = counters["by_class"][str(class_id)]
        class_summary[row["code"]] = {
            "class_id": class_id,
            "gesture": row.get("gesture", row["code"]),
            "application_label": app_mapping[class_id],
            "source_segments": source_segment_counts[class_id],
            "source_frames": source_segment_frames[class_id],
            "duration_frames_mean": bucket["segment_frames"] / bucket["segments"]
            if bucket["segments"] else None,
            "duration_frames_std": _finish_bucket(bucket)["segment_duration_frames_std"],
            "duration_frames_min": _finish_bucket(bucket)["segment_duration_frames_min"],
            "duration_frames_max": _finish_bucket(bucket)["segment_duration_frames_max"],
            "landmarks": _finish_bucket(bucket),
        }
    by_split = {
        split: {classes[index]["code"]: _finish_bucket(counters["by_split_class"][split][str(index)])
                for index in range(len(classes))}
        for split in ("train", "validation", "test")
    }
    split_subjects = {
        split: sorted({subject_id(video) for video, value in split_by_video.items() if value == split})
        for split in ("train", "validation", "test")
    }
    intersections = {
        "train_validation": sorted(set(split_subjects["train"]) & set(split_subjects["validation"])),
        "train_test": sorted(set(split_subjects["train"]) & set(split_subjects["test"])),
        "validation_test": sorted(set(split_subjects["validation"]) & set(split_subjects["test"])),
    }
    if any(intersections.values()):
        raise ValueError(f"Subject leakage detected: {intersections}")
    total_errors = [error for item in class_summary.values()
                    for error in counters["by_class"][str(item["class_id"])] ["errors_px"]]
    total_gt_active = sum(item["landmarks"]["gt_active_frames"] for item in class_summary.values())
    total_mp_active = sum(item["landmarks"]["mp_active_frames"] for item in class_summary.values())
    total_matched = sum(item["landmarks"]["matched_frames"] for item in class_summary.values())
    all_errors = np.asarray(total_errors, dtype=np.float64)
    summary = {
        "protocol": "ipn_hands_dataset_analysis_v1",
        "source_sha256": {
            **archive_hashes,
            "prepared_manifest": checksum(processed_manifest_path),
        },
        "source": {
            "videos": counters["videos"],
            "frames": counters["frames"],
            "segments": counters["segments"],
            "subjects_by_split": {split: len(ids) for split, ids in split_subjects.items()},
            "subject_intersections": intersections,
            "official_video_split": {"train": len(train), "test": len(test)},
            "annotation_zip_crc": "pass",
            "gt_zip_crc": "pass",
            "mediapipe_hands_zip_crc": "pass",
        },
        "paper_reference": {
            "published_segments": 7770,
            "published_frames": 801456,
            "published_gesture_instances_excluding_nog": 5177,
            "note": "Project counts describe the pinned annotation archive; they are not forced to match published totals.",
        },
        "application_mapping": {EXPECTED_CODES[index]: app_mapping[index]
                                 for index in range(len(EXPECTED_CODES))},
        "landmark_comparison": {
            "image_size_pixels": [IMAGE_WIDTH, IMAGE_HEIGHT],
            "active_hand_source": "R/L token in video ID; same anatomical handedness required in GT and MPHands",
            "coverage_denominator": "frames with exactly one valid active-hand GT prediction",
            "coverage_numerator": "frames with exactly one valid active-hand prediction in both GT and MPHands",
            "keypoint_error": "mean over 21 landmarks of Euclidean pixel distance; normalized percent divides by image diagonal",
            "gt_active_frames": total_gt_active,
            "mp_active_frames": total_mp_active,
            "mp_coverage_given_gt_percent": coverage_given_gt_percent(
                gt_active_frames=total_gt_active, matched_frames=total_matched
            ),
            "matched_frames": total_matched,
            "keypoint_error_px_mean": float(all_errors.mean()) if len(all_errors) else None,
            "keypoint_error_px_median": float(np.median(all_errors)) if len(all_errors) else None,
            "keypoint_error_px_p95": float(np.percentile(all_errors, 95)) if len(all_errors) else None,
            "keypoint_error_percent_image_diagonal_mean": (
                float(all_errors.mean() / math.hypot(IMAGE_WIDTH, IMAGE_HEIGHT) * 100)
                if len(all_errors) else None
            ),
        },
        "classes": class_summary,
        "by_split": by_split,
        "example_sequence": example,
    }
    return summary

