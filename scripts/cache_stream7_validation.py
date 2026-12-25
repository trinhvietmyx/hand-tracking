"""Cache validation predictions for repeated Stream7 GestureGate evaluations."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

from hand_tracking.config import load_config
from hand_tracking.ipn_hands import _segments, read_manifest
from hand_tracking.ipn_sources import checksum, source_archive, verify_mediapipe_hands, verify_sources
from hand_tracking.model import load_gesture_model
from hand_tracking.runtime_replay import _run_video


def cache(config, output):
    manifest = read_manifest(config)
    verify_sources(config.raw_dir)
    verify_mediapipe_hands(config.raw_dir)
    model, _ = load_gesture_model(config)
    output.mkdir(parents=True)
    subjects = {r["session_id"]: r["subject_id"] for r in manifest["rows"] if r["split"] == "validation"}
    videos = sorted(v for v, split in manifest["video_splits"].items() if split == "validation")
    with ZipFile(source_archive(config.raw_dir, "IPN_HandS_annotations.zip")) as annotations, \
            ZipFile(source_archive(config.raw_dir, "IPN_HandS_landmarks_MPHands.zip")) as landmarks:
        counts = {r["video"]: int(r["frames_ipnhands"]) for r in
                  csv.DictReader(annotations.read("frame_counts.csv").decode().splitlines())}
        for i, video in enumerate(videos):
            segments = _segments(annotations, video, counts[video])
            events, steps, background, _ = _run_video(
                video, subjects[video], counts[video], segments, landmarks, model, config)
            with (output / f"{i}.json").open("x", encoding="utf8") as f:
                json.dump([video, subjects[video], events, steps, background], f,
                          default=lambda x: x.item(), allow_nan=False)
    (output / "index.json").write_text(json.dumps(dict(
        videos=videos, checkpoint=checksum(config.checkpoint_path),
        manifest=checksum(config.processed_dir / "manifest.json"))), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    # This cache is for the per-label threshold experiment preceding sequence motion.
    cache(replace(load_config(args.config), sequence_motion=False), args.output)
