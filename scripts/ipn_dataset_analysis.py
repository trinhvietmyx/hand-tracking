"""Run reproducible IPN HandS archive, timeline and landmark-source analysis."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hand_tracking.config import load_config
from hand_tracking.ipn_sources import source_archive
from hand_tracking.ipn_dataset_analysis import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    _HAND_CONNECTIONS,
    analyze_archives,
    select_hand,
)


def _write_class_figures(summary: dict, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    codes = list(summary["classes"])
    segment_counts = [summary["classes"][code]["source_segments"] for code in codes]
    frame_counts = [summary["classes"][code]["source_frames"] for code in codes]
    x = np.arange(len(codes))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].bar(x, segment_counts, color="#466b91")
    axes[0].set_ylabel("Segments (count)")
    axes[0].set_title("IPN HandS annotation distribution in the pinned archive")
    axes[1].bar(x, frame_counts, color="#7897ad")
    axes[1].set_ylabel("Annotated frames (count)")
    axes[1].set_xlabel("Source gesture class")
    axes[1].set_xticks(x, [f"{code}\n{summary['classes'][code]['class_id']}" for code in codes])
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.text(0.01, 0.01, "Source: pinned IPN HandS annotations ZIP · all 200 videos · 30 fps timeline",
             fontsize=9, color="#4c5964")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    counts_path = destination / "ipn_hands_class_distribution.png"
    fig.savefig(counts_path, dpi=180)
    plt.close(fig)

    coverage = [summary["classes"][code]["landmarks"]["mp_coverage_given_gt_percent"] for code in codes]
    means = [summary["classes"][code]["landmarks"]["keypoint_error_px_mean"] for code in codes]
    p95 = [summary["classes"][code]["landmarks"]["keypoint_error_px_p95"] for code in codes]
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].bar(x, coverage, color="#557a5b")
    axes[0].set_ylabel("Matched coverage (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("MediaPipe Hands coverage and landmark error against IPN HandS GT")
    axes[1].plot(x, means, marker="o", label="Mean frame error")
    axes[1].plot(x, p95, marker="s", label="95th percentile frame error")
    axes[1].set_ylabel("Mean landmark distance (pixels)")
    axes[1].set_xlabel("Source gesture class")
    axes[1].set_xticks(x, [f"{code}\n{summary['classes'][code]['class_id']}" for code in codes])
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.text(0.01, 0.01,
             "Coverage denominator: frames with one valid active-hand GT; numerator: matched GT/MPHands frames. "
             "Error is computed only on matched frames. Source: IPN HandS GT + MPHands ZIPs.",
             fontsize=8, color="#4c5964")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    comparison_path = destination / "ipn_hands_gt_vs_mphands.png"
    fig.savefig(comparison_path, dpi=180)
    plt.close(fig)
    return [counts_path, comparison_path]


def _example_frames(raw_dir: Path, example: dict) -> tuple[dict, dict, str, list[int]]:
    from zipfile import ZipFile

    video = example["video"]
    active_hand = "Right" if video.split("_")[2] == "R" else "Left"
    start, end = example["start_frame"], example["end_frame"]
    sample_frames = sorted({start, start + (end - start) // 2, end})
    with ZipFile(source_archive(raw_dir, "IPN_HandS_landmarks_GT.zip")) as gt_zip, ZipFile(
        source_archive(raw_dir, "IPN_HandS_landmarks_MPHands.zip")
    ) as mp_zip:
        gt = json.loads(gt_zip.read(f"landmarks_gt/{video}.json"))
        mp = json.loads(mp_zip.read(f"landmarks_mp_hands/{video}.json"))
    return gt, mp, active_hand, sample_frames


def _draw_skeleton(axis, points: np.ndarray | None, *, color: str, label: str) -> None:
    if points is None:
        axis.text(0.5, 0.5, f"{label}: active hand missing/ambiguous", transform=axis.transAxes,
                  ha="center", va="center", color=color, fontsize=8)
        return
    pixels = points * np.array([IMAGE_WIDTH, IMAGE_HEIGHT])
    for start, end in _HAND_CONNECTIONS:
        axis.plot(pixels[[start, end], 0], pixels[[start, end], 1], color=color, linewidth=1.4)
    axis.scatter(pixels[:, 0], pixels[:, 1], color=color, s=10, label=label)
    axis.legend(loc="upper right", fontsize=8, frameon=False)


def _write_sequence_figures(raw_dir: Path, summary: dict, destination: Path) -> list[Path]:
    example = summary.get("example_sequence")
    if not example:
        raise ValueError("No matched test gesture frame is available for sequence visualization.")
    gt_frames, mp_frames, active_hand, sample_frames = _example_frames(raw_dir, example)
    video = example["video"]
    code = next(code for code, item in summary["classes"].items()
                if item["class_id"] == example["class_id"])
    fig, axes = plt.subplots(2, len(sample_frames), figsize=(12, 6))
    for column, frame_index in enumerate(sample_frames):
        key = f"{video}_{frame_index:06d}.jpg"
        for row, (frames, label, color) in enumerate((
            (gt_frames, "IPN HandS GT", "#2b6f9c"),
            (mp_frames, "MediaPipe Hands", "#9b5d3d"),
        )):
            points, status = select_hand(frames[key], active_hand)
            axis = axes[row, column]
            _draw_skeleton(axis, points, color=color, label=f"{label} · {status}")
            axis.set_title(f"Frame {frame_index} · {label}", fontsize=9)
            axis.set_xlim(-30, IMAGE_WIDTH + 30)
            axis.set_ylim(IMAGE_HEIGHT + 30, -30)
            axis.set_aspect("equal")
            axis.set_xlabel("x (pixels)")
            if column == 0:
                axis.set_ylabel("y (pixels; image origin at top left)")
            axis.grid(alpha=0.12)
    fig.suptitle(f"Hand landmark sequence · {code} · test video {video}", fontsize=13)
    fig.text(0.01, 0.01,
             "Landmark-only visualization; no RGB frames are included. Coordinates: normalized x/y × 640/480.",
             fontsize=8, color="#4c5964")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    sequence_path = destination / "ipn_hands_landmark_sequence.png"
    fig.savefig(sequence_path, dpi=180)
    plt.close(fig)

    start, end = example["start_frame"], example["end_frame"]
    frame_indices = np.arange(start, end + 1)
    time_seconds = (frame_indices - start) / 30.0
    gt_wrist = np.full((len(frame_indices), 2), np.nan)
    mp_wrist = np.full((len(frame_indices), 2), np.nan)
    for offset, frame_index in enumerate(frame_indices):
        key = f"{video}_{frame_index:06d}.jpg"
        for frames, target in ((gt_frames, gt_wrist), (mp_frames, mp_wrist)):
            points, _ = select_hand(frames[key], active_hand)
            if points is not None:
                target[offset] = points[0] * np.array([IMAGE_WIDTH, IMAGE_HEIGHT])
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for dimension, axis_label in enumerate(("x", "y")):
        axes[dimension].plot(time_seconds, gt_wrist[:, dimension], label="IPN HandS GT", linewidth=1.8)
        axes[dimension].plot(time_seconds, mp_wrist[:, dimension], label="MediaPipe Hands", linewidth=1.4)
        axes[dimension].set_ylabel(f"Wrist {axis_label} (pixels)")
        axes[dimension].grid(alpha=0.2)
    axes[1].set_xlabel("Time since gesture segment start (seconds at 30 fps)")
    axes[0].set_title(f"Wrist trajectory · {code} · test video {video}")
    axes[0].legend(frameon=False)
    fig.text(0.01, 0.01, "Missing/ambiguous MediaPipe frames are gaps; no interpolation is applied.",
             fontsize=8, color="#4c5964")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    trajectory_path = destination / "ipn_hands_wrist_trajectory.png"
    fig.savefig(trajectory_path, dpi=180)
    plt.close(fig)
    return [sequence_path, trajectory_path]


def run_analysis(project_root: str | Path, config_path: str = "configs/ipn_hands_stream7.json") -> dict:
    root = Path(project_root).resolve()
    config = load_config(root / config_path)
    output_dir = config.output_dir / "dataset_analysis"
    figures_dir = root / "docs/media/ipn_hands"
    summary = analyze_archives(
        source_archive(config.raw_dir, "IPN_HandS_annotations.zip"),
        source_archive(config.raw_dir, "IPN_HandS_landmarks_GT.zip"),
        source_archive(config.raw_dir, "IPN_HandS_landmarks_MPHands.zip"),
        config.processed_dir / "manifest.json",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "analysis.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    figures = _write_class_figures(summary, figures_dir)
    figures.extend(_write_sequence_figures(config.raw_dir, summary, figures_dir))
    summary["figures"] = [path.relative_to(root).as_posix() for path in figures]
    (output_dir / "analysis.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", default="configs/ipn_hands_stream7.json")
    args = parser.parse_args()
    summary = run_analysis(args.project_root, args.config)
    print(json.dumps({
        "source": summary["source"],
        "landmark_comparison": summary["landmark_comparison"],
        "figures": summary["figures"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
