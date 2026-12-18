"""Regenerate research figures and audit records from the saved real IPN experiment."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from hand_tracking.config import load_config
from hand_tracking.dataset import load_split
from hand_tracking.ipn_hands import read_manifest
from hand_tracking.ipn_sources import checksum, source_archive
from hand_tracking.labels import CLASS_NAMES
from hand_tracking.model import load_gesture_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--config", default="configs/ipn_hands.json")
    parser.add_argument("--legacy-transfer", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    config = load_config(root / args.config)
    manifest = read_manifest(config)
    output = config.output_dir
    report = json.loads((output / "evaluation.json").read_text())
    history = json.loads((output / "training_history.json").read_text())
    if report["checkpoint_sha256"] != checksum(config.checkpoint_path):
        raise ValueError("The evaluation report belongs to a different checkpoint.")
    if report["manifest_sha256"] != checksum(config.processed_dir / "manifest.json"):
        raise ValueError("The prepared dataset has changed.")
    matrix = np.asarray(report["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(8.4, 6.8))
    plotted = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(plotted, ax=ax, label="Windows")
    ax.set(xticks=range(5), yticks=range(5), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted label", ylabel="Actual label",
           title=f"IPN HandS action task | 13 unseen subjects | n={report['samples']}")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for (i,j), value in np.ndenumerate(matrix):
        ax.text(j,i,str(value),ha="center",va="center",
                color="white" if value > matrix.max()/2 else "black")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png",dpi=180)
    plt.close(fig)
    np.savetxt(output / "confusion_matrix.csv",matrix,fmt="%d",delimiter=",",
               header=",".join(CLASS_NAMES),comments="")
    fig, ax = plt.subplots(figsize=(8,4))
    epochs = [item["epoch"] for item in history["history"]]
    ax.plot(epochs,[item["train_loss"] for item in history["history"]],label="Train")
    ax.plot(epochs,[item["val_loss"] for item in history["history"]],label="Validation")
    ax.axvline(history["best_epoch"],color="gray",linestyle="--",label="Selected epoch")
    ax.set(xlabel="Epoch",ylabel="Class-weighted cross entropy",title="IPN HandS LSTM training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "training_curve.png",dpi=180)
    plt.close(fig)

    model, epoch = load_gesture_model(config)
    transfer = {"measured": False}
    if args.legacy_transfer:
        legacy = load_config(root / "configs/collection.json")
        features, targets, _ = load_split(legacy, "test")
        torch.set_num_threads(2)
        with torch.inference_mode():
            predictions = model(torch.from_numpy(features)).argmax(dim=1).numpy()
        transfer = {
            "description":"Separate deployment-domain check on the previously collected user test clips.",
            "model_dataset":"ipn_hands", "checkpoint_epoch":epoch,
            "checkpoint_sha256":checksum(config.checkpoint_path),
            "samples":len(targets),"correct":int((predictions==targets).sum()),
            "accuracy":float((predictions==targets).mean()),
            "correct_by_class":{name:int(((predictions==targets)&(targets==i)).sum())
                                for i,name in enumerate(CLASS_NAMES)},
        }
        (output / "legacy_user_transfer.json").write_text(json.dumps(transfer,indent=2)+"\n",encoding="utf-8")
    subjects = {split:set(record["subjects"]) for split,record in manifest["splits"].items()}
    if subjects["train"] & subjects["validation"] or subjects["train"] & subjects["test"] or subjects["validation"] & subjects["test"]:
        raise ValueError("Subject leakage.")
    from zipfile import ZipFile
    action_segments = 0
    with ZipFile(source_archive(config.raw_dir, "IPN_HandS_annotations.zip")) as annotations:
        for video, split in manifest["video_splits"].items():
            if split == "test":
                for line in annotations.read(f"temporal_annotations/{video}.txt").decode().splitlines():
                    if line.strip() and int(line.split(",")[0]) in (5, 6, 7, 8):
                        action_segments += 1
    audit = {
        "verified_at_utc":datetime.now(timezone.utc).isoformat(),
        "subject_counts":{s:len(p) for s,p in subjects.items()},
        "subject_intersections_empty":True,
        "checkpoint_matches_evaluation":True,
        "trainable_parameters":sum(p.numel() for p in model.parameters()),
        "source_segments":sum(manifest["source_segments_by_id"].values()),
        "source_frames":manifest["source_frames"],"videos":manifest["videos"],
        "manifest_sha256":checksum(config.processed_dir / "manifest.json"),
        "test_annotated_action_segments":action_segments,
        "test_accepted_action_windows":int(matrix[1:,:].sum()),
        "test_action_accuracy":int(matrix[1:,1:].trace())/int(matrix[1:,:].sum()),
        "background_false_action_windows":int(matrix[0,1:].sum()),
        "archive_checksums":manifest["archives"],
        "legacy_user_transfer":transfer,
    }
    (output / "audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(audit,indent=2))


if __name__ == "__main__":
    main()
