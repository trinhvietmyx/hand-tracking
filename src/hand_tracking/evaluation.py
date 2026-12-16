"""Evaluate a trained gesture classifier on the held-out clips."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from .config import ProjectConfig
from .dataset import load_split, select_samples
from .metrics import classification_metrics
from .model import load_gesture_model
from .ipn_sources import checksum


def _window_availability(config: ProjectConfig, split: str, selected_samples: int) -> dict:
    if config.dataset_source != "ipn_hands":
        return {"candidate_windows": None, "source_valid_windows": None,
                "source_window_coverage": None, "scored_window_coverage": None,
                "excluded_candidates": {}}
    from .ipn_hands import read_manifest

    manifest = read_manifest(config)
    split_rows = [row for row in manifest["rows"] if row["split"] == split]
    source_valid = len(split_rows)
    excluded = {key.split(":", 1)[1]: value
                for key, value in manifest["excluded_candidates"].items()
                if key.startswith(f"{split}:")}
    candidate_count = source_valid + sum(excluded.values())
    return {
        "candidate_windows": candidate_count,
        "source_valid_windows": source_valid,
        "source_window_coverage": source_valid / candidate_count if candidate_count else None,
        "scored_window_coverage": selected_samples / candidate_count if candidate_count else None,
        "excluded_candidates": excluded,
    }


def evaluate_split(model_config: ProjectConfig, data_config: ProjectConfig, split: str, *,
                   sample_ids=None, measure_latency: bool = False,
                   latency_warmup: int = 20, latency_repeats: int = 200) -> dict:
    """Evaluate a source checkpoint on any split/source without publishing test artifacts."""
    if split not in ("train", "validation", "test"):
        raise ValueError("Unknown evaluation split.")
    if (model_config.sequence_length != data_config.sequence_length
            or model_config.sample_rate_hz != data_config.sample_rate_hz
            or model_config.feature_dim != data_config.feature_dim
            or model_config.mirror != data_config.mirror
            or model_config.relative_wrist != data_config.relative_wrist
            or model_config.class_names != data_config.class_names):
        raise ValueError("Model and evaluation feature contracts do not match.")
    model, epoch = load_gesture_model(model_config)
    features, targets, rows = load_split(data_config, split)
    if sample_ids is not None:
        features, targets, rows = select_samples(features, targets, rows, sample_ids)
    if (features.ndim != 3 or features.shape[1:] !=
            (model_config.sequence_length, model_config.feature_dim)):
        raise ValueError("Evaluation features do not match the model input contract.")
    with torch.inference_mode():
        logits = torch.cat([model(batch) for batch in torch.from_numpy(features).split(256)])
        if not torch.isfinite(logits).all():
            raise ValueError("Model returned non-finite scores.")
        predictions = logits.argmax(dim=1).numpy()
    class_names = model_config.class_names
    metrics = classification_metrics(targets, predictions, class_names=class_names)
    subjects = sorted({row.get("subject_id", row["session_id"]) for row in rows})
    per_subject = {}
    for subject in subjects:
        indices = [index for index, row in enumerate(rows)
                   if row.get("subject_id", row["session_id"]) == subject]
        subject_metrics = classification_metrics(targets[indices], predictions[indices], class_names=class_names)
        per_subject[subject] = {
            "samples": len(indices),
            "correct": subject_metrics["correct"],
            "accuracy": subject_metrics["accuracy"],
            "macro_f1": subject_metrics["macro_f1"],
            "balanced_accuracy": subject_metrics["balanced_accuracy"],
            "action_samples": int((targets[indices] != 0).sum()),
            "background_false_actions": int(((targets[indices] == 0)
                                              & (predictions[indices] != 0)).sum()),
        }
    elapsed_ms = None
    if len(features):
        elapsed_start = perf_counter()
        with torch.inference_mode():
            for batch in torch.from_numpy(features).split(256):
                model(batch)
        elapsed_ms = (perf_counter() - elapsed_start) * 1000
    latency = {"p50_ms": None, "p95_ms": None, "warmup": 0, "repeats": 0}
    if measure_latency:
        if type(latency_warmup) is not int or latency_warmup < 0 or type(latency_repeats) is not int or latency_repeats < 1:
            raise ValueError("Latency warmup must be non-negative and repeats must be positive.")
        input_tensor = torch.from_numpy(features[:1])
        with torch.inference_mode():
            for _ in range(latency_warmup):
                model(input_tensor)
            durations = []
            for _ in range(latency_repeats):
                started = perf_counter_ns()
                model(input_tensor)
                durations.append((perf_counter_ns() - started) / 1_000_000)
        latency = {"p50_ms": float(np.percentile(durations, 50)),
                   "p95_ms": float(np.percentile(durations, 95)),
                   "warmup": latency_warmup, "repeats": latency_repeats}

    manifest_hash = None
    archives = None
    if data_config.dataset_source == "ipn_hands":
        manifest_path = data_config.processed_dir / "manifest.json"
        manifest_hash = checksum(manifest_path)
        from .ipn_hands import read_manifest
        archives = read_manifest(data_config)["archives"]
    report = {
        **metrics,
        "split": split,
        "sessions": sorted({row["session_id"] for row in rows}),
        "subjects": subjects,
        "checkpoint_path": str(model_config.checkpoint_path),
        "checkpoint_epoch": epoch,
        "dataset_source": data_config.dataset_source,
        "training_landmark_source": model_config.landmark_source if model_config.dataset_source == "ipn_hands" else None,
        "evaluation_landmark_source": data_config.landmark_source if data_config.dataset_source == "ipn_hands" else None,
        "checkpoint_sha256": checksum(model_config.checkpoint_path),
        "training_manifest_sha256": checksum(model_config.processed_dir / "manifest.json")
        if model_config.dataset_source == "ipn_hands" else None,
        "evaluation_manifest_sha256": manifest_hash,
        "source_archive_checksums": archives,
        "per_subject": per_subject,
        "window_availability": _window_availability(data_config, split, len(rows)),
        "model": {"trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
                  "checkpoint_size_bytes": model_config.checkpoint_path.stat().st_size},
        "model_forward_total_ms": elapsed_ms,
        "model_forward_ms_per_sample": elapsed_ms / len(features) if elapsed_ms is not None else None,
        "single_sample_latency": latency,
        "misclassified": [
            {
                "clip_id": row["clip_id"],
                "raw_path": row["raw_path"],
                "actual": class_names[actual],
                "predicted": class_names[predicted],
            }
            for row, actual, predicted in zip(rows, targets, predictions, strict=True)
            if actual != predicted
        ],
    }

    report["coverage_note"] = "Accepted causal windows with valid active-hand landmarks."
    return report


def evaluate_model(config: ProjectConfig, *, split: str = "test") -> dict:
    """Publish a validation or held-out test report for the selected model."""
    if split not in ("validation", "test"):
        raise ValueError("Evaluation requires the validation or test split.")
    report = evaluate_split(config, config, split)
    if config.dataset_source == "ipn_hands":
        from .ipn_hands import read_manifest
        manifest = read_manifest(config)
        report["protocol"] = manifest["protocol"]
        report["manifest_sha256"] = report["evaluation_manifest_sha256"]
        report["excluded_candidates"] = manifest["excluded_candidates"]
    config.output_dir.mkdir(parents=True, exist_ok=True)
    destination = config.output_dir / ("validation.json" if split == "validation" else "evaluation.json")
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=config.output_dir, suffix=".tmp", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(report, temporary, indent=2)
            temporary.write("\n")
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return report
