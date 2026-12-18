"""Run a reproducible confidence experiment on the project's validation split."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import subprocess
from time import perf_counter
from types import MappingProxyType
from typing import Mapping

import numpy as np
import torch

from .config import ProjectConfig, load_config
from .dataset import load_split
from .labels import CLASS_NAMES
from .model import load_gesture_model


@dataclass(frozen=True)
class ThresholdSettings:
    config: ProjectConfig
    runs_dir: Path
    threshold_b: float


@dataclass(frozen=True)
class ValidationPredictions:
    config: ProjectConfig
    features: np.ndarray
    targets: np.ndarray
    rows: tuple[Mapping[str, str], ...]
    probabilities: np.ndarray
    predictions: np.ndarray
    confidences: np.ndarray
    checkpoint_epoch: int
    inference_ms: float
    inferred_at_utc: str
    batch_sha256: str
    manifest_sha256: str
    checkpoint_sha256: str
    probabilities_sha256: str
    environment: Mapping[str, object]

    @property
    def source(self) -> tuple[str, str, str]:
        return self.batch_sha256, self.checkpoint_sha256, self.probabilities_sha256


@dataclass(frozen=True)
class ClassCounts:
    label: str
    total: int
    accepted: int
    accepted_correct: int
    accepted_wrong: int
    rejected: int
    accepted_correct_rate: float | None


@dataclass(frozen=True)
class ThresholdMetrics:
    threshold: float
    total: int
    accepted: int
    accepted_correct: int
    accepted_wrong: int
    rejected: int
    coverage: float
    accepted_accuracy: float | None
    accepted_error_rate: float | None
    per_class: tuple[ClassCounts, ...]
    confusion_with_reject: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class ThresholdComparison:
    source: tuple[str, str, str]
    a: ThresholdMetrics
    b: ThresholdMetrics
    delta: dict[str, int | float | None]
    argmax_accuracy: float
    argmax_macro_f1: float


@dataclass(frozen=True)
class ThresholdSweep:
    source: tuple[str, str, str]
    baseline: ThresholdMetrics
    results: tuple[ThresholdMetrics, ...]
    selected_threshold: float | None


def _threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Ngưỡng confidence phải là một số trong (0, 1].")
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("Ngưỡng confidence phải hữu hạn và nằm trong (0, 1].")
    return float(value)


def load_threshold_settings(project_root: Path) -> ThresholdSettings:
    root = Path(project_root).resolve()
    path = root / "configs/notebook_threshold.json"
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"project_config", "checkpoint_path", "runs_dir", "threshold_b"}
    if not isinstance(values, dict) or set(values) != required:
        raise ValueError(f"{path.name} cần đúng các khóa: {', '.join(sorted(required))}.")
    paths = {}
    for key in ("project_config", "checkpoint_path", "runs_dir"):
        value = values[key]
        if key == "checkpoint_path" and value is None:
            continue
        if not isinstance(value, str) or not value.strip() or Path(value).is_absolute():
            raise ValueError(f"{key} phải là đường dẫn tương đối từ gốc project.")
        resolved = (root / value).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"{key} phải nằm trong project.")
        paths[key] = resolved
    destinations = (root / "experiments/legacy/notebook", root / "outputs/notebook")
    if not any(paths["runs_dir"].is_relative_to(directory) for directory in destinations):
        raise ValueError("runs_dir phải nằm trong experiments/legacy/notebook để giữ kết quả ở máy.")
    config = load_config(paths["project_config"])
    if config.project_root != root:
        raise ValueError("Cấu hình chính phải ở trong thư mục configs của project.")
    if "checkpoint_path" in paths:
        config = replace(config, checkpoint_path=paths["checkpoint_path"])
    candidate = values["threshold_b"]
    threshold_b = config.confidence_threshold if candidate is None else _threshold(candidate)
    return ThresholdSettings(config, paths["runs_dir"], threshold_b)


def _file_hash(path: Path, description: str) -> str:
    try:
        with path.open("rb") as file:
            return file_digest(file, "sha256").hexdigest()
    except OSError as error:
        raise ValueError(f"Không đọc được {description}: {path}. Kiểm tra lại tài nguyên.") from error


def _hash_array(digest, array: np.ndarray) -> None:
    digest.update(json.dumps((array.shape, array.dtype.str)).encode("utf-8"))
    digest.update(np.ascontiguousarray(array).tobytes())


def _environment(root: Path) -> dict:
    versions = {}
    for package in ("numpy", "torch", "opencv-contrib-python", "matplotlib", "jupyterlab", "ipywidgets"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    commit = None
    dirty = None
    if (root / ".git").exists():
        try:
            def git(*args):
                return subprocess.check_output(
                    ["git", "--no-optional-locks", "-C", str(root), *args],
                    text=True, stderr=subprocess.DEVNULL, timeout=4,
                ).strip()

            commit = git("rev-parse", "HEAD")
            dirty = bool(git("status", "--porcelain"))
        except (OSError, subprocess.SubprocessError):
            pass
    return {"python": platform.python_version(), "platform": platform.system(),
            "device": "cpu", "packages": versions, "git_commit": commit, "git_dirty": dirty}


def predict_validation(settings: ThresholdSettings) -> ValidationPredictions:
    """Load the agreed 50-clip batch and perform one CPU forward pass."""
    config = settings.config
    manifest_path = config.legacy_data_dir / "manifest.csv"
    manifest_hash = _file_hash(manifest_path, "manifest dữ liệu")
    checkpoint_hash = _file_hash(config.checkpoint_path, "checkpoint notebook")
    features, targets, rows = load_split(config, "validation")
    if (features.shape != (50, 30, 44) or targets.shape != (50,) or len(rows) != 50
            or len({row["clip_id"] for row in rows}) != 50):
        raise ValueError("Cần đúng 50 clip validation riêng biệt và batch [50, 30, 44].")
    if (any(row["split"] != "validation" or row["session_id"] != "val_01" for row in rows)
            or not np.array_equal(np.bincount(targets, minlength=len(CLASS_NAMES)), [10] * 5)):
        raise ValueError("Cần phiên val_01 với đúng 10 clip validation cho mỗi nhãn.")
    model, epoch = load_gesture_model(config)
    if (manifest_hash != _file_hash(manifest_path, "manifest dữ liệu")
            or checkpoint_hash != _file_hash(config.checkpoint_path, "checkpoint notebook")):
        raise ValueError("Manifest hoặc checkpoint đã đổi trong lúc nạp. Hãy nạp lại batch.")
    inferred_at = datetime.now(timezone.utc).isoformat()
    with torch.inference_mode():
        inputs = torch.from_numpy(features)
        start = perf_counter()
        logits = model(inputs)
        probabilities = logits.softmax(dim=1).numpy().astype(np.float64)
        inference_ms = (perf_counter() - start) * 1000
    if (probabilities.shape != (50, len(CLASS_NAMES)) or not np.isfinite(probabilities).all()
            or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-6)):
        raise ValueError("Mô hình phải trả về [50, 5] xác suất hữu hạn, tổng mỗi hàng gần 1.")
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)

    digest = sha256(json.dumps([row["clip_id"] for row in rows]).encode("utf-8"))
    _hash_array(digest, targets)
    _hash_array(digest, features)
    probability_digest = sha256()
    _hash_array(probability_digest, probabilities)
    for array in (features, targets, probabilities, predictions, confidences):
        array.setflags(write=False)
    return ValidationPredictions(
        config, features, targets, tuple(MappingProxyType(dict(row)) for row in rows),
        probabilities, predictions, confidences, epoch, inference_ms, inferred_at,
        digest.hexdigest(), manifest_hash, checkpoint_hash, probability_digest.hexdigest(),
        _environment(config.project_root),
    )


def _measure(batch: ValidationPredictions, threshold: float) -> ThresholdMetrics:
    accepted = batch.confidences >= threshold
    correct = batch.predictions == batch.targets
    per_class = []
    for label_id, label in enumerate(CLASS_NAMES):
        mask = batch.targets == label_id
        total = int(mask.sum())
        kept = int((mask & accepted).sum())
        right = int((mask & accepted & correct).sum())
        per_class.append(ClassCounts(label, total, kept, right, kept - right, total - kept,
                                     right / total if total else None))
    kept = int(accepted.sum())
    right = int((accepted & correct).sum())
    total = len(accepted)
    class_count = len(CLASS_NAMES)
    columns = np.where(accepted, batch.predictions, class_count)
    matrix = np.zeros((class_count, class_count + 1), dtype=int)
    np.add.at(matrix, (batch.targets, columns), 1)
    return ThresholdMetrics(
        threshold, total, kept, right, kept - right, total - kept,
        kept / total, right / kept if kept else None, (kept - right) / kept if kept else None,
        tuple(per_class), tuple(tuple(row) for row in matrix.tolist()),
    )


def compare_thresholds(batch: ValidationPredictions, *,
                       threshold_a: float, threshold_b: float) -> ThresholdComparison:
    """Compare two thresholds without running the model again."""
    a = _measure(batch, _threshold(threshold_a))
    b = _measure(batch, _threshold(threshold_b))
    delta = {name: getattr(b, name) - getattr(a, name)
             for name in ("accepted", "accepted_correct", "accepted_wrong", "rejected")}
    for name in ("coverage", "accepted_accuracy", "accepted_error_rate"):
        first, second = getattr(a, name), getattr(b, name)
        delta[f"{name}_pp"] = (second - first) * 100 if first is not None and second is not None else None
    class_count = len(CLASS_NAMES)
    confusion = np.zeros((class_count, class_count), dtype=int)
    np.add.at(confusion, (batch.targets, batch.predictions), 1)
    totals = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), totals, out=np.zeros(class_count), where=totals > 0)
    return ThresholdComparison(batch.source, a, b, delta, float(confusion.trace() / a.total),
                               float(f1.mean()))


def sweep_thresholds(batch: ValidationPredictions, *, threshold_a: float) -> ThresholdSweep:
    """Apply the pre-agreed selection rule to thresholds from 0.80 to 1.00."""
    baseline = _measure(batch, _threshold(threshold_a))
    results = tuple(_measure(batch, step / 100) for step in range(80, 101))
    eligible = [
        item for item in results
        if item.accepted_wrong < baseline.accepted_wrong
        and baseline.accepted - item.accepted <= 5
        and all(row.accepted >= 5 for row in item.per_class)
    ]
    selected = min(eligible, key=lambda item: (-item.accepted, item.accepted_wrong, item.threshold),
                   default=None)
    return ThresholdSweep(batch.source, baseline, results, selected.threshold if selected else None)
