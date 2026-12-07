"""Persist confidence comparisons and their provenance in a local run directory."""

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .experiments import ThresholdComparison, ThresholdSweep, ValidationPredictions
from .features import FEATURE_VERSION
from .labels import CLASS_NAMES


_PNG_HEADER = bytes.fromhex("89504e470d0a1a0a")
_COLUMNS = (
    "clip_id", "true_label", "predicted_label", "confidence",
    *(f"prob_{name}" for name in CLASS_NAMES),
)
_ARTIFACTS = ("predictions.csv", "comparison.json", "comparison.png")


@dataclass(frozen=True)
class SavedExperiment:
    run: dict
    predictions: list[dict[str, str]]
    comparison: dict
    figure_png: Path


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _checksum(path: Path) -> str:
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def save_experiment(*, runs_dir: Path, batch: ValidationPredictions,
                    comparison: ThresholdComparison, figure_png: bytes,
                    sweep: ThresholdSweep | None = None) -> Path:
    """Publish an entire experiment as a new directory after writing every artifact."""
    if comparison.source != batch.source or (sweep is not None and sweep.source != batch.source):
        raise ValueError("Kết quả so sánh hoặc khảo sát không thuộc batch đang lưu.")
    if sweep is not None and sweep.baseline.threshold != comparison.a.threshold:
        raise ValueError("Khảo sát và so sánh A/B phải dùng cùng ngưỡng A khi lưu chung.")
    if not figure_png.startswith(_PNG_HEADER):
        raise ValueError("Biểu đồ so sánh phải ở định dạng PNG.")

    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:8]}"
    runs_dir = Path(runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    target = runs_dir / run_id
    config = batch.config
    run = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment": "confidence_threshold",
        "split": "validation",
        "sessions": sorted({row["session_id"] for row in batch.rows}),
        "samples": len(batch.rows),
        "class_names": list(CLASS_NAMES),
        "samples_by_class": {row.label: row.total for row in comparison.a.per_class},
        "inferred_at_utc": batch.inferred_at_utc,
        "saved_at_utc": now.isoformat(),
        "inference_ms": batch.inference_ms,
        "threshold_a": comparison.a.threshold,
        "threshold_b": comparison.b.threshold,
        "checkpoint_path": config.checkpoint_path.relative_to(config.project_root).as_posix(),
        "checkpoint_epoch": batch.checkpoint_epoch,
        "checkpoint_sha256": batch.checkpoint_sha256,
        "manifest_sha256": batch.manifest_sha256,
        "batch_sha256": batch.batch_sha256,
        "probabilities_sha256": batch.probabilities_sha256,
        "feature_contract": {
            "version": FEATURE_VERSION, "sequence_length": config.sequence_length,
            "sample_rate_hz": config.sample_rate_hz, "feature_dim": config.feature_dim,
            "mirror": config.mirror, "hidden_size": config.hidden_size,
            "num_layers": config.num_layers, "num_classes": config.num_classes,
        },
        "environment": dict(batch.environment),
    }
    report = asdict(comparison)
    report["confusion_matrix_axes"] = {"rows": list(CLASS_NAMES),
                                      "columns": [*CLASS_NAMES, "TỪ CHỐI"]}
    if sweep is not None:
        report["sweep"] = {
            **asdict(sweep),
            "range": {"start": 0.8, "stop": 1.0, "step": 0.01},
            "criteria": {"min_wrong_reduction": 1, "max_accepted_loss": 5,
                         "min_accepted_per_true_class": 5},
        }

    with TemporaryDirectory(prefix=".pending-", dir=runs_dir) as folder:
        temporary = Path(folder)
        with (temporary / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(_COLUMNS)
            for row, actual, predicted, confidence, scores in zip(
                    batch.rows, batch.targets, batch.predictions, batch.confidences,
                    batch.probabilities, strict=True):
                writer.writerow([row["clip_id"], CLASS_NAMES[actual], CLASS_NAMES[predicted],
                                 float(confidence), *scores.tolist()])
        _write_json(temporary / "comparison.json", report)
        (temporary / "comparison.png").write_bytes(figure_png)
        run["artifact_sha256"] = {name: _checksum(temporary / name) for name in _ARTIFACTS}
        _write_json(temporary / "run.json", run)
        temporary.rename(target)
    return target


def load_experiment(run_dir: Path) -> SavedExperiment:
    """Read a published run and verify it still has the recorded artifacts."""
    root = Path(run_dir)
    for name in ("run.json", *_ARTIFACTS):
        if not (root / name).is_file():
            raise ValueError(f"Hồ sơ thiếu {name}: {root}")
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if (not isinstance(run, dict) or run.get("schema_version") != 1
            or run.get("experiment") != "confidence_threshold" or run.get("split") != "validation"
            or run.get("class_names") != list(CLASS_NAMES) or run.get("run_id") != root.name):
        raise ValueError("Phiên bản hoặc thông tin của hồ sơ không hợp lệ.")
    checksums = run.get("artifact_sha256")
    if not isinstance(checksums, dict) or any(
            checksums.get(name) != _checksum(root / name) for name in _ARTIFACTS):
        raise ValueError("Một hoặc nhiều tệp không khớp dấu vết của hồ sơ.")
    with (root / "predictions.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(_COLUMNS):
            raise ValueError("Cột của predictions.csv không hợp lệ.")
        rows = list(reader)
    if (len(rows) != run.get("samples") or len({row["clip_id"] for row in rows}) != len(rows)
            or any(row["true_label"] not in CLASS_NAMES or row["predicted_label"] not in CLASS_NAMES
                   for row in rows)):
        raise ValueError("Số dòng, mã clip hoặc nhãn trong predictions.csv không hợp lệ.")
    report = json.loads((root / "comparison.json").read_text(encoding="utf-8"))
    if (not isinstance(report, dict)
            or report.get("source") != [run.get("batch_sha256"), run.get("checkpoint_sha256"),
                                        run.get("probabilities_sha256")]
            or any(not isinstance(report.get(key), dict) or report[key].get("total") != len(rows)
                   or report[key].get("threshold") != run.get(f"threshold_{key}") for key in ("a", "b"))):
        raise ValueError("Kết quả A/B không khớp thông tin của hồ sơ.")
    return SavedExperiment(run, rows, report, root / "comparison.png")
