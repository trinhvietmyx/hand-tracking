"""Load the local project configuration without importing camera or ML libraries."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

from .labels import Gesture


class ConfigError(ValueError):
    """Configuration cannot be used by the current project contract."""


@dataclass(frozen=True)
class ProjectConfig:
    project_root: Path
    camera_index: int
    frame_width: int
    frame_height: int
    mirror: bool
    sequence_length: int
    sample_rate_hz: int
    feature_dim: int
    hidden_size: int
    num_layers: int
    num_classes: int
    confidence_threshold: float
    stable_ms: int
    min_predictions: int
    cooldown_ms: int
    background_ms: int
    control_enabled: bool
    toggle_key: str
    stop_key: str
    scroll_steps: int
    raw_dir: Path
    processed_dir: Path
    output_dir: Path
    checkpoint_path: Path
    landmarker_path: Path
    dataset_source: str = "legacy"
    relative_wrist: bool = False
    mirror_training: bool = False
    landmark_source: str = "ground_truth"
    stationary_wrist_threshold: float = 0.0
    up_motion_min_displacement: float = 0.0
    right_motion_min_displacement: float = 0.0
    right_motion_confidence_threshold: float = 0.90
    right_motion_stable_ms: int = 75

    @property
    def legacy_data_dir(self) -> Path:
        data = self.project_root / "data"
        legacy = data / "legacy"
        if not legacy.is_dir() and (
            (data / "manifest.csv").is_file()
            or (self.raw_dir == data / "raw" and self.processed_dir == data / "processed")
        ):
            return data
        return legacy


def load_config(path: str | Path) -> ProjectConfig:
    """Resolve paths from the project containing configs/<name>.json, not from cwd."""
    config_path = Path(path).expanduser().resolve()
    try:
        values = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"Cannot read configuration {config_path}: {error}") from error
    if not isinstance(values, dict):
        raise ConfigError("Configuration must be a JSON object.")

    values.setdefault("dataset_source", "legacy")
    values.setdefault("landmark_source", "ground_truth")
    values.setdefault("stationary_wrist_threshold", 0.0)
    values.setdefault("up_motion_min_displacement", 0.0)
    values.setdefault("right_motion_min_displacement", 0.0)
    values.setdefault("right_motion_confidence_threshold", 0.90)
    values.setdefault("right_motion_stable_ms", 75)
    if values["landmark_source"] not in ("ground_truth", "mediapipe_hands"):
        raise ConfigError("landmark_source must be ground_truth or mediapipe_hands.")
    for option in ("relative_wrist", "mirror_training"):
        values.setdefault(option, False)
        if type(values[option]) is not bool:
            raise ConfigError(f"{option} must be a boolean.")
    if values["dataset_source"] not in ("legacy", "ipn_hands"):
        raise ConfigError("Unknown dataset_source.")
    if values["dataset_source"] == "legacy" and values["landmark_source"] != "ground_truth":
        raise ConfigError("landmark_source applies only to the IPN HandS dataset.")

    expected = {field.name for field in fields(ProjectConfig)} - {"project_root"}
    missing = expected - values.keys()
    unknown = values.keys() - expected
    if missing:
        raise ConfigError(f"Missing settings: {', '.join(sorted(missing))}")
    if unknown:
        raise ConfigError(f"Unknown settings: {', '.join(sorted(unknown))}")

    positive_ints = (
        "frame_width", "frame_height", "sequence_length", "sample_rate_hz",
        "feature_dim", "hidden_size", "num_layers", "num_classes", "stable_ms",
        "min_predictions", "cooldown_ms", "background_ms", "scroll_steps",
        "right_motion_stable_ms",
    )
    for name in positive_ints:
        if type(values[name]) is not int or values[name] <= 0:
            raise ConfigError(f"{name} must be a positive integer.")
    if type(values["camera_index"]) is not int or values["camera_index"] < 0:
        raise ConfigError("camera_index must be a non-negative integer.")
    if type(values["mirror"]) is not bool:
        raise ConfigError("mirror must be true or false.")
    if values["control_enabled"] is not False:
        raise ConfigError("control_enabled must be false; enable control explicitly at runtime.")
    if values["feature_dim"] != 44:
        raise ConfigError("feature_dim must be 44 for the current feature contract.")
    if values["num_classes"] != len(Gesture):
        raise ConfigError("num_classes must be 5 for the current label contract.")

    for name in ("confidence_threshold", "right_motion_confidence_threshold"):
        threshold = values[name]
        if (type(threshold) not in (int, float) or not math.isfinite(threshold)
                or not 0 < threshold <= 1):
            raise ConfigError(f"{name} must be finite and in (0, 1].")

    for name in ("stationary_wrist_threshold", "up_motion_min_displacement", "right_motion_min_displacement"):
        threshold = values[name]
        if (type(threshold) not in (int, float) or not math.isfinite(threshold)
                or not 0 <= threshold < 1):
            raise ConfigError(f"{name} must be a finite number in [0, 1).")

    function_keys = {f"f{number}" for number in range(1, 13)}
    for name in ("toggle_key", "stop_key"):
        if not isinstance(values[name], str) or values[name] not in function_keys:
            raise ConfigError(f"{name} must be a lowercase function key f1 through f12.")
    if values["toggle_key"] == values["stop_key"]:
        raise ConfigError("toggle_key and stop_key must be different.")

    project_root = config_path.parent.parent
    for name in ("raw_dir", "processed_dir", "output_dir", "checkpoint_path", "landmarker_path"):
        value = values[name]
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{name} must be a non-empty path string.")
        values[name] = (project_root / Path(value).expanduser()).resolve()
    return ProjectConfig(project_root=project_root, **values)
