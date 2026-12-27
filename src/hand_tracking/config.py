"""Load the local project configuration without importing camera or ML libraries."""

from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

from .labels import CLASS_NAMES


DEFAULT_CONFIG = Path("configs/ipn_hands_stream7.json")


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
    throw_motion_assist: bool = False
    ipn_stream_training: bool = False
    ipn_continuous_training: bool = False
    bridge_tracking_gap: bool = False
    valid_frame_gap_grace_ms: int = 0
    startup_min_samples: int | None = None
    startup_confidence_threshold: float = 0.996
    finger_volume_stream: bool = False
    zoom_in_motion_confidence_threshold: float | None = None
    zoom_in_recent_motion_confidence_threshold: float | None = None
    zoom_out_recent_motion_confidence_threshold: float | None = None
    zoom_out_rearmed_confidence_threshold: float | None = None
    zoom_out_confidence_ema_alpha: float | None = None
    zoom_rearm_hold_ms: int | None = None
    zoom_reacquire_ms: int | None = None
    zoom_aperture_fallback: bool = False
    gesture_switch_stable_ms: int | None = None
    late_switch_motion_predictions: int | None = None
    up_motion_confidence_threshold: float | None = None
    horizontal_after_up_min_displacement: float | None = None
    gesture_gate: dict[str, dict[str, float | int]] | None = None
    sequence_motion: bool = False

    @property
    def class_names(self) -> tuple[str, ...]:
        return CLASS_NAMES

    @property
    def legacy_data_dir(self) -> Path:
        return self.raw_dir.parent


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
    values.setdefault("valid_frame_gap_grace_ms", 0)
    values.setdefault("startup_confidence_threshold", 0.996)
    optional_unit_values = (
        "zoom_in_motion_confidence_threshold", "up_motion_confidence_threshold",
        "zoom_in_recent_motion_confidence_threshold", "zoom_out_recent_motion_confidence_threshold",
        "zoom_out_rearmed_confidence_threshold", "zoom_out_confidence_ema_alpha",
        "horizontal_after_up_min_displacement",
    )
    optional_positive_ints = (
        "gesture_switch_stable_ms", "late_switch_motion_predictions",
        "zoom_rearm_hold_ms", "zoom_reacquire_ms", "startup_min_samples",
    )
    for name in (*optional_unit_values, *optional_positive_ints):
        values.setdefault(name, None)
    if values["landmark_source"] not in ("ground_truth", "mediapipe_hands"):
        raise ConfigError("landmark_source must be ground_truth or mediapipe_hands.")
    for option in ("relative_wrist", "mirror_training", "ipn_stream_training",
                   "ipn_continuous_training", "bridge_tracking_gap", "zoom_aperture_fallback",
                   "throw_motion_assist", "finger_volume_stream", "sequence_motion"):
        values.setdefault(option, False)
        if type(values[option]) is not bool:
            raise ConfigError(f"{option} must be a boolean.")
    if values["dataset_source"] not in ("legacy", "ipn_hands"):
        raise ConfigError("Unknown dataset_source.")
    if values["sequence_motion"] and (values["dataset_source"] != "ipn_hands"
                                      or values.get("num_classes") != len(CLASS_NAMES)):
        raise ConfigError("sequence_motion requires seven IPN HandS classes.")
    if values["dataset_source"] == "legacy" and values["landmark_source"] != "ground_truth":
        raise ConfigError("landmark_source applies only to the IPN HandS dataset.")

    overrides = values.setdefault("gesture_gate", None)
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ConfigError("gesture_gate must be an object keyed by action name.")
        actions = CLASS_NAMES
        for action, rule in overrides.items():
            if action not in actions[1:] or not isinstance(rule, dict) or set(rule) != {
                    "confidence_threshold", "stable_ms", "min_predictions"}:
                raise ConfigError(f"Invalid gesture_gate rule for {action}.")
            threshold = rule["confidence_threshold"]
            if type(threshold) not in (int, float) or not 0 < threshold <= 1:
                raise ConfigError(f"Invalid gesture_gate confidence for {action}.")
            for key in ("stable_ms", "min_predictions"):
                if type(rule[key]) is not int or rule[key] <= 0:
                    raise ConfigError(f"Invalid gesture_gate {key} for {action}.")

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
    for name in optional_positive_ints:
        value = values[name]
        if value is not None and (type(value) is not int or value <= 0):
            raise ConfigError(f"{name} must be a positive integer or null.")
    if values["startup_min_samples"] is not None and values["startup_min_samples"] > values["sequence_length"]:
        raise ConfigError("startup_min_samples cannot exceed sequence_length.")
    if type(values["camera_index"]) is not int or values["camera_index"] < 0:
        raise ConfigError("camera_index must be a non-negative integer.")
    if type(values["valid_frame_gap_grace_ms"]) is not int or values["valid_frame_gap_grace_ms"] < 0:
        raise ConfigError("valid_frame_gap_grace_ms must be a non-negative integer.")
    if type(values["mirror"]) is not bool:
        raise ConfigError("mirror must be true or false.")
    if values["control_enabled"] is not False:
        raise ConfigError("control_enabled must be false; enable control explicitly at runtime.")
    if values["feature_dim"] != 44:
        raise ConfigError("feature_dim must be 44 for the current feature contract.")
    if values["num_classes"] != len(CLASS_NAMES):
        raise ConfigError("num_classes must be 7.")
    if values["finger_volume_stream"] and values["dataset_source"] != "ipn_hands":
        raise ConfigError("finger_volume_stream requires the seven-class IPN HandS model.")
    if values["zoom_aperture_fallback"] and (
        values["zoom_reacquire_ms"] is None or values["zoom_rearm_hold_ms"] is None
    ):
        raise ConfigError("zoom_aperture_fallback requires seven classes, zoom_reacquire_ms and zoom_rearm_hold_ms.")
    if values["ipn_stream_training"] and values["dataset_source"] != "ipn_hands":
        raise ConfigError("ipn_stream_training requires seven-class IPN HandS data.")
    if values["ipn_continuous_training"] and (
        not values["ipn_stream_training"] or values["landmark_source"] != "mediapipe_hands"
    ):
        raise ConfigError("ipn_continuous_training requires IPN HandS streaming with MediaPipe Hands.")

    for name in ("confidence_threshold", "right_motion_confidence_threshold", "startup_confidence_threshold",
                 *optional_unit_values):
        value = values[name]
        if name in optional_unit_values and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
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
