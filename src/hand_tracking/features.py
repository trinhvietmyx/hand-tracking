"""Shared 2D hand features and timestamp-based sampling for data and runtime."""

from collections import deque
import math

import numpy as np

from .config import ProjectConfig
from .labels import Gesture, ZOOM_GESTURES

FEATURE_VERSION = "xy_palm_v1"
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def extract_features(landmarks_xy, frame_size: tuple[int, int]) -> np.ndarray:
    """Return 42 local xy coordinates plus two global wrist coordinates.

    frame_size is (width, height). Both axes are first expressed in units
    of the longer image side, so palm shape is not stretched by aspect ratio.
    The returned vector is float32, with landmark order unchanged.
    """
    points = np.asarray(landmarks_xy, dtype=np.float64)
    if points.shape != (21, 2) or not np.isfinite(points).all():
        raise ValueError("Expected 21 finite xy landmarks.")
    width, height = frame_size
    if not all(math.isfinite(value) and value > 0 for value in (width, height)):
        raise ValueError("Frame width and height must be positive and finite.")
    points = points * np.array([width, height]) / max(width, height)
    wrist = points[0]
    scale = float(np.median(np.linalg.norm(points[[5, 9, 13, 17]] - wrist, axis=1)))
    if scale <= 1e-6:
        raise ValueError("Palm size is too small to normalize.")
    local = (points - wrist) / scale
    result = np.concatenate((local.reshape(42), wrist)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Hand features are not finite.")
    return result


def wrist_is_stationary(sequence: np.ndarray, threshold: float) -> bool:
    """Compare the central wrist range with a fraction of the longer image side."""
    if threshold == 0:
        return False
    # Ignore isolated landmark spikes. The last two features hold global wrist xy.
    low, high = np.percentile(sequence[:, -2:], [10, 90], axis=0)
    return bool(np.linalg.norm(high - low) <= threshold)


def wrist_moving_right(sequence: np.ndarray, min_displacement: float) -> bool:
    """Check for sustained rightward wrist displacement in screen coordinates."""
    if min_displacement == 0:
        return False
    return _wrist_moving_horizontally(sequence[:, -2:], min_displacement, direction=1)


def _wrist_moving_horizontally(wrist: np.ndarray, min_displacement: float, *, direction: int) -> bool:
    edge = max(1, len(wrist) // 4)
    dx, dy = np.median(wrist[-edge:], axis=0) - np.median(wrist[:edge], axis=0)
    along = direction * dx
    horizontal_path = np.abs(np.diff(wrist[:, 0])).sum()
    # Require horizontal dominance and reject a largely back-and-forth path.
    return bool(along >= min_displacement and along >= 1.5 * abs(dy) and along >= 0.5 * horizontal_path)


def clear_horizontal_wrist_motion(
    sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int, min_displacement: float | None,
) -> bool:
    """Look for a directed horizontal wrist stroke in the latest 350 ms."""
    if min_displacement is None or gesture not in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        return False
    wrist = sequence[-(math.floor(0.350 * sample_rate_hz) + 1):, -2:]
    if len(wrist) < 4:
        return False
    return _wrist_moving_horizontally(
        wrist, min_displacement, direction=-1 if gesture == Gesture.SWIPE_LEFT else 1,
    )


def _right_extension(reach: np.ndarray, start: np.ndarray, end: np.ndarray,
                     travel: float, dx: float, dy: float) -> bool:
    """Check all four fingers even when the wrist only pivots in place."""
    start_x, start_y = start
    weakest = reach[-2:, :, 0].min()
    pivot = dx >= -0.015 and start_y >= 0.20 and end[0] >= 0.88 and weakest >= 0.60
    return bool(abs(dy) <= 0.045 and (dx >= 0.015 or pivot)
                and np.linalg.norm(start) <= 0.55 and start_x <= 0.15
                and end[0] >= max(0.75, 1.45 * abs(end[1]))
                and end[0] - start_x >= max(0.90, 0.75 * travel)
                and weakest >= 0.50)


def horizontal_stroke(sequence: np.ndarray, label: Gesture, sample_rate_hz: int) -> Gesture | None:
    """Detect a palm sweep, a supported turn or a coordinated finger extension."""
    recent = sequence[-(math.floor(0.350 * sample_rate_hz) + 1):]
    if len(recent) < 5 or label not in (Gesture.BACKGROUND, Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        return None
    wrist = recent[:, -2:]
    dx, dy = wrist[-2:].mean(axis=0) - wrist[:2].mean(axis=0)
    sweep = abs(dx) >= max(0.15, 2.5 * abs(dy))
    points = recent[:, :42].reshape(-1, 21, 2)
    reach = points[:, [8, 12, 16, 20]] - points[:, [5, 9, 13, 17]]
    end = reach[-2:].mean(axis=(0, 1))
    if label == Gesture.BACKGROUND and abs(dy) <= 0.045:
        # A folded hand can extend left while the wrist rotates in place.
        start = reach[:2].mean(axis=(0, 1))
        start_x, start_y = start
        travel = np.abs(np.diff(reach[:, :, 0].mean(axis=1))).sum()
        if np.linalg.norm(start) <= 0.55:
            if (-0.10 <= dx <= 0.045 and start_y >= 0.15
                    and -end[0] >= max(0.80, 1.6 * abs(end[1]))
                    and start_x - end[0] >= max(0.60, 0.75 * travel)
                    and np.all(reach[-2:, :, 0] <= -0.60)):
                return Gesture.SWIPE_LEFT
        if _right_extension(reach, start, end, travel, dx, dy):
            return Gesture.SWIPE_RIGHT
    if sweep and -end[1] >= max(0.70, abs(end[0])):
        # Require sustained travel, not a tracking jump or a reversal.
        steps = np.abs(np.diff(wrist[:, 0]))
        direction = Gesture.SWIPE_RIGHT if dx > 0 else Gesture.SWIPE_LEFT
        if (label in (Gesture.BACKGROUND, direction) and abs(dx) >= 0.78 * steps.sum()
                and steps.max() <= 0.55 * abs(dx)):
            return direction
    if label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        sign = 1 if label == Gesture.SWIPE_RIGHT else -1
        turn_x, turn_y = end - reach[:2].mean(axis=(0, 1))
        if (sign * end[0] >= max(0.65, abs(end[1]))
                and sign * turn_x >= max(0.80, 1.5 * abs(turn_y))):
            return label
    return None


def compact_horizontal_turn(sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int) -> bool:
    """Check for a short, directed finger rotation when the wrist barely travels."""
    if gesture not in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        return False
    recent = sequence[-(math.floor(0.350 * sample_rate_hz) + 1):]
    if len(recent) < 5:
        return False
    direction = -1 if gesture == Gesture.SWIPE_LEFT else 1
    points = recent[:, :42].reshape(-1, 21, 2)
    fingers = points[:, [8, 12, 16, 20]] - points[:, [5, 9, 13, 17]]
    reach = fingers.mean(axis=1)
    end = reach[-2:].mean(axis=0)
    end_x, end_y = end
    start = reach[:2].mean(axis=0)
    turn_x, turn_y = end - start
    along = direction * turn_x
    travel = np.abs(np.diff(reach[:, 0])).sum()
    wrist_dx, wrist_dy = recent[-2:, -2:].mean(axis=0) - recent[:2, -2:].mean(axis=0)
    if gesture == Gesture.SWIPE_RIGHT and _right_extension(fingers, start, end, travel, wrist_dx, wrist_dy):
        return True
    return bool(direction * end_x >= max(1.0, 1.8 * abs(end_y))
                and along >= max(0.62, 1.8 * abs(turn_y), 0.73 * travel)
                and direction * wrist_dx >= -0.075)


def horizontal_throw_flick(sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int) -> bool:
    """Look for a horizontal stroke that finishes with the fingers pointing along it."""
    recent = sequence[-(math.floor(0.450 * sample_rate_hz) + 1):]
    if len(recent) < 5 or gesture not in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        return False
    direction = -1 if gesture == Gesture.SWIPE_LEFT else 1
    points = recent[:, :42].reshape(-1, 21, 2)
    tips = points[:, [8, 12, 16, 20]].mean(axis=1)
    palm = points[:, [5, 9, 13, 17]].mean(axis=1)
    reach = tips - palm
    end = np.median(reach[-2:], axis=0)
    if direction * end[0] < max(0.80, 1.5 * abs(end[1])):
        return False
    if _wrist_moving_horizontally(recent[:, -2:], 0.065, direction=direction):
        return True
    # Sideways wrist rotation can move the fingertips farther than the wrist.
    for start in range(len(reach) - 4):
        dx, dy = end - np.median(reach[start:start + 2], axis=0)
        travel = np.abs(np.diff(reach[start:, 0])).sum()
        if direction * dx >= max(1.20, 1.5 * abs(dy), 0.70 * travel):
            return True
    return False


def horizontal_hand_still(sequence: np.ndarray, sample_rate_hz: int) -> bool:
    """Check for a quiet wrist and fingertips during the latest 200 ms."""
    recent = sequence[-(math.floor(0.200 * sample_rate_hz) + 1):]
    if len(recent) < 4:
        return False
    points = recent[:, :42].reshape(-1, 21, 2)
    reach = points[:, [8, 12, 16, 20]].mean(axis=1) - points[:, [5, 9, 13, 17]].mean(axis=1)
    return bool(np.max(np.ptp(recent[:, -2:], axis=0)) <= 0.015
                and np.max(np.ptp(reach, axis=0)) <= 0.20)


def throw_motion_support(sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int) -> bool:
    """Check a recent rightward wrist stroke or directional turn of the fingers."""
    if gesture not in (Gesture.SWIPE_RIGHT, Gesture.SWIPE_DOWN):
        return False
    recent = sequence[-(math.floor(0.550 * sample_rate_hz) + 1):]
    if len(recent) < 5:
        return False
    wrist = recent[:, -2:]
    if gesture == Gesture.SWIPE_RIGHT:
        dx, dy = np.median(wrist[-2:], axis=0) - np.median(wrist[:2], axis=0)
        travel = np.abs(np.diff(wrist[:, 0])).sum()
        if dx >= max(0.06, 1.3 * abs(dy), 0.60 * travel):
            return True
    if np.linalg.norm(np.ptp(wrist, axis=0)) > 0.125:
        return False

    axis = 0 if gesture == Gesture.SWIPE_RIGHT else 1
    points = recent[:, :42].reshape(-1, 21, 2)
    tips = points[:, [8, 12, 16, 20]].mean(axis=1)
    palm = points[:, [5, 9, 13, 17]].mean(axis=1)
    end_direction = np.median((tips - palm)[-2:], axis=0)
    if end_direction[axis] < max(0.12, 0.70 * abs(end_direction[1 - axis])):
        return False
    end = np.median(tips[-2:], axis=0)
    for start in range(len(tips) - 4):
        delta = end - np.median(tips[start:start + 2], axis=0)
        travel = np.abs(np.diff(tips[start:, axis])).sum()
        if delta[axis] >= max(1.20, 1.25 * abs(delta[1 - axis]), 0.65 * travel):
            return True
    return False


def vertical_throw_flick(sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int) -> bool:
    """Check for a quick extension from folded fingers into a vertical Throw."""
    if gesture not in (Gesture.SWIPE_UP, Gesture.SWIPE_DOWN):
        return False
    recent = sequence[-(math.floor(0.450 * sample_rate_hz) + 1):]
    if len(recent) < 5:
        return False
    direction = -1 if gesture == Gesture.SWIPE_UP else 1
    points = recent[:, :42].reshape(-1, 21, 2)
    palm = points[:, [5, 9, 13, 17]]
    middle = points[:, [6, 10, 14, 18]]
    distal = points[:, [7, 11, 15, 19]]
    tips = points[:, [8, 12, 16, 20]]
    reach = tips - palm
    reach_length = np.linalg.norm(reach, axis=2)
    finger_length = (
        np.linalg.norm(middle - palm, axis=2) + np.linalg.norm(distal - middle, axis=2)
        + np.linalg.norm(tips - distal, axis=2)
    )
    straightness = (reach_length / np.maximum(finger_length, 1e-6)).mean(axis=1)
    tip_x, tip_y = reach.mean(axis=1).T
    along = direction * tip_y
    tip_min = 0.70 if direction < 0 else 1.10
    if np.any(along[-2:] < np.maximum(tip_min, 1.3 * np.abs(tip_x[-2:]))) or np.any(straightness[-2:] < 0.92):
        return False
    if direction < 0:
        wrist = recent[:, -2:]
        dx, dy = np.median(wrist[-2:], axis=0) - np.median(wrist[:2], axis=0)
        if dy >= max(0.02, 1.2 * abs(dx)):
            return False
        thumb_reach = np.linalg.norm(points[-2:, 4] - points[-2:, 5], axis=1)
        palm_width = np.linalg.norm(points[-2:, 17] - points[-2:, 5], axis=1)
        if np.any(thumb_reach > 0.88 * palm_width):
            return False
    folded = (reach_length.mean(axis=1) <= 0.66) & (straightness <= 0.76)
    for index in np.flatnonzero(folded[:-3] & folded[1:-2]):
        start = index + 1
        stroke = along[start:]
        progress = float(stroke[-2:].mean() - stroke[0])
        sideways = abs(float(tip_x[-2:].mean() - tip_x[start]))
        wrist = np.linalg.norm(np.ptp(recent[start:, -2:], axis=0))
        if progress >= max(0.80, 1.2 * sideways, 0.68 * np.abs(np.diff(stroke)).sum()) and wrist <= 0.12:
            return True
    return False


def wrist_up_motion(
    sequence: np.ndarray, min_displacement: float, sample_rate_hz: int, *, check_steady: bool = False,
) -> tuple[bool, bool]:
    """Return upward motion and evidence of a stronger, recent wrist rise."""
    if min_displacement == 0 or len(sequence) < 3:
        return False, False
    # Smooth out isolated landmark spikes before comparing positions.
    triplets = np.lib.stride_tricks.sliding_window_view(sequence[:, -2:], 3, axis=0)
    wrist = np.median(triplets, axis=-1)
    min_steps = max(1, math.ceil(0.150 * sample_rate_hz))
    max_steps = min(len(wrist) - 1, math.floor(0.600 * sample_rate_hz))
    upward = False
    if check_steady:
        vertical_path = np.r_[0.0, np.cumsum(np.abs(np.diff(wrist[:, 1])))]
        recent_start = len(wrist) - 1 - math.floor(0.350 * sample_rate_hz)
    for gap in range(min_steps, max_steps + 1):
        dx, dy = (wrist[gap:] - wrist[:-gap]).T
        rise = -dy  # Screen y increases downward.
        moves_up = (rise >= min_displacement) & (rise >= np.abs(dx))
        if check_steady:
            travel = vertical_path[gap:] - vertical_path[:-gap]
            recent = slice(max(0, recent_start - gap), None)
            # Back-and-forth shaking can have a large range with little net rise.
            strong = moves_up & (rise >= 0.07) & (rise >= 0.75 * travel)
            if np.any(strong[recent]):
                return True, True
            moves_up &= rise >= 0.60 * travel
        if np.any(moves_up):
            upward = True
            if not check_steady:
                break
    return upward, False


def _zoom_finger_distances(sequence: np.ndarray) -> np.ndarray:
    points = sequence[:, :42].reshape(-1, 21, 2)
    return np.linalg.norm(points[:, [8, 12]] - points[:, 4:5], axis=2).mean(axis=1)


def pinch_complete(sequence: np.ndarray) -> bool:
    """Check the final thumb gaps in palm units, independent of movement speed."""
    points = sequence[-1, :42].reshape(21, 2)
    index, middle = np.linalg.norm(points[[8, 12]] - points[4], axis=1)
    return bool(index <= 0.32 and middle <= 0.55)


def zoom_aperture_gesture(sequence: np.ndarray, sample_rate_hz: int) -> Gesture | None:
    """Classify a recent thumb–index opening or pinch with little wrist movement."""
    count = math.floor(0.450 * sample_rate_hz) + 1
    if count < 5 or len(sequence) < count:
        return None
    recent = sequence[-count:]
    if np.linalg.norm(np.ptp(recent[:, -2:], axis=0)) > 0.06:
        return None
    points = recent[:, :42].reshape(-1, 21, 2)
    aperture = np.linalg.norm(points[:, 8] - points[:, 4], axis=1)
    edge = max(2, math.ceil(0.100 * sample_rate_hz))
    start, end = np.median(aperture[:edge]), np.median(aperture[-edge:])
    change = end - start
    if abs(change) < max(0.55, 0.65 * np.abs(np.diff(aperture)).sum()):
        return None
    if start <= 0.65 and end >= 0.95:
        return Gesture.ZOOM_IN
    if start >= 0.95 and end <= 0.65:
        return Gesture.ZOOM_OUT
    return None


def zoom_fingers_still(sequence: np.ndarray, sample_rate_hz: int) -> bool:
    """Check for a brief hold at any hand aperture, independently of the predicted class."""
    recent = sequence[-(math.ceil(0.150 * sample_rate_hz) + 1):]
    return len(recent) >= 4 and float(np.ptp(_zoom_finger_distances(recent))) <= 0.12


def zoom_finger_motion(sequence: np.ndarray, *, spreading: bool) -> tuple[bool, bool]:
    """Return directional finger motion and stronger evidence of a steady spread."""
    if len(sequence) < 4:
        return False, False
    distances = _zoom_finger_distances(sequence)
    edge = max(1, len(distances) // 4)
    change = float(np.median(distances[-edge:]) - np.median(distances[:edge]))
    motion = (change if spreading else -change) >= 0.25
    if not spreading or not motion:
        return motion, False

    # A steady spread makes net progress through the window with little backtracking.
    distance_travel = float(np.abs(np.diff(distances)).sum())
    wrist_span = float(np.linalg.norm(np.ptp(sequence[:, -2:], axis=0)))
    return motion, change >= 0.65 * distance_travel and wrist_span <= 0.15


def has_recent_gesture_motion(sequence: np.ndarray, gesture: Gesture, sample_rate_hz: int) -> bool:
    """Look for motion in the latest 350 ms of a potential gesture switch."""
    recent = sequence[-(math.floor(0.350 * sample_rate_hz) + 1):]
    if len(recent) < 4 or gesture == Gesture.BACKGROUND:
        return False
    if gesture in ZOOM_GESTURES:
        motion, _ = zoom_finger_motion(recent, spreading=gesture == Gesture.ZOOM_IN)
        return motion

    wrist = recent[:, -2:]
    dx, dy = np.median(wrist[-2:], axis=0) - np.median(wrist[:2], axis=0)
    along, across = {
        Gesture.SWIPE_LEFT: (-dx, dy), Gesture.SWIPE_RIGHT: (dx, dy),
        Gesture.SWIPE_UP: (-dy, dx), Gesture.SWIPE_DOWN: (dy, dx),
    }[gesture]
    return bool(along >= 0.025 and along >= 1.5 * abs(across))


def _prediction_motion(
    sequence: np.ndarray, label: Gesture, config: ProjectConfig, *, startup_window: bool,
) -> dict[str, bool | Gesture | None]:
    """Return motion signals that apply to the current prediction."""
    sample_rate = config.sample_rate_hz
    motion = {"rightward_motion": wrist_moving_right(sequence, config.right_motion_min_displacement)}
    if label == Gesture.SWIPE_UP:
        motion["upward_motion"], motion["strong_upward_motion"] = wrist_up_motion(
            sequence, config.up_motion_min_displacement, sample_rate,
            check_steady=config.up_motion_confidence_threshold is not None,
        )
    if label in ZOOM_GESTURES:
        motion["zoom_motion"], motion["steady_finger_spread"] = zoom_finger_motion(
            sequence, spreading=label == Gesture.ZOOM_IN,
        )
    if startup_window or config.gesture_switch_stable_ms is not None:
        motion["recent_gesture_motion"] = has_recent_gesture_motion(sequence, label, sample_rate)
    if config.horizontal_after_up_min_displacement is not None:
        motion["clear_horizontal_motion"] = clear_horizontal_wrist_motion(
            sequence, label, sample_rate, config.horizontal_after_up_min_displacement,
        )
    if config.throw_motion_assist and label in (Gesture.SWIPE_RIGHT, Gesture.SWIPE_DOWN):
        motion["throw_motion_supported"] = throw_motion_support(sequence, label, sample_rate)
    if config.throw_motion_assist and label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
        motion["horizontal_flick"] = horizontal_throw_flick(sequence, label, sample_rate)
    if config.throw_motion_assist:
        motion["horizontal_hand_still"] = horizontal_hand_still(sequence, sample_rate)
    if config.throw_motion_assist and not startup_window:
        # The existing directional flick signal also supports low-confidence Throws.
        stroke = label if motion.get("horizontal_flick", False) else horizontal_stroke(sequence, label, sample_rate)
        if compact_horizontal_turn(sequence, label, sample_rate):
            stroke = label
            motion["compact_horizontal_turn"] = True
        if stroke is not None:
            motion["horizontal_stroke"] = stroke
    if config.throw_motion_assist and label in (Gesture.SWIPE_UP, Gesture.SWIPE_DOWN):
        motion["vertical_flick"] = vertical_throw_flick(sequence, label, sample_rate)
    if config.zoom_rearm_hold_ms is not None:
        motion["zoom_fingers_still"] = zoom_fingers_still(sequence, sample_rate)
    return motion


class SequenceBuffer:
    """Sample an observed trajectory onto a fixed grid without future frames.

    push returns [length,44] when a new grid sample leaves enough samples for
    inference. Opt-in startup windows repeat the first sample on the left.
    Short gaps are interpolated once both endpoints arrive.
    Only consecutive valid observations can use the extra time for a late frame.
    """

    def __init__(
        self, length: int = 30, sample_rate_hz: int = 20, max_gap_ms: int = 100,
        *, valid_frame_gap_grace_ms: int = 0, min_samples: int | None = None,
    ):
        if length < 1 or sample_rate_hz <= 0 or max_gap_ms <= 0:
            raise ValueError("Length, sample rate and maximum gap must be positive.")
        if valid_frame_gap_grace_ms < 0:
            raise ValueError("Valid-frame gap grace must be non-negative.")
        if min_samples is not None and (type(min_samples) is not int or not 1 <= min_samples <= length):
            raise ValueError("Minimum samples must be an integer between one and the sequence length.")
        self.length = length
        self.min_samples = length if min_samples is None else min_samples
        self._step_ms = 1000.0 / sample_rate_hz
        self._max_gap_ms = max_gap_ms
        self._valid_frame_gap_grace_ms = valid_frame_gap_grace_ms
        self._samples = deque(maxlen=length)
        self.reset()

    @property
    def size(self) -> int:
        return len(self._samples)

    def reset(self) -> None:
        self._samples.clear()
        self._previous_time = None
        self._previous_vector = None
        self._next_time = None
        self._missed_observation = False

    def bridge_missing(self, timestamp_ms: int | float) -> None:
        """Keep samples across a brief absence; emit only on a new observation."""
        if self._previous_time is None or timestamp_ms - self._previous_time > self._max_gap_ms + 1e-7:
            self.reset()
        else:
            self._missed_observation = True

    def push(self, timestamp_ms: int | float, features) -> np.ndarray | None:
        if features is None:
            self.reset()
            return None
        vector = np.asarray(features, dtype=np.float32)
        if (not math.isfinite(timestamp_ms) or timestamp_ms < 0
                or vector.shape != (44,) or not np.isfinite(vector).all()):
            self.reset()
            raise ValueError("Expected a finite timestamp and 44 finite features.")
        if self._previous_time is not None:
            gap = timestamp_ms - self._previous_time
            if gap <= 0:
                self.reset()
                raise ValueError("Timestamps must be strictly increasing.")
            max_gap_ms = self._max_gap_ms
            if not self._missed_observation:
                max_gap_ms += self._valid_frame_gap_grace_ms
            if gap > max_gap_ms + 1e-7:
                self.reset()

        added = False
        if self._previous_time is None:
            self._samples.append(vector.copy())
            self._next_time = timestamp_ms + self._step_ms
            added = True
        else:
            while self._next_time <= timestamp_ms + 1e-9:
                fraction = (self._next_time - self._previous_time) / (timestamp_ms - self._previous_time)
                sample = self._previous_vector + fraction * (vector - self._previous_vector)
                self._samples.append(sample.astype(np.float32))
                self._next_time += self._step_ms
                added = True
        self._previous_time = timestamp_ms
        self._previous_vector = vector.copy()
        self._missed_observation = False
        if not added or self.size < self.min_samples:
            return None
        sequence = np.stack(self._samples)
        if self.size < self.length:
            padding = np.repeat(sequence[:1], self.length - self.size, axis=0)
            sequence = np.concatenate((padding, sequence))
        return sequence
