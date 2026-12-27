"""Recognize deliberate thumb-to-finger motion on the raw camera timeline."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from .labels import Gesture


MAX_FRAME_GAP_MS = 110
POSE_HOLD_MS = 65
END_HOLD_MS = 35
MAX_TRANSITION_MS = 525
MAX_PAUSED_PINCH_MS = 900
MAX_OPENING_MS = 1550
MIN_PINCH_MOVEMENT_MS = 90
PINCH_AFTER_SPREAD_MS = 750
MAX_RETURN_PINCH_MIDDLE_GAP = 0.38
MAX_SPREAD_BEFORE_PINCH_MS = 5000
MAX_PINCH_FROM_UNCONFIRMED_SPREAD_MS = 180
MAX_WRIST_TRAVEL = 0.040
MAX_OTHER_FINGER_MOTION_RATIO = 0.55
MAX_PINCH_OTHER_FINGER_MOTION_RATIO = 0.48
MIN_OUTER_FINGER_FOLD = 0.24
OUTER_FINGER_FOLD_FRACTION = 0.40
MAX_PINCHED_MIDDLE_GAP = 0.46
RING_EXTENSION = 0.96
COMPACT_SPREAD_MOVEMENT_MS = 200
COMPACT_SPREAD_START_GAP = 0.20


@dataclass
class FingerSample:
    timestamp_ms: float
    index_gap: float
    middle_gap: float
    wrist_x: float
    wrist_y: float
    fingertips: np.ndarray
    outer_finger_reach: float

    @property
    def aperture(self) -> float:
        return (self.index_gap + self.middle_gap) / 2


@dataclass
class FingerTransition:
    origin: FingerSample
    direction: int
    travel: float
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    from_unconfirmed_spread: bool = False

    def extend(self, sample: FingerSample, previous: FingerSample) -> None:
        self.travel += abs(sample.aperture - previous.aperture)
        self.min_x = min(self.min_x, sample.wrist_x)
        self.max_x = max(self.max_x, sample.wrist_x)
        self.min_y = min(self.min_y, sample.wrist_y)
        self.max_y = max(self.max_y, sample.wrist_y)


class FingerVolumeStream:
    """Recognize a pinch or spread directly from consecutive tracked hand poses."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._pose = 0
        self._pose_since_ms = 0.0
        self._transition = None
        self._last_spread_ms = float("-inf")

    def reset_for_control_toggle(self, timestamp_ms: float) -> None:
        # Keep a recent resting pose so a motion starting on the F8 frame can be seen.
        # A stroke that was already underway must never finish as a command after F8.
        if (self._previous is None or not self._pose or self._transition is not None
                or timestamp_ms - self._previous.timestamp_ms > MAX_FRAME_GAP_MS):
            self.reset()

    def push(self, timestamp_ms: float, vector: np.ndarray | None) -> Gesture | None:
        if vector is None:
            self.reset()
            return None
        previous = self._previous
        if previous is not None and timestamp_ms - previous.timestamp_ms > MAX_FRAME_GAP_MS:
            self.reset()
            previous = None

        points = vector[:42].reshape(21, 2)
        outer_finger_reach = float(np.linalg.norm(points[[16, 20]] - points[[13, 17]], axis=1).sum())
        sample = FingerSample(timestamp_ms, hypot(vector[16] - vector[8], vector[17] - vector[9]),
                              hypot(vector[24] - vector[8], vector[25] - vector[9]),
                              float(vector[-2]), float(vector[-1]),
                              points[[4, 8, 12, 16, 20]], outer_finger_reach)
        pose = 0
        still_pinched = self._pose == -1 and sample.index_gap <= 0.32 and sample.aperture <= 0.43
        still_spread = self._pose == 1 and sample.index_gap >= 1.12 and sample.aperture >= 1.00
        if still_pinched or (sample.index_gap <= 0.26 and sample.aperture <= 0.38):
            pose = -1
        elif still_spread or (sample.index_gap >= 1.20 and sample.aperture >= 1.10):
            pose = 1

        gesture = self._advance(sample, previous, pose)
        if pose != self._pose:
            self._pose = pose
            self._pose_since_ms = timestamp_ms
        self._previous = sample
        return gesture

    def _advance(self, sample: FingerSample, previous: FingerSample | None, pose: int) -> Gesture | None:
        if previous is None:
            return None
        transition = self._transition
        timestamp = sample.timestamp_ms
        starting_pinch = self._pose == 1 and pose != 1 and timestamp - self._pose_since_ms >= POSE_HOLD_MS
        from_unconfirmed_spread = starting_pinch and transition is not None and transition.direction > 0
        if from_unconfirmed_spread:
            # The spread may have settled without confirming. A fresh pinch still has an origin.
            transition = None
        if transition is None:
            if self._pose and pose != self._pose and timestamp - self._pose_since_ms >= POSE_HOLD_MS:
                transition = FingerTransition(previous, -self._pose, 0.0,
                                              previous.wrist_x, previous.wrist_x,
                                              previous.wrist_y, previous.wrist_y,
                                              from_unconfirmed_spread=from_unconfirmed_spread)
                transition.extend(sample, previous)
                self._transition = transition
            return None

        transition.extend(sample, previous)
        origin, direction = transition.origin, transition.direction
        opening_from_pinch = direction > 0 and origin.aperture <= 0.40
        time_limit = MAX_OPENING_MS if opening_from_pinch else MAX_TRANSITION_MS
        if direction < 0 and origin.timestamp_ms - self._last_spread_ms >= PINCH_AFTER_SPREAD_MS:
            time_limit = MAX_PAUSED_PINCH_MS
        if transition.from_unconfirmed_spread:
            time_limit = MAX_PINCH_FROM_UNCONFIRMED_SPREAD_MS
        at_destination = pose == direction == self._pose
        motion_ms = (self._pose_since_ms if at_destination else timestamp) - origin.timestamp_ms
        wrist_travel = hypot(transition.max_x - transition.min_x, transition.max_y - transition.min_y)
        if (pose == -direction or motion_ms > time_limit or wrist_travel > MAX_WRIST_TRAVEL
                or timestamp - origin.timestamp_ms > time_limit + END_HOLD_MS + MAX_FRAME_GAP_MS):
            self._transition = None
            return None
        if (direction < 0 and pose == -1 and not at_destination
                and origin.timestamp_ms - self._last_spread_ms < PINCH_AFTER_SPREAD_MS
                and sample.middle_gap > MAX_RETURN_PINCH_MIDDLE_GAP):
            self._transition = None
            return None
        if not at_destination or timestamp - self._pose_since_ms < END_HOLD_MS:
            return None
        if direction < 0 and motion_ms < MIN_PINCH_MOVEMENT_MS:
            self._transition = None
            return None
        if direction < 0 and sample.middle_gap > MAX_PINCHED_MIDDLE_GAP:
            return None
        paused_pinch = direction < 0 and motion_ms > MAX_TRANSITION_MS
        if paused_pinch and (max(sample.index_gap, sample.middle_gap) > 0.22 or wrist_travel > 0.020):
            return None
        fold_limit = max(MIN_OUTER_FINGER_FOLD, OUTER_FINGER_FOLD_FRACTION * origin.outer_finger_reach)
        if paused_pinch and origin.outer_finger_reach <= 0.75:
            # Fingers already curled at the start can settle during a long pinch.
            fold_limit = max(fold_limit, 0.30)
        if direction < 0 and origin.outer_finger_reach - sample.outer_finger_reach >= fold_limit:
            # Closing the whole hand can resemble a pinch even with a steady wrist.
            self._transition = None
            return None
        # A gradual spread can accumulate fingertip jitter along a longer path.
        # Require a steadier wrist for that case.
        gradual_opening = opening_from_pinch and motion_ms > MAX_TRANSITION_MS
        if gradual_opening and wrist_travel > 0.032:
            return None
        progress = 0.50 if gradual_opening else 0.75
        change = direction * (sample.aperture - origin.aperture)
        finger_change = min(direction * (sample.index_gap - origin.index_gap),
                            direction * (sample.middle_gap - origin.middle_gap))
        if change < max(0.60, progress * transition.travel) or finger_change < 0.40:
            return None
        # Reject hand turns and whole-hand closing that move the other fingers as far.
        movement = np.linalg.norm(sample.fingertips - origin.fingertips, axis=1)
        other_finger_limit = MAX_OTHER_FINGER_MOTION_RATIO
        if direction < 0:
            # Allow some adjacent finger movement after a confirmed spread and hold.
            spread_age = origin.timestamp_ms - self._last_spread_ms
            tight_pinch = (PINCH_AFTER_SPREAD_MS <= spread_age <= MAX_SPREAD_BEFORE_PINCH_MS
                           and max(sample.index_gap, sample.middle_gap) <= 0.20
                           and wrist_travel <= 0.020 and change >= 0.85 * transition.travel)
            if not tight_pinch:
                other_finger_limit = MAX_PINCH_OTHER_FINGER_MOTION_RATIO
        if movement[3:].mean() > other_finger_limit * movement[:3].mean():
            return None
        # A spread with the ring finger still extended is distinct from making or
        # releasing a fist. A compact spread can also start from a close pinch.
        spread = sample if direction > 0 else origin
        compact_spread = (
            direction > 0 and motion_ms >= COMPACT_SPREAD_MOVEMENT_MS
            and origin.index_gap <= COMPACT_SPREAD_START_GAP
        )
        if not compact_spread and np.linalg.norm(spread.fingertips[3]) < RING_EXTENSION:
            return None
        self._transition = None
        if direction < 0:
            return Gesture.ZOOM_OUT
        self._last_spread_ms = timestamp
        return Gesture.ZOOM_IN
