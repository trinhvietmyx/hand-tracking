"""Track a folded hand extending downward on the camera timeline."""

from dataclasses import dataclass
from math import hypot

import numpy as np


MAX_TRACKING_GAP_MS = 150
FOLD_HOLD_MS = 40
EXTENSION_HOLD_MS = 35
STRONG_EXTENSION_HOLD_MS = 85
MAX_STROKE_MS = 520
MAX_EVIDENCE_MS = 420
FOLD_DOWN_REACH = 0.73
DOWN_EXTENSION = 1.28
STRONG_DOWN_EXTENSION = 1.74
DOWN_EXCURSION = 0.84
RETRACTION_DROP = 0.38


@dataclass(frozen=True)
class DownPose:
    timestamp_ms: float
    x: float
    y: float
    wrist_x: float
    wrist_y: float
    folded: bool
    clearly_folded: bool
    extended: bool
    strongly_extended: bool


class DownFlickStream:
    """Keep evidence of a fresh extension only while the fingers stay extended."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._previous = None
        self._folded_since = None
        self._extension_since = None
        self._origin = None
        self._travel = 0.0
        self._evidence_until = None
        self._peak_extension = None
        self._strong_since = None
        self._ambiguous_frame = False
        self.returning = False
        self.strong = False

    def push(self, timestamp_ms: float, vector: np.ndarray | None, *, ambiguous_hand: bool = False) -> bool:
        self.returning = False
        self.strong = False
        previous = self._previous
        if previous is not None and timestamp_ms - previous.timestamp_ms > MAX_TRACKING_GAP_MS:
            self.reset()
            previous = None
        if vector is None:
            self._strong_since = None
            if ambiguous_hand and not self._ambiguous_frame and self._extension_since is not None:
                self._ambiguous_frame = True
            elif ambiguous_hand or self._ambiguous_frame:
                self.reset()
            return False

        points = vector[:42].reshape(21, 2)
        fingers = points[5:21].reshape(4, 4, 2)
        reach = fingers[:, -1] - fingers[:, 0]
        lengths = np.linalg.norm(reach, axis=1)
        path = np.linalg.norm(np.diff(fingers, axis=1), axis=2).sum(axis=1)
        straightness = float((lengths / np.maximum(path, 1e-6)).mean())
        thumb_reach = float(np.linalg.norm(points[4] - points[5]))
        palm_width = float(np.linalg.norm(points[17] - points[5]))
        x, y = reach.mean(axis=0)
        mean_reach = lengths.mean()
        pose = DownPose(
            timestamp_ms, float(x), float(y), float(vector[-2]), float(vector[-1]),
            folded=mean_reach <= 0.75 and straightness <= 0.84 and y <= FOLD_DOWN_REACH,
            clearly_folded=mean_reach <= 0.68 and straightness <= 0.76 and y <= 0.64,
            extended=(y >= max(DOWN_EXTENSION, 1.4 * abs(x)) and straightness >= 0.91
                      and np.count_nonzero(reach[:, 1] >= 1.02) >= 3
                      and thumb_reach <= 1.05 * palm_width),
            strongly_extended=(y >= STRONG_DOWN_EXTENSION and straightness >= 0.96 and reach[:, 1].min() >= 1.12),
        )
        if self._ambiguous_frame:
            # Bridge one untracked frame only if the same extension continues nearby.
            if (not pose.extended or hypot(pose.wrist_x - previous.wrist_x, pose.wrist_y - previous.wrist_y) > 0.045
                    or hypot(pose.x - previous.x, pose.y - previous.y) > 0.45):
                self.reset()
                previous = None
            self._ambiguous_frame = False
        self._previous = pose
        if pose.extended and pose.strongly_extended:
            if self._strong_since is None:
                self._strong_since = timestamp_ms
        else:
            self._strong_since = None

        if self._evidence_until is not None:
            if pose.extended and pose.y >= self._peak_extension - RETRACTION_DROP and timestamp_ms <= self._evidence_until:
                self._peak_extension = max(self._peak_extension, pose.y)
                return self._report_extension(timestamp_ms)
            self._evidence_until = None

        # This is deliberately limited to a downward-facing hand. A clean
        # upward flick is still eligible when coming out of a Down stroke.
        self.returning = pose.y >= 0.0 and (
            not pose.extended or (
                previous is not None and self._peak_extension is not None
                and pose.y < self._peak_extension - RETRACTION_DROP and pose.y < previous.y
            )
        )
        if pose.folded:
            if self._folded_since is None:
                self._folded_since = timestamp_ms
            self._origin = None
            self._extension_since = None
            self._peak_extension = None
            return False

        if self._folded_since is not None:
            if previous.clearly_folded or previous.timestamp_ms - self._folded_since >= FOLD_HOLD_MS:
                self._origin = previous
                self._travel = 0.0
            self._folded_since = None
        origin = self._origin
        if origin is None:
            return False
        dx, dy = pose.wrist_x - origin.wrist_x, pose.wrist_y - origin.wrist_y
        # Rotating the fingers sharply down can lift the wrist above the palm.
        lifted_wrist = pose.extended and pose.strongly_extended and abs(dx) <= 0.075 and -0.18 <= dy < 0
        if (timestamp_ms - origin.timestamp_ms > MAX_STROKE_MS
                or (hypot(dx, dy) > 0.10 and not lifted_wrist)):
            self._origin = None
            self._extension_since = None
            return False

        self._travel += abs(pose.y - previous.y)
        if not pose.extended:
            self._extension_since = None
            # Start measuring again if the fingers returned to the folded reach.
            if pose.y <= min(FOLD_DOWN_REACH, origin.y + 0.15):
                self._origin = pose
                self._travel = 0.0
            return False
        if self._extension_since is None:
            self._extension_since = timestamp_ms
            return False
        if timestamp_ms - self._extension_since < EXTENSION_HOLD_MS:
            return False
        # A strong extension can settle below its first peak while still pointing down.
        sustained = self._strong_since is not None and timestamp_ms - self._strong_since >= STRONG_EXTENSION_HOLD_MS
        progress = 0.55 if sustained else 0.66
        if pose.y - origin.y < max(DOWN_EXCURSION, 1.2 * abs(pose.x - origin.x), progress * self._travel):
            self.returning = True
            return False
        self._origin = None
        self._extension_since = None
        self._evidence_until = timestamp_ms + MAX_EVIDENCE_MS
        self._peak_extension = pose.y
        self.returning = False
        return self._report_extension(timestamp_ms)

    def _report_extension(self, timestamp_ms: float) -> bool:
        self.strong = self._strong_since is not None and timestamp_ms - self._strong_since >= STRONG_EXTENSION_HOLD_MS
        return True
