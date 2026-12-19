"""Retain evidence for a Right Throw across a brief tracking interruption."""

import numpy as np


MAX_GAP_MS = 220
MAX_MISSING_FRAMES = 3
MAX_RECOVERY_MS = 800


def _mean_reach(vector: np.ndarray) -> np.ndarray:
    fingers = vector[:42].reshape(21, 2)[5:].reshape(4, 4, 2)
    return (fingers[:, -1] - fingers[:, 0]).mean(axis=0)


class RightRecovery:
    """Identify a rightward rotation from observed poses on both sides of a gap."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last_vector = None
        self._last_ms = None
        self._missing = 0
        self._observed = 0
        self._stroke_start_ms = None
        self._recovered_ms = None

    def push(self, timestamp_ms: float, vector: np.ndarray | None) -> float | None:
        if self._last_ms is not None and timestamp_ms - self._last_ms > MAX_GAP_MS:
            self.reset()
        if vector is None:
            self._missing += 1
            self._stroke_start_ms = None
            if self._missing > MAX_MISSING_FRAMES:
                self.reset()
            return None

        if self._missing:
            if self._observed >= 2:
                start_x, start_y = _mean_reach(self._last_vector)
                end_x, end_y = _mean_reach(vector)
                wrist_dx, wrist_dy = vector[-2:] - self._last_vector[-2:]
                if (start_x <= 0.25 and end_x >= max(1.0, 1.8 * abs(end_y))
                        and end_x - start_x >= max(1.15, 1.65 * abs(end_y - start_y))
                        and -0.025 <= wrist_dx <= 0.10 and abs(wrist_dy) <= 0.045):
                    self._stroke_start_ms = self._last_ms
                    self._recovered_ms = timestamp_ms
            self._observed = 0
            self._missing = 0

        self._last_vector = vector
        self._last_ms = timestamp_ms
        self._observed = min(2, self._observed + 1)
        if self._stroke_start_ms is not None:
            end_x, end_y = _mean_reach(vector)
            if timestamp_ms - self._recovered_ms > MAX_RECOVERY_MS or end_x < max(0.85, 1.5 * abs(end_y)):
                self._stroke_start_ms = None
            elif self._observed >= 2:
                return self._stroke_start_ms
        return None
