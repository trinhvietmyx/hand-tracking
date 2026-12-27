"""Causal short strokes using raw landmarks, independent of the LSTM window."""
from collections import deque
from dataclasses import dataclass
from math import hypot

from .labels import Gesture


@dataclass(frozen=True)
class Pose:
    ms: float
    x: float
    y: float
    reach_x: float
    reach_y: float
    gap: float
    spread: bool
    pinch: bool
    outer: float
    open_hand: bool

    @classmethod
    def from_vector(cls, ms, vector):
        # Local finger reaches are measured in palm lengths, wrist in image units.
        def reach(axis):
            return sum(float(vector[k + axis] - vector[k - 6 + axis]) for k in (16, 24, 32, 40)) / 4

        index, middle = (hypot(vector[k] - vector[8], vector[k+1] - vector[9]) for k in (16, 24))
        return cls(ms, float(vector[42]), float(vector[43]), reach(0), reach(1),
                   (index + middle) / 2, min(index, middle) >= 1.45, max(index, middle) <= .55 and index + middle <= .85,
                   sum(hypot(vector[i]-vector[i-6], vector[i+1]-vector[i-5]) for i in (32,40))/2,
                   hypot(vector[8], vector[9]) >= .98 and hypot(vector[16]-vector[24],vector[17]-vector[25]) <= .42)


class SequenceMotion:
    def __init__(self):
        self.history = deque(maxlen=100)
        self.last = {}
        self.tracked_since = None

    def reset(self):
        self.history.clear()
        self.last.clear()
        self.tracked_since = None

    @property
    def startup(self):
        return bool(self.history and self.history[-1].ms - self.tracked_since < 650)

    def push(self, ms, vector):
        if self.history and (ms <= self.history[-1].ms or ms - self.history[-1].ms > 220):
            self.history.clear()
        if vector is None:
            return None
        if not self.history or ms - self.history[-1].ms > 100:
            self.tracked_since = ms
        end = Pose.from_vector(ms, vector)
        self.history.append(end)
        while ms - self.history[0].ms > 750:
            self.history.popleft()
        if len(self.history) < 5:
            return None
        if ms - self.last.get(Gesture.SWIPE_LEFT, -1e9) >= 850 and self._left(end):
            self.last[Gesture.SWIPE_LEFT] = ms
            return Gesture.SWIPE_LEFT
        if not (end.pinch or (end.spread and end.open_hand)):
            return None
        label = Gesture.ZOOM_IN if end.spread else Gesture.ZOOM_OUT
        # Outside startup only the gate may accept a fresh reversal.
        if ms - self.last.get(label, -1e9) >= 750 and self._zoom(end):
            self.last[label] = ms
            return label
        return None

    def _left(self, end):
        if -end.reach_x < max(1.0, 2.5 * abs(end.reach_y)):
            return False
        # Discard implausibly long fingers caused by a collapsed palm scale.
        if any(hypot(p.reach_x, p.reach_y) > 2.2 for p in self.history if end.ms - p.ms <= 475):
            return False
        held = False
        for p in reversed(self.history):
            age = end.ms - p.ms
            if age > 475:
                break
            if not held:
                if age > 100 or -p.reach_x < max(.85, 1.7 * abs(p.reach_y)):
                    return False
                held = age >= 30
                continue
            if age < 100:
                continue
            dx = p.x - end.x
            if (dx >= max(.09, 1.5 * abs(p.y - end.y)) and dx <= .38
                    and p.reach_x - end.reach_x >= .85 and p.reach_y < -.55 and abs(p.reach_x) <= .50):
                return True
        return False

    def _zoom(self, end):
        # Require distinct held endpoints and a sustained change of both finger gaps.
        previous = end
        travel = 0.0
        destination_ms = None
        origin_ms = None
        for p in reversed(self.history):
            if previous.ms - p.ms > 100 or hypot(p.x - end.x, p.y - end.y) > .085:
                break
            travel += abs(previous.gap - p.gap)
            if destination_ms is None:
                if p.pinch == end.pinch and p.spread == end.spread:
                    previous = p
                    continue
                if end.ms - previous.ms < 45:
                    return False
                destination_ms = previous.ms
            previous = p
            if (p.spread and end.pinch) or (p.pinch and end.spread):
                if origin_ms is None:
                    origin_ms = p.ms
                if origin_ms - p.ms >= 65:
                    if end.spread and sum(q.gap <= .30 for q in self.history
                                          if p.ms <= q.ms <= origin_ms) < 2:
                        return False
                    if end.pinch:
                        # A quick return must complete an observed pinch-spread-pinch cycle.
                        closed = [q.ms for q in self.history if q.ms < p.ms and q.gap <= .60]
                        if (end.gap > .22 or not closed or closed[-1] - closed[0] < 30
                                or max(q.gap for q in self.history) < 1.8):
                            return False
                    return (60 <= destination_ms - origin_ms <= 500
                            and max(end.outer, p.outer) <= .95 and abs(end.outer - p.outer) <= .35
                            and abs(p.gap - end.gap) >= max(1.35, .70 * travel))
            else:
                origin_ms = None
        return False
