import sys

from .config import ProjectConfig
from .labels import Gesture


class GestureGate:
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._clear_candidate()
        self._blocked_until_ms = None
        self._background_since_ms = None
        self._right_release_pending = False
        self._right_release_since_ms = None

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since_ms = 0.0
        self._candidate_count = 0
        self._clear_right_motion()

    def _clear_right_motion(self) -> None:
        self._right_motion_since_ms = 0.0
        self._right_motion_count = 0

    def _observe_right_release(self, label: Gesture | None, rightward_motion: bool,
                               timestamp_ms: float) -> None:
        """Require an observed break in rightward motion before allowing another Right."""
        if not self._right_release_pending:
            return
        if label is None or rightward_motion:
            self._right_release_since_ms = None
        elif self._right_release_since_ms is None:
            self._right_release_since_ms = timestamp_ms
        elif timestamp_ms - self._right_release_since_ms >= self.config.background_ms:
            self._right_release_pending = False
            self._right_release_since_ms = None

    def rejects_up_motion(self, label: Gesture | None, upward_motion: bool) -> bool:
        return label == Gesture.SWIPE_UP and not upward_motion and self.config.up_motion_min_displacement > 0

    def update(
        self, label: Gesture | None, confidence: float, timestamp_ms: float,
        *, stationary_wrist: bool = False, rightward_motion: bool = False, upward_motion: bool = False,
    ) -> Gesture | None:
        self._observe_right_release(label, rightward_motion, timestamp_ms)
        right_supported = (
            not stationary_wrist and label == Gesture.SWIPE_RIGHT and rightward_motion
            and self.config.right_motion_min_displacement > 0
            and self.config.right_motion_confidence_threshold <= confidence <= 1.0
        )
        if stationary_wrist:
            label = Gesture.BACKGROUND
        elif (label is None or self.rejects_up_motion(label, upward_motion)
              or not (right_supported or self.config.confidence_threshold <= confidence <= 1.0)):
            self._clear_candidate()
            self._background_since_ms = None
            return None

        if label == Gesture.BACKGROUND:
            self._clear_candidate()
            if self._blocked_until_ms is not None:
                if self._background_since_ms is None:
                    self._background_since_ms = timestamp_ms
                if (timestamp_ms >= self._blocked_until_ms
                        and timestamp_ms - self._background_since_ms >= self.config.background_ms):
                    self._blocked_until_ms = None
                    self._background_since_ms = None
            return None

        self._background_since_ms = None
        if label == Gesture.SWIPE_RIGHT and self._right_release_pending:
            self._clear_candidate()
            return None
        if (self._blocked_until_ms is not None
                and (timestamp_ms < self._blocked_until_ms or not right_supported)):
            self._clear_candidate()
            return None

        if label != self._candidate:
            self._candidate = label
            self._candidate_since_ms = timestamp_ms
            self._candidate_count = 0

        self._candidate_count += 1
        stable_ms = timestamp_ms - self._candidate_since_ms
        if right_supported:
            if self._right_motion_count == 0:
                self._right_motion_since_ms = timestamp_ms
            self._right_motion_count += 1
        else:
            self._clear_right_motion()
        supported_right_ready = (
            right_supported and self._right_motion_count >= self.config.min_predictions
            and timestamp_ms - self._right_motion_since_ms >= self.config.right_motion_stable_ms
        )
        regular_ready = (
            self._candidate_count >= self.config.min_predictions
            and stable_ms >= self.config.stable_ms
        )
        if regular_ready or supported_right_ready:
            self._blocked_until_ms = timestamp_ms + self.config.cooldown_ms
            if label == Gesture.SWIPE_RIGHT and self.config.right_motion_min_displacement > 0:
                self._right_release_pending = True
                self._right_release_since_ms = None
            self._clear_candidate()
            return label

        return None


def send_gesture_action(gesture: Gesture, scroll_steps: int) -> str:
    import pyautogui

    if gesture == Gesture.SWIPE_LEFT:
        pyautogui.press("left")
        return "PREV SLIDE"

    if gesture == Gesture.SWIPE_RIGHT:
        pyautogui.press("right")
        return "NEXT SLIDE"

    wheel_delta = scroll_steps * 120 if sys.platform == "win32" else scroll_steps

    if gesture == Gesture.SWIPE_UP:
        pyautogui.scroll(wheel_delta)
        return "SCROLL UP"

    if gesture == Gesture.SWIPE_DOWN:
        pyautogui.scroll(-wheel_delta)
        return "SCROLL DOWN"

    raise ValueError(f"No action for {gesture.name}")
