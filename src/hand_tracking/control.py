import sys

from .config import ProjectConfig
from .labels import Gesture, ZOOM_GESTURES


UP_MOTION_STABLE_MS = 90
RIGHT_THROW_ASSIST_CONFIDENCE = 0.86
RIGHT_THROW_CONFIRM_CONFIDENCE = 0.95
HORIZONTAL_FLICK_CONFIDENCE = 0.97
HORIZONTAL_FLICK_STABLE_MS = 50
# Two directed samples on the 20 Hz grid can arrive 46-47 ms apart on Windows.
HORIZONTAL_STROKE_STABLE_MS = 45
HORIZONTAL_TURN_CONFIDENCE = 0.80
COMPACT_HORIZONTAL_TURN_CONFIDENCE = 0.50
LEFT_TURN_ONSET_CONFIDENCE = 0.45
RIGHT_FLICK_STROKE_CONFIDENCE = 0.45
HORIZONTAL_RETURN_GUARD_MS = 2000
HORIZONTAL_RELEASE_MS = 200
DOWN_THROW_ASSIST_CONFIDENCE = 0.70
VERTICAL_FLICK_CONFIDENCE = 0.91
REARMED_DOWN_FLICK_CONFIDENCE = 0.94
VERTICAL_FLICK_REPEAT_MS = 650
DOWN_FLICK_MIN_INTERVAL_MS = 500
DOWN_AFTER_UP_GUARD_MS = 1200
DOWN_FLICK_REPEAT_WINDOW_MS = 3400
DOWN_FLICK_CONFIDENCE = 0.53
GESTURE_SWITCH_DELAY_MS = 350
GESTURE_SWITCH_ONSET_LIMIT_MS = 500
LATE_THROW_SWITCH_ONSET_LIMIT_MS = 1450
LATE_ZOOM_SWITCH_ONSET_LIMIT_MS = 950
LATE_ZOOM_SWITCH_STABLE_MS = 150
LATE_SWITCH_MOTION_GRACE_MS = 75
RECENT_GESTURE_MOTION_GRACE_MS = 100
ZOOM_APERTURE_TIMEOUT_MS = 10_000
FINGER_VOLUME_REVERSE_MS = 250


class GestureGate:
    def __init__(self, config: ProjectConfig):
        self.config = config
        self._rules = {Gesture[name]: rule for name, rule in
                       (getattr(config, "gesture_gate", None) or {}).items()}
        self._zoom_out_ema_alpha = getattr(config, "zoom_out_confidence_ema_alpha", None)
        self._zoom_reacquire_ms = getattr(config, "zoom_reacquire_ms", None)
        self._zoom_aperture_enabled = getattr(config, "zoom_aperture_fallback", False)
        self._horizontal_after_up_enabled = getattr(config, "horizontal_after_up_min_displacement", None) is not None
        self._throw_motion_assist = getattr(config, "throw_motion_assist", False)
        self.reset()

    def reset(self) -> None:
        self._clear_candidate()
        self._stroke = None
        self._stroke_since_ms = 0.0
        self._horizontal_released = True
        self._horizontal_still_since_ms = None
        self.confirmed_from_stroke = False
        self.confirmed_from_right_recovery = False
        self._blocked_until_ms = None
        self._last_confirmed = None
        self._last_confirmed_at_ms = float("-inf")
        self._background_since_ms = None
        self._right_release_pending = False
        self._right_release_since_ms = None
        self._vertical_release_pending = None
        self._vertical_release_since_ms = None
        self._last_zoom = None
        self._zoom_hold_since_ms = None
        self._zoom_reverse_ready = False
        self._zoom_out_confidence_ema = None
        self._hand_absent_since_ms = None
        self._zoom_reacquired_after_throw = False
        self._aperture_zoom_label = None
        self._aperture_deadline_ms = 0.0
        self.confirmed_from_aperture = False
        self.confirmed_horizontal_after_up = False

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_since_ms = 0.0
        self._candidate_count = 0
        self._clear_candidate_motion()
        self._clear_right_motion()

    def _clear_candidate_motion(self) -> None:
        self._candidate_motion_at = float("-inf")
        self._candidate_motion_count = 0
        self._candidate_horizontal_motion_at = float("-inf")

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

    def _observe_vertical_release(self, label: Gesture | None, supported_motion: bool,
                                  timestamp_ms: float) -> None:
        """Require a tracked break before repeating a vertical stroke."""
        if self._vertical_release_pending is None:
            return
        if label is None or (label == self._vertical_release_pending and supported_motion):
            self._vertical_release_since_ms = None
        elif self._vertical_release_since_ms is None:
            self._vertical_release_since_ms = timestamp_ms
        elif timestamp_ms - self._vertical_release_since_ms >= self.config.background_ms:
            self._vertical_release_pending = None
            self._vertical_release_since_ms = None

    def allows_startup_prediction(self, label: Gesture | None, confidence: float, recent_motion: bool) -> bool:
        threshold = max(self.config.startup_confidence_threshold,
                        self._rules.get(label, {}).get("confidence_threshold", self.config.confidence_threshold))
        return label in (None, Gesture.BACKGROUND) or (recent_motion and threshold <= confidence <= 1.0)

    def zoom_reverse_needs_hold(self, label: Gesture | None) -> bool:
        return self._is_reverse_zoom(label) and not self._zoom_reverse_ready

    def confirm_sequence_motion(self, label: Gesture, timestamp_ms: float, *, startup: bool):
        """Accept a held short stroke, never a bare change of predicted label."""
        if not getattr(self.config, "sequence_motion", False):
            return None
        age = timestamp_ms - self._last_confirmed_at_ms
        if label == Gesture.SWIPE_LEFT:
            if age < self.config.cooldown_ms or (
                self._last_confirmed in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
                and not self._horizontal_released and age < HORIZONTAL_RETURN_GUARD_MS
            ):
                return None
        elif label in ZOOM_GESTURES:
            reverse = (self._last_confirmed in ZOOM_GESTURES and self._last_confirmed != label
                       and 300 <= age <= self.config.cooldown_ms)
            if not reverse and not (startup and label == Gesture.ZOOM_IN and age >= 1500):
                return None
        else:
            return None
        return self._confirm(label, timestamp_ms)

    def confirm_finger_volume(self, label: Gesture, timestamp_ms: float) -> Gesture | None:
        if label not in ZOOM_GESTURES:
            return None
        if self._blocked_until_ms is not None and timestamp_ms < self._blocked_until_ms:
            last_confirmation_ms = self._blocked_until_ms - self.config.cooldown_ms
            is_fresh_reverse = (self._last_confirmed in ZOOM_GESTURES and self._last_confirmed != label
                                and timestamp_ms - last_confirmation_ms >= FINGER_VOLUME_REVERSE_MS)
            if not is_fresh_reverse:
                return None
        return self._confirm(label, timestamp_ms)

    def confirm_down_flick(self, timestamp_ms: float, prediction: tuple[Gesture, float] | None, *,
                           strong: bool = False) -> Gesture | None:
        elapsed_ms = timestamp_ms - self._last_confirmed_at_ms
        if elapsed_ms < DOWN_FLICK_MIN_INTERVAL_MS:
            return None
        if self._down_may_be_up_return(timestamp_ms, strong):
            return None
        recent_down = self._last_confirmed == Gesture.SWIPE_DOWN and elapsed_ms <= DOWN_FLICK_REPEAT_WINDOW_MS
        model_agrees = (
            prediction is not None and prediction[0] == Gesture.SWIPE_DOWN
            and DOWN_FLICK_CONFIDENCE <= prediction[1] <= 1.0
        )
        if recent_down or (elapsed_ms >= self.config.cooldown_ms and (strong or model_agrees)):
            return self._confirm(Gesture.SWIPE_DOWN, timestamp_ms)
        return None

    def _down_may_be_up_return(self, timestamp_ms: float, strong_down_flick: bool) -> bool:
        return (self._throw_motion_assist and self._last_confirmed == Gesture.SWIPE_UP
                and timestamp_ms - self._last_confirmed_at_ms < DOWN_AFTER_UP_GUARD_MS
                and not strong_down_flick)

    def _confirm(self, label: Gesture, timestamp_ms: float, *, from_aperture: bool = False,
                 horizontal_after_up: bool = False, right_assisted: bool = False) -> Gesture:
        self._stroke = None
        if label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT):
            self._horizontal_released = False
            self._horizontal_still_since_ms = None
        expected_zoom = self.aperture_zoom_expected(timestamp_ms)
        self._blocked_until_ms = timestamp_ms + self.config.cooldown_ms
        self._last_confirmed = label
        self._last_confirmed_at_ms = timestamp_ms
        self._zoom_reacquired_after_throw = False
        self.confirmed_from_aperture = from_aperture
        self.confirmed_horizontal_after_up = horizontal_after_up
        self._aperture_zoom_label = None
        if label == Gesture.ZOOM_IN and expected_zoom == Gesture.ZOOM_IN:
            self._aperture_zoom_label = Gesture.ZOOM_OUT
            self._aperture_deadline_ms = timestamp_ms + ZOOM_APERTURE_TIMEOUT_MS
        if label in ZOOM_GESTURES and self.config.zoom_rearm_hold_ms is not None:
            self._last_zoom = label
            self._zoom_hold_since_ms = None
            self._zoom_reverse_ready = False
        if label == Gesture.SWIPE_RIGHT and (self.config.right_motion_min_displacement > 0 or right_assisted):
            self._right_release_pending = True
            self._right_release_since_ms = None
        if label in (Gesture.SWIPE_DOWN, Gesture.SWIPE_UP) and self._throw_motion_assist:
            self._vertical_release_pending = label
            self._vertical_release_since_ms = None
        self._clear_candidate()
        return label

    def _is_reverse_zoom(self, label: Gesture | None) -> bool:
        return self._last_zoom is not None and label in ZOOM_GESTURES and label != self._last_zoom

    def _observe_zoom_hold(self, label: Gesture | None, fingers_still: bool | None, timestamp_ms: float) -> None:
        if self._last_zoom is None:
            return
        if label is None:
            self._zoom_hold_since_ms = None
            self._zoom_reverse_ready = False
        elif not self._zoom_reverse_ready:
            if not fingers_still:
                self._zoom_hold_since_ms = None
            elif self._zoom_hold_since_ms is None:
                self._zoom_hold_since_ms = timestamp_ms
            elif timestamp_ms - self._zoom_hold_since_ms >= self.config.zoom_rearm_hold_ms:
                self._zoom_reverse_ready = True

    def _motion_is_recent(self, timestamp_ms: float) -> bool:
        return timestamp_ms - self._candidate_motion_at <= RECENT_GESTURE_MOTION_GRACE_MS

    def observe_hand_presence(self, timestamp_ms: float, *, no_hand: bool) -> None:
        """Rearm a fresh sequence after a sustained absence."""
        if self._zoom_reacquire_ms is None:
            return
        if no_hand:
            if self._hand_absent_since_ms is None:
                self._hand_absent_since_ms = timestamp_ms
            return
        reacquired = (self._hand_absent_since_ms is not None
                      and timestamp_ms - self._hand_absent_since_ms >= self._zoom_reacquire_ms)
        if (reacquired and getattr(self.config, "sequence_motion", False)
                and self._last_confirmed in ZOOM_GESTURES
                and timestamp_ms - self._last_confirmed_at_ms >= self.config.cooldown_ms):
            self._blocked_until_ms = None
            self._last_zoom = None
            self._zoom_hold_since_ms = None
            self._zoom_reverse_ready = False
            self._aperture_zoom_label = None
            self._clear_candidate()
        elif (reacquired and self._blocked_until_ms is not None and timestamp_ms >= self._blocked_until_ms
              and self._last_confirmed not in ZOOM_GESTURES):
            self._zoom_reacquired_after_throw = True
            if self._zoom_aperture_enabled:
                self._aperture_zoom_label = Gesture.ZOOM_IN
                self._aperture_deadline_ms = timestamp_ms + ZOOM_APERTURE_TIMEOUT_MS
        self._hand_absent_since_ms = None

    def aperture_zoom_expected(self, timestamp_ms: float) -> Gesture | None:
        if timestamp_ms <= self._aperture_deadline_ms:
            return self._aperture_zoom_label
        return None

    def _gate_confidence(self, label: Gesture | None, confidence: float) -> float:
        alpha = self._zoom_out_ema_alpha
        if alpha is None:
            return confidence
        if label != Gesture.ZOOM_OUT or not 0.0 <= confidence <= 1.0:
            self._zoom_out_confidence_ema = None
            return confidence
        previous = self._zoom_out_confidence_ema
        self._zoom_out_confidence_ema = (
            confidence if previous is None else alpha * confidence + (1.0 - alpha) * previous
        )
        # Require both the current score and the smoothed score to pass the gate.
        return min(confidence, self._zoom_out_confidence_ema)

    def _switch_is_ready(
        self, label: Gesture, timestamp_ms: float, stable_ms: float, switch_stable_ms: int,
        recent_gesture_motion: bool, blocked_until_ms: float,
    ) -> bool:
        last_confirmed_ms = blocked_until_ms - self.config.cooldown_ms
        onset_delay = self._candidate_since_ms - last_confirmed_ms
        if onset_delay <= GESTURE_SWITCH_ONSET_LIMIT_MS:
            return (timestamp_ms >= last_confirmed_ms + min(GESTURE_SWITCH_DELAY_MS, self.config.cooldown_ms)
                    and stable_ms >= switch_stable_ms and recent_gesture_motion)

        motion_predictions = self.config.late_switch_motion_predictions
        if motion_predictions is None:
            return False
        if label in ZOOM_GESTURES:
            onset_limit = LATE_ZOOM_SWITCH_ONSET_LIMIT_MS
            switch_stable_ms = max(switch_stable_ms, LATE_ZOOM_SWITCH_STABLE_MS)
        else:
            onset_limit = LATE_THROW_SWITCH_ONSET_LIMIT_MS
        return (onset_delay <= onset_limit and stable_ms >= switch_stable_ms
                and self._candidate_motion_count >= motion_predictions
                and timestamp_ms - self._candidate_motion_at <= LATE_SWITCH_MOTION_GRACE_MS)

    def _stroke_ready(self, stroke: Gesture | None, timestamp_ms: float) -> bool:
        if stroke != self._stroke:
            self._stroke = stroke
            self._stroke_since_ms = timestamp_ms
            return False
        if stroke is None or timestamp_ms - self._stroke_since_ms < HORIZONTAL_STROKE_STABLE_MS:
            return False
        # A return that started during cooldown must not fire when cooldown expires.
        if self._stroke_since_ms < self._last_confirmed_at_ms + self.config.cooldown_ms:
            return False
        if stroke == Gesture.SWIPE_RIGHT and self._right_release_pending:
            return False
        return (stroke != self._last_confirmed or self._blocked_until_ms is None
                or self._horizontal_released)

    def _observe_horizontal_release(self, hand_still: bool | None, timestamp_ms: float) -> None:
        if self._horizontal_released:
            return
        if not hand_still:
            self._horizontal_still_since_ms = None
        elif self._horizontal_still_since_ms is None:
            self._horizontal_still_since_ms = timestamp_ms
        elif timestamp_ms - self._horizontal_still_since_ms >= HORIZONTAL_RELEASE_MS:
            self._horizontal_released = True

    def update(
        self, label: Gesture | None, confidence: float, timestamp_ms: float,
        *, stationary_wrist: bool = False, rightward_motion: bool = False, upward_motion: bool = False,
        zoom_motion: bool = False, steady_finger_spread: bool = False,
        recent_gesture_motion: bool = False, strong_upward_motion: bool = False,
        zoom_fingers_still: bool | None = None, aperture_zoom: Gesture | None = None,
        clear_horizontal_motion: bool = False, throw_motion_supported: bool = False, startup_window: bool = False,
        horizontal_flick: bool = False, vertical_flick: bool = False, down_return: bool = False,
        strong_down_flick: bool = False,
        horizontal_stroke: Gesture | None = None,
        horizontal_hand_still: bool | None = None,
        compact_horizontal_turn: bool = False,
        right_recovery_started_ms: float | None = None,
        pinch_complete: bool = True,
    ) -> Gesture | None:
        recovered_right = (
            self._throw_motion_assist and label == Gesture.SWIPE_RIGHT
            and self.config.right_motion_confidence_threshold <= confidence <= 1.0
            and right_recovery_started_ms is not None
            and right_recovery_started_ms >= self._last_confirmed_at_ms + self.config.cooldown_ms
        )
        if startup_window:
            aperture_zoom = None
            if not self.allows_startup_prediction(label, confidence, recent_gesture_motion):
                label, confidence = None, 0.0
                stationary_wrist, rightward_motion, zoom_fingers_still = False, False, None
        confidence = self._gate_confidence(label, confidence)
        motion_assisted = self._throw_motion_assist and throw_motion_supported
        fast_horizontal = (self._throw_motion_assist and horizontal_flick
                           and label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
                           and HORIZONTAL_FLICK_CONFIDENCE <= confidence <= 1.0)
        right_assisted = (label == Gesture.SWIPE_RIGHT and
                          (fast_horizontal or (motion_assisted and RIGHT_THROW_ASSIST_CONFIDENCE <= confidence <= 1.0)))
        down_assisted = (motion_assisted and label == Gesture.SWIPE_DOWN
                         and DOWN_THROW_ASSIST_CONFIDENCE <= confidence <= 1.0)
        vertical_assisted = (
            self._throw_motion_assist and vertical_flick and VERTICAL_FLICK_CONFIDENCE <= confidence <= 1.0
            and label in (Gesture.SWIPE_UP, Gesture.SWIPE_DOWN)
        )
        self._observe_right_release(
            label, rightward_motion or right_assisted or horizontal_stroke == Gesture.SWIPE_RIGHT, timestamp_ms,
        )
        self._observe_vertical_release(
            label, not down_return and (down_assisted or vertical_assisted or upward_motion), timestamp_ms,
        )
        self._observe_zoom_hold(label, zoom_fingers_still, timestamp_ms)
        self.confirmed_from_aperture = False
        self.confirmed_horizontal_after_up = False
        self.confirmed_from_stroke = False
        self.confirmed_from_right_recovery = False
        self._observe_horizontal_release(horizontal_hand_still, timestamp_ms)
        # A recent opposite sweep can be the hand returning from the last Throw.
        # Require a tracked rest or fingers pointing along a fresh horizontal flick.
        horizontal_return_pending = (
            self._throw_motion_assist and horizontal_hand_still is not None
            and self._last_confirmed in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
            and timestamp_ms - self._last_confirmed_at_ms < HORIZONTAL_RETURN_GUARD_MS
            and not self._horizontal_released
        )
        returning = horizontal_return_pending and not horizontal_flick
        if returning:
            if horizontal_stroke != self._last_confirmed:
                horizontal_stroke = None
            if label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT) and label != self._last_confirmed:
                self._clear_candidate()
                self._stroke = None
                return None
        stroke_threshold = COMPACT_HORIZONTAL_TURN_CONFIDENCE if compact_horizontal_turn else HORIZONTAL_TURN_CONFIDENCE
        if (label == Gesture.SWIPE_RIGHT and horizontal_flick and motion_assisted
                and horizontal_hand_still is False and not horizontal_return_pending):
            stroke_threshold = RIGHT_FLICK_STROKE_CONFIDENCE
        model_agrees = label == horizontal_stroke and stroke_threshold <= confidence <= 1.0
        # Start timing a compact left turn before the model settles. A weak
        # prediction may start the timer once, but can never confirm the turn.
        left_onset = (label == horizontal_stroke == Gesture.SWIPE_LEFT
                      and compact_horizontal_turn and horizontal_hand_still is False
                      and self._stroke is None and LEFT_TURN_ONSET_CONFIDENCE <= confidence < stroke_threshold)
        if (not self._throw_motion_assist or startup_window or aperture_zoom is not None
                or horizontal_stroke not in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
                or (label != Gesture.BACKGROUND and not (model_agrees or left_onset))):
            horizontal_stroke = None
        if recovered_right and not returning and horizontal_stroke is None:
            if self._stroke_ready(Gesture.SWIPE_RIGHT, timestamp_ms):
                self.confirmed_from_right_recovery = True
                return self._confirm(Gesture.SWIPE_RIGHT, timestamp_ms)
        elif self._stroke_ready(horizontal_stroke, timestamp_ms):
            self.confirmed_from_stroke = True
            return self._confirm(horizontal_stroke, timestamp_ms)
        if (down_return and self._last_confirmed == Gesture.SWIPE_DOWN
                and timestamp_ms - self._last_confirmed_at_ms <= DOWN_FLICK_REPEAT_WINDOW_MS
                and label in (Gesture.SWIPE_DOWN, Gesture.SWIPE_UP)):
            self._clear_candidate()
            self._background_since_ms = None
            return None
        if label == Gesture.SWIPE_DOWN and self._down_may_be_up_return(timestamp_ms, strong_down_flick):
            self._clear_candidate()
            self._background_since_ms = None
            return None
        expected_zoom = self.aperture_zoom_expected(timestamp_ms)
        aperture_supported = (
            label == Gesture.BACKGROUND and aperture_zoom is not None and aperture_zoom == expected_zoom
        )
        if aperture_supported:
            label = aperture_zoom
            zoom_motion = True
            recent_gesture_motion = True
        rule = self._rules.get(label)
        base_threshold = rule["confidence_threshold"] if rule else self.config.confidence_threshold
        stable_required_ms = rule["stable_ms"] if rule else self.config.stable_ms
        required_predictions = rule["min_predictions"] if rule else self.config.min_predictions
        reverse_zoom = self._is_reverse_zoom(label)
        pinch_threshold = None
        if reverse_zoom and self._zoom_reverse_ready and label == Gesture.ZOOM_OUT:
            pinch_threshold = self.config.zoom_out_rearmed_confidence_threshold
        # A pinch already underway can confirm as the fingers come to rest.
        finished_pinch = (
            pinch_threshold is not None and zoom_fingers_still is True and self._candidate == label
            and self._candidate_count >= required_predictions - 1
            and self._candidate_motion_count >= 2 and self._motion_is_recent(timestamp_ms)
            and timestamp_ms - self._candidate_since_ms >= stable_required_ms
        )
        regular_right_motion = (
            not stationary_wrist and label == Gesture.SWIPE_RIGHT and rightward_motion
            and self.config.right_motion_min_displacement > 0
            and self.config.right_motion_confidence_threshold <= confidence <= 1.0
        )
        right_supported = regular_right_motion or right_assisted
        confidence_threshold = base_threshold
        if label == Gesture.ZOOM_IN and steady_finger_spread:
            motion_threshold = self.config.zoom_in_motion_confidence_threshold
            if motion_threshold is not None:
                confidence_threshold = min(confidence_threshold, motion_threshold)
        if label in ZOOM_GESTURES and zoom_motion:
            motion_recent = recent_gesture_motion or (self._candidate == label and self._motion_is_recent(timestamp_ms))
            if motion_recent:
                if label == Gesture.ZOOM_IN and steady_finger_spread:
                    motion_threshold = self.config.zoom_in_recent_motion_confidence_threshold
                    if motion_threshold is not None:
                        confidence_threshold = min(confidence_threshold, motion_threshold)
                if label == Gesture.ZOOM_OUT:
                    motion_threshold = self.config.zoom_out_recent_motion_confidence_threshold
                    if motion_threshold is not None:
                        confidence_threshold = min(confidence_threshold, motion_threshold)
                    if pinch_threshold is not None:
                        confidence_threshold = min(confidence_threshold, pinch_threshold)
        up_threshold = (self.config.up_motion_confidence_threshold
                        if label == Gesture.SWIPE_UP and upward_motion and strong_upward_motion else None)
        if down_assisted:
            confidence_threshold = min(confidence_threshold, DOWN_THROW_ASSIST_CONFIDENCE)
            recent_gesture_motion = True
        if vertical_assisted:
            confidence_threshold = min(confidence_threshold, VERTICAL_FLICK_CONFIDENCE)
            recent_gesture_motion = True
        if fast_horizontal:
            confidence_threshold = min(confidence_threshold, HORIZONTAL_FLICK_CONFIDENCE)
        if up_threshold is not None:
            confidence_threshold = min(confidence_threshold, up_threshold)
            stable_required_ms = min(stable_required_ms, UP_MOTION_STABLE_MS)
        if stationary_wrist and not (fast_horizontal or right_assisted or down_assisted or vertical_assisted
                                     or (label in ZOOM_GESTURES and zoom_motion)):
            # Holding the same Throw pose is not a release. A new directed
            # stroke can still confirm through the independent stroke path.
            if (self._throw_motion_assist and label == self._last_confirmed
                    and label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
                    and horizontal_hand_still is not None):
                self._clear_candidate()
                self._background_since_ms = None
                return None
            label = Gesture.BACKGROUND
        elif (label is None or self.rejects_up_motion(label, upward_motion or vertical_assisted)
              or (label in ZOOM_GESTURES and not zoom_motion)
              or not (aperture_supported or right_supported or confidence_threshold <= confidence <= 1.0)):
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
        if reverse_zoom and (not self._zoom_reverse_ready
                             or (zoom_fingers_still is not False and not finished_pinch)):
            self._clear_candidate()
            return None
        if label == Gesture.SWIPE_RIGHT and self._right_release_pending:
            self._clear_candidate()
            return None
        switch_stable_ms = self.config.gesture_switch_stable_ms
        waiting_for_release = self._blocked_until_ms is not None
        up_switch = (up_threshold is not None and waiting_for_release
                     and timestamp_ms >= self._blocked_until_ms + self.config.background_ms)
        if up_switch:
            # The stronger wrist signal also provides the motion evidence for a switch.
            switch_stable_ms = min(switch_stable_ms or stable_required_ms, stable_required_ms)
        switching = waiting_for_release and switch_stable_ms is not None and label != self._last_confirmed
        # A confident new vertical stroke can arrive after the switch window even when
        # recent predictions have not contained enough consecutive background.
        vertical_cooldown_ms = self.config.cooldown_ms + self.config.background_ms
        if vertical_assisted:
            vertical_cooldown_ms = min(vertical_cooldown_ms, VERTICAL_FLICK_REPEAT_MS)
        fresh_vertical_after_throw = (
            (down_assisted or vertical_assisted) and self._vertical_release_pending != label and waiting_for_release
            and self._last_confirmed is not None and self._last_confirmed not in ZOOM_GESTURES
            and timestamp_ms >= self._blocked_until_ms - self.config.cooldown_ms + vertical_cooldown_ms
        )
        if (waiting_for_release and not (switching or reverse_zoom or fresh_vertical_after_throw)
                and (timestamp_ms < self._blocked_until_ms or not right_supported)):
            self._clear_candidate()
            return None

        if label != self._candidate:
            self._candidate = label
            self._candidate_since_ms = timestamp_ms
            self._candidate_count = 0
            self._clear_candidate_motion()

        self._candidate_count += 1
        if recent_gesture_motion:
            self._candidate_motion_at = timestamp_ms
            self._candidate_motion_count += 1
        if clear_horizontal_motion:
            self._candidate_horizontal_motion_at = timestamp_ms
        stable_ms = timestamp_ms - self._candidate_since_ms
        if right_supported and (not waiting_for_release or timestamp_ms >= self._blocked_until_ms):
            if self._right_motion_count == 0:
                self._right_motion_since_ms = timestamp_ms
            self._right_motion_count += 1
        else:
            self._clear_right_motion()
        supported_right_ready = (
            right_supported and self._right_motion_count >= required_predictions
            and timestamp_ms - self._right_motion_since_ms >= self.config.right_motion_stable_ms
        )
        regular_ready = (
            self._candidate_count >= required_predictions
            and stable_ms >= stable_required_ms
        )
        horizontal_flick_ready = (
            fast_horizontal and self._candidate_count >= max(2, required_predictions - 1)
            and stable_ms >= HORIZONTAL_FLICK_STABLE_MS
            and (not waiting_for_release or timestamp_ms >= self._blocked_until_ms)
        )
        vertical_rearm_confidence = base_threshold
        if vertical_assisted:
            vertical_rearm_confidence = (
                REARMED_DOWN_FLICK_CONFIDENCE if label == Gesture.SWIPE_DOWN else VERTICAL_FLICK_CONFIDENCE
            )
        vertical_after_throw_ready = (
            fresh_vertical_after_throw and confidence >= vertical_rearm_confidence
            and stable_ms >= (switch_stable_ms or stable_required_ms)
            and self._candidate_motion_count >= 2
        )
        if fresh_vertical_after_throw and not switching and not vertical_after_throw_ready:
            return None
        horizontal_after_up = False
        if reverse_zoom:
            # Keep accumulating movement while the fingers approach the thumb.
            if label == Gesture.ZOOM_OUT and not pinch_complete:
                return None
            if (self._candidate_motion_count < 2 or not self._motion_is_recent(timestamp_ms)
                    or (waiting_for_release and timestamp_ms < self._blocked_until_ms - self.config.cooldown_ms
                        + min(GESTURE_SWITCH_DELAY_MS, self.config.cooldown_ms))):
                if finished_pinch:
                    self._clear_candidate()
                return None
        elif switching and not (supported_right_ready or horizontal_flick_ready):
            recovered_zoom = (
                self._zoom_reacquired_after_throw and label in ZOOM_GESTURES and recent_gesture_motion
            )
            if up_switch:
                if stable_ms < switch_stable_ms:
                    return None
            elif not (recovered_zoom or vertical_after_throw_ready) and not self._switch_is_ready(
                label, timestamp_ms, stable_ms, switch_stable_ms,
                recent_gesture_motion, self._blocked_until_ms,
            ):
                last_confirmed_ms = self._blocked_until_ms - self.config.cooldown_ms
                horizontal_after_up = (
                    self._horizontal_after_up_enabled
                    and self._last_confirmed == Gesture.SWIPE_UP
                    and label in (Gesture.SWIPE_LEFT, Gesture.SWIPE_RIGHT)
                    and timestamp_ms >= last_confirmed_ms + min(GESTURE_SWITCH_DELAY_MS, self.config.cooldown_ms)
                    and stable_ms >= switch_stable_ms
                    and self._candidate_motion_count >= 2
                    and timestamp_ms - self._candidate_horizontal_motion_at <= RECENT_GESTURE_MOTION_GRACE_MS
                )
                if not horizontal_after_up:
                    return None
        if regular_ready or supported_right_ready or horizontal_flick_ready:
            if right_assisted and not regular_right_motion and confidence < RIGHT_THROW_CONFIRM_CONFIDENCE:
                return None
            return self._confirm(label, timestamp_ms, from_aperture=aperture_supported,
                                 horizontal_after_up=horizontal_after_up, right_assisted=right_assisted)

        return None


def send_gesture_action(gesture: Gesture, scroll_steps: int) -> str:
    import pyautogui

    if gesture == Gesture.SWIPE_LEFT:
        pyautogui.press("left", _pause=False)
        return "PREV SLIDE"

    if gesture == Gesture.SWIPE_RIGHT:
        pyautogui.press("right", _pause=False)
        return "NEXT SLIDE"

    if gesture == Gesture.ZOOM_IN:
        pyautogui.press("volumeup", _pause=False)
        return "VOLUME UP"

    if gesture == Gesture.ZOOM_OUT:
        pyautogui.press("volumedown", _pause=False)
        return "VOLUME DOWN"

    wheel_delta = scroll_steps * 120 if sys.platform == "win32" else scroll_steps

    if gesture == Gesture.SWIPE_UP:
        pyautogui.scroll(wheel_delta, _pause=False)
        return "SCROLL UP"

    if gesture == Gesture.SWIPE_DOWN:
        pyautogui.scroll(-wheel_delta, _pause=False)
        return "SCROLL DOWN"

    raise ValueError(f"No action for {gesture.name}")
