"""Render hand landmarks and poll the OpenCV preview window."""

import cv2
import numpy as np

from .features import _HAND_CONNECTIONS as HAND_CONNECTIONS


def draw_preview(image, observation, state, buffer_size, config, fps,
                 footer="PREVIEW ONLY | Q / ESC / close window: exit"):
    if observation.landmarks_xy is not None:
        height, width = image.shape[:2]
        points = observation.landmarks_xy * [width, height]
        points = np.clip(points, [0, 0], [width - 1, height - 1]).astype(int)
        for start, end in HAND_CONNECTIONS:
            cv2.line(image, tuple(points[start]), tuple(points[end]), (70, 200, 100), 2)
        for point in points:
            cv2.circle(image, tuple(point), 3, (70, 220, 240), -1)
    if config.finger_volume_stream:
        hand_status = {"one_hand": "Hand tracked", "multiple_hands": "Show only one hand"}.get(state, "Show one hand")
        lines = (f"{hand_status} | F8 control | F9 exit", footer)
    else:
        lines = (
            f"Hand: {state} | FPS: {fps:.1f} | Mirror: {config.mirror}",
            f"Features: 44 | Samples: {buffer_size}/{config.sequence_length} @ {config.sample_rate_hz} Hz",
            footer,
        )
    cv2.rectangle(image, (0, 0), (image.shape[1], 10 + 26 * len(lines)), (25, 25, 25), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    margin = 10
    available_width = max(1, image.shape[1] - 2 * margin)
    (footer_width, _), _ = cv2.getTextSize(footer, font, font_scale, 1)
    footer_scale = font_scale
    if footer_width > available_width:
        footer_scale *= available_width / footer_width
    scales = (font_scale,) * (len(lines) - 1) + (footer_scale,)
    for index, (text, scale) in enumerate(zip(lines, scales, strict=True)):
        cv2.putText(
            image, text, (margin, 23 + index * 26), font, scale,
            (240, 240, 240), 1, cv2.LINE_AA,
        )


def poll_key(window: str) -> int:
    """Return a key, treating a closed native window as Escape."""
    key = cv2.waitKey(1) & 0xFF
    if key in (27, ord("q")):
        return key
    try:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return 27
    except cv2.error:
        return 27
    return key
