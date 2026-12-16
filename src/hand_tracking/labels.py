"""Shared class IDs for recordings, model logits and runtime decisions."""

from enum import IntEnum


class Gesture(IntEnum):
    BACKGROUND = 0
    SWIPE_LEFT = 1
    SWIPE_RIGHT = 2
    SWIPE_UP = 3
    SWIPE_DOWN = 4
    ZOOM_IN = 5
    ZOOM_OUT = 6


ZOOM_CLASS_NAMES = tuple(gesture.name for gesture in Gesture)
CLASS_NAMES = ZOOM_CLASS_NAMES[:Gesture.ZOOM_IN]
ZOOM_GESTURES = frozenset((Gesture.ZOOM_IN, Gesture.ZOOM_OUT))
