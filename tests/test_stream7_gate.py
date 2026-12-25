"""Per-action model confirmation rules leave fallback behavior intact."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hand_tracking.config import ConfigError, DEFAULT_CONFIG, load_config
from hand_tracking.control import GestureGate
from hand_tracking.labels import Gesture
from hand_tracking.runtime_replay import replay_gate_stream, replay_validation


class GateRuleTests(unittest.TestCase):
    def setUp(self):
        self.rule = dict(confidence_threshold=.7, stable_ms=50, min_predictions=2)
        self.base = load_config(DEFAULT_CONFIG)
        self.config = replace(self.base, gesture_gate={"SWIPE_LEFT": self.rule})

    def test_both_count_and_time_must_pass(self):
        gate = GestureGate(self.config)
        self.assertIsNone(gate.update(Gesture.SWIPE_LEFT, .7, 0))
        self.assertIsNone(gate.update(Gesture.SWIPE_LEFT, .7, 49))
        self.assertEqual(gate.update(Gesture.SWIPE_LEFT, .7, 50), Gesture.SWIPE_LEFT)
        gate = GestureGate(replace(self.base, gesture_gate={
            "SWIPE_LEFT": dict(self.rule, min_predictions=3)}))
        for t in [0, 100]:
            self.assertIsNone(gate.update(Gesture.SWIPE_LEFT, .8, t))
        self.assertEqual(gate.update(Gesture.SWIPE_LEFT, .8, 150), Gesture.SWIPE_LEFT)

    def test_interruption_restarts_evidence(self):
        for interruption in [(.69, Gesture.SWIPE_LEFT), (1., Gesture.BACKGROUND),
                             (0., None), (1., Gesture.SWIPE_RIGHT)]:
            gate = GestureGate(self.config)
            gate.update(Gesture.SWIPE_LEFT, .8, 0)
            gate.update(interruption[1], interruption[0], 50)
            self.assertIsNone(gate.update(Gesture.SWIPE_LEFT, .8, 100))
            self.assertEqual(gate.update(Gesture.SWIPE_LEFT, .8, 150), Gesture.SWIPE_LEFT)

    def test_unconfigured_actions_use_global_defaults(self):
        gate = GestureGate(self.config)
        for t in [0, 50, 100]:
            self.assertIsNone(gate.update(Gesture.SWIPE_DOWN, .8, t))
        for t in [150, 200]:
            self.assertIsNone(gate.update(Gesture.SWIPE_DOWN, 1., t))
        self.assertEqual(gate.update(Gesture.SWIPE_DOWN, 1., 250), Gesture.SWIPE_DOWN)

    def test_replay_obeys_rules_and_cooldown(self):
        steps = [dict(timestamp_ms=t, prediction="SWIPE_LEFT", confidence=.8)
                 for t in range(0, 400, 50)]
        self.assertEqual(replay_gate_stream(steps, self.base), [])
        self.assertEqual([c["timestamp_ms"] for c in replay_gate_stream(steps, self.config)], [50])

    def test_config_checks_all_rule_fields(self):
        data = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "preset.json"
            for bad in [{"BACKGROUND": self.rule}, {"UNKNOWN": self.rule}, {"SWIPE_UP": {}},
                        {"SWIPE_UP": dict(self.rule, confidence_threshold=1.1)},
                        {"ZOOM_IN": dict(self.rule, stable_ms=True)},
                        {"SWIPE_RIGHT": dict(self.rule, min_predictions=0)}]:
                path.write_text(json.dumps(dict(data, gesture_gate=bad)), encoding="utf8")
                with self.assertRaises(ConfigError):
                    load_config(path)

    def test_global_sweep_cannot_silently_ignore_per_action_rules(self):
        with self.assertRaisesRegex(ValueError, "global-only"):
            replay_validation(self.config, thresholds=(.7, .9))
