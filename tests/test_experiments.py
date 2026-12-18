"""Protect the interpretation and provenance of confidence experiments."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hand_tracking import experiments
from hand_tracking.labels import CLASS_NAMES


class CountingModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits
        self.calls = 0
        self.inference_enabled = False

    def forward(self, features):
        self.calls += 1
        self.inference_enabled = torch.is_inference_mode_enabled()
        if features.shape != (50, 30, 44):
            raise AssertionError("The whole validation split should be inferred together.")
        return self.logits


def prediction_fixture(root):
    configs = root / "configs"
    configs.mkdir()
    config = Path(__file__).resolve().parents[1] / "configs/collection.json"
    (configs / "default.json").write_bytes(config.read_bytes())
    checkpoint = root / "models/notebook/gesture_lstm.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint fixture")
    manifest = root / "data/manifest.csv"
    manifest.parent.mkdir()
    manifest.write_text("manifest fixture", encoding="utf-8")
    (configs / "notebook_threshold.json").write_text(json.dumps({
        "project_config": "configs/default.json",
        "checkpoint_path": "models/notebook/gesture_lstm.pt",
        "runs_dir": "outputs/notebook/runs",
        "threshold_b": None,
    }), encoding="utf-8")
    features = np.zeros((50, 30, 44), dtype=np.float32)
    targets = np.repeat(np.arange(5), 10)
    rows = [
        {"clip_id": f"clip-{i}", "label_id": str(target), "label": CLASS_NAMES[target],
         "session_id": "val_01", "split": "validation", "raw_path": "data/example.avi",
         "processed_path": "data/example.npz", "created_at": "2026-11-23T00:00:00Z"}
        for i, target in enumerate(targets)
    ]
    logits = torch.full((50, 5), -3.0)
    logits[torch.arange(50), targets] = 3.0
    model = CountingModel(logits)
    settings = experiments.load_threshold_settings(root)
    with patch.object(experiments, "load_split", return_value=(features, targets, rows)) as loader:
        with patch.object(experiments, "load_gesture_model", return_value=(model, 23)):
            batch = experiments.predict_validation(settings)
        loader.assert_called_once_with(settings.config, "validation")
    return settings, model, batch


class ValidationPredictionTests(unittest.TestCase):
    def test_notebook_uses_the_collection_checkpoint_when_no_override_is_set(self):
        from hand_tracking.config import load_config

        root = Path(__file__).resolve().parents[1]
        settings = experiments.load_threshold_settings(root)
        self.assertEqual(settings.config.checkpoint_path, load_config(root / "configs/collection.json").checkpoint_path)

    def test_loads_validation_and_runs_one_inference_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            settings, model, batch = prediction_fixture(Path(folder))
            self.assertEqual(settings.threshold_b, 0.8)
            self.assertEqual(model.calls, 1)
            self.assertTrue(model.inference_enabled)
            self.assertEqual(batch.probabilities.shape, (50, 5))
            self.assertEqual(batch.rows[17]["clip_id"], "clip-17")
            self.assertEqual(batch.predictions[17], 1)
            self.assertEqual(batch.checkpoint_epoch, 23)

    def test_rejects_changed_dataset_and_invalid_probabilities(self):
        with tempfile.TemporaryDirectory() as folder:
            settings, _, batch = prediction_fixture(Path(folder))
            invalid_inputs = batch.features[:-1], batch.targets[:-1], batch.rows[:-1]
            with patch.object(experiments, "load_split", return_value=invalid_inputs):
                with self.assertRaisesRegex(ValueError, "50"):
                    experiments.predict_validation(settings)
            valid_inputs = batch.features.copy(), batch.targets, batch.rows
            model = CountingModel(torch.full((50, 5), float("nan")))
            with patch.object(experiments, "load_split", return_value=valid_inputs):
                with patch.object(experiments, "load_gesture_model", return_value=(model, 23)):
                    with self.assertRaisesRegex(ValueError, "hữu hạn"):
                        experiments.predict_validation(settings)


class ThresholdTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        _, self.model, self.batch = prediction_fixture(Path(temporary.name))

    def test_includes_equal_confidence_and_preserves_argmax(self):
        scores = np.array([0.75, 0.7499] + [0.99] * 48)
        batch = replace(self.batch, confidences=scores)
        result = experiments.compare_thresholds(batch, threshold_a=0.75, threshold_b=0.76)
        self.assertEqual(result.a.accepted, 49)
        self.assertEqual(result.b.accepted, 48)
        self.assertEqual(result.a.per_class[0].rejected, 1)
        self.assertAlmostEqual(result.delta["coverage_pp"], -2.0)
        self.assertEqual(result.argmax_accuracy, 1.0)
        self.assertEqual(self.model.calls, 1)

    def test_empty_accepted_group_has_undefined_ratios(self):
        result = experiments.compare_thresholds(self.batch, threshold_a=0.8, threshold_b=1)
        self.assertEqual(result.b.rejected, 50)
        self.assertIsNone(result.b.accepted_accuracy)
        self.assertIsNone(result.b.accepted_error_rate)
        self.assertIsNone(result.delta["accepted_accuracy_pp"])

    def test_equal_thresholds_and_invalid_values(self):
        result = experiments.compare_thresholds(self.batch, threshold_a=0.8, threshold_b=0.8)
        self.assertEqual(result.a, result.b)
        for threshold in (0, float("nan"), 1.001, True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                experiments.compare_thresholds(self.batch, threshold_a=0.8, threshold_b=threshold)

    def test_sweep_picks_lowest_qualifying_threshold_for_the_same_coverage(self):
        scores = np.array([0.82, 0.85] + [0.98] * 48)
        predictions = self.batch.predictions.copy()
        predictions[0] = 1
        batch = replace(self.batch, confidences=scores, predictions=predictions)
        result = experiments.sweep_thresholds(batch, threshold_a=0.8)
        self.assertEqual(result.selected_threshold, 0.83)
        self.assertEqual(experiments.sweep_thresholds(self.batch, threshold_a=0.8).selected_threshold, None)

    def test_sweep_rejects_candidate_that_would_drop_most_of_one_class(self):
        scores = np.array([0.79] * 5 + [0.82] + [0.98] * 44)
        predictions = self.batch.predictions.copy()
        predictions[5] = 1
        batch = replace(self.batch, confidences=scores, predictions=predictions)
        self.assertIsNone(experiments.sweep_thresholds(batch, threshold_a=0.8).selected_threshold)
