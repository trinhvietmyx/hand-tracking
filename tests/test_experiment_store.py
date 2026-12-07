"""Check that the saved run matches the scored clip batch and is complete."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from hand_tracking import experiment_store
from hand_tracking.experiments import compare_thresholds
from test_experiments import prediction_fixture


class ExperimentStoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.settings, _, self.batch = prediction_fixture(Path(temporary.name))
        self.comparison = compare_thresholds(self.batch, threshold_a=0.8, threshold_b=1)
        buffer = BytesIO()
        Image.new("RGB", (8, 8)).save(buffer, format="PNG")
        self.payload = dict(runs_dir=self.settings.runs_dir, batch=self.batch,
                            comparison=self.comparison, figure_png=buffer.getvalue())

    def test_round_trip_preserves_unique_run_ids_order_and_undefined_rates(self):
        first = experiment_store.save_experiment(**self.payload)
        second = experiment_store.save_experiment(**self.payload)
        self.assertNotEqual(first, second)
        saved = experiment_store.load_experiment(first)
        self.assertEqual(saved.run["checkpoint_epoch"], 23)
        self.assertEqual(saved.predictions[17]["clip_id"], "clip-17")
        self.assertEqual(saved.comparison["a"]["accepted"], 50)
        self.assertEqual(saved.comparison["b"]["rejected"], 50)
        self.assertIsNone(saved.comparison["b"]["accepted_accuracy"])
        self.assertEqual(saved.figure_png.read_bytes(), self.payload["figure_png"])

    def test_mismatched_batch_cannot_be_published(self):
        altered = replace(self.batch, batch_sha256="changed")
        with self.assertRaisesRegex(ValueError, "batch"):
            experiment_store.save_experiment(**{**self.payload, "batch": altered})
        self.assertFalse(self.settings.runs_dir.exists())

    def test_write_failure_leaves_no_visible_run(self):
        original_write_bytes = Path.write_bytes

        def fail_on_png(path, data):
            if path.name == "comparison.png":
                raise OSError("simulated disk write failure")
            return original_write_bytes(path, data)

        with patch.object(Path, "write_bytes", fail_on_png):
            with self.assertRaisesRegex(OSError, "simulated disk"):
                experiment_store.save_experiment(**self.payload)
        self.assertEqual(list(self.settings.runs_dir.iterdir()), [])

    def test_read_rejects_missing_file(self):
        run = experiment_store.save_experiment(**self.payload)
        (run / "predictions.csv").unlink()
        with self.assertRaisesRegex(ValueError, "predictions.csv"):
            experiment_store.load_experiment(run)
