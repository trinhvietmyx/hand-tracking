import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from hand_tracking.config import ConfigError, load_config
from hand_tracking.dataset import select_samples
from hand_tracking.evaluation import classification_metrics
from hand_tracking.ipn_hands import frame_features, landmark_member
from hand_tracking.ipn_experiments import common_sample_ids
from hand_tracking.training import EarlyStopper, train_model


class SampleAlignmentTests(unittest.TestCase):
    def test_select_samples_keeps_requested_ids_in_dataset_order(self):
        features = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
        labels = np.asarray([0, 1, 2], dtype=np.int64)
        rows = [{"clip_id": clip} for clip in ("a", "b", "c")]

        actual = select_samples(features, labels, rows, {"c", "a"})

        np.testing.assert_array_equal(actual[0], features[[0, 2]])
        np.testing.assert_array_equal(actual[1], labels[[0, 2]])
        self.assertEqual([row["clip_id"] for row in actual[2]], ["a", "c"])

    def test_select_samples_rejects_missing_or_empty_id_sets(self):
        features = np.zeros((1, 2, 2), dtype=np.float32)
        labels = np.asarray([0], dtype=np.int64)
        rows = [{"clip_id": "a"}]
        with self.assertRaisesRegex(ValueError, "not available"):
            select_samples(features, labels, rows, {"missing"})
        with self.assertRaisesRegex(ValueError, "non-empty"):
            select_samples(features, labels, rows, set())

    def test_common_sample_ids_returns_deterministic_intersection(self):
        ground_truth = [{"clip_id": value} for value in ("c", "a", "b")]
        mediapipe = [{"clip_id": value} for value in ("b", "c", "d")]

        self.assertEqual(
            common_sample_ids(ground_truth, mediapipe),
            ["b", "c"],
        )

    def test_common_sample_ids_rejects_duplicate_manifest_ids(self):
        rows = [{"clip_id": "a"}, {"clip_id": "a"}]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            common_sample_ids(rows, rows)

    def test_landmark_member_selects_the_configured_archive(self):
        video = "scene_1_R_#1"
        self.assertEqual(
            landmark_member("ground_truth", video),
            ("IPN_HandS_landmarks_GT.zip", f"landmarks_gt/{video}.json"),
        )
        self.assertEqual(
            landmark_member("mediapipe_hands", video),
            ("IPN_HandS_landmarks_MPHands.zip", f"landmarks_mp_hands/{video}.json"),
        )
        with self.assertRaisesRegex(ValueError, "landmark source"):
            landmark_member("unknown", video)

    def test_config_defaults_to_ground_truth_and_accepts_mediapipe_source(self):
        from pathlib import Path
        import json
        import tempfile

        original = json.loads((Path(__file__).resolve().parents[1] / "configs/ipn_hands_stream7.json")
                              .read_text(encoding="utf-8"))
        original.pop("landmark_source")
        with tempfile.TemporaryDirectory() as folder:
            config_dir = Path(folder) / "configs"
            config_dir.mkdir()
            path = config_dir / "ipn.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            self.assertEqual(load_config(path).landmark_source, "ground_truth")
            original["landmark_source"] = "mediapipe_hands"
            path.write_text(json.dumps(original), encoding="utf-8")
            self.assertEqual(load_config(path).landmark_source, "mediapipe_hands")
            original["landmark_source"] = "other"
            path.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "landmark_source"):
                load_config(path)

    def test_malformed_landmark_records_fail_closed_as_missing_samples(self):
        cases = [
            None,
            {"hand_landmarks": None},
            {"hand_landmarks": [{"handedness": "Right", "landmarks": {}}]},
            {"hand_landmarks": [{"handedness": "Right", "landmarks": {
                **{str(index): [0.5, 0.5, 0.0] for index in range(20)},
                "20": [float("nan"), 0.5, 0.0],
            }}]},
        ]
        for frame in cases:
            with self.subTest(frame=frame):
                self.assertIsNone(frame_features(frame, "Right", mirror=True))


class TrainingMetricTests(unittest.TestCase):
    def test_one_epoch_training_logs_validation_metrics_and_writes_best_checkpoint(self):
        project_root = Path(__file__).resolve().parents[1]
        base = load_config(project_root / "configs/collection.json")
        rng = np.random.default_rng(42)
        features = rng.normal(size=(base.num_classes, base.sequence_length, base.feature_dim)).astype(np.float32)
        labels = np.arange(base.num_classes, dtype=np.int64)
        rows = [{"clip_id": f"clip-{index}"} for index in range(base.num_classes)]

        with TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "data/manifest.csv"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("test manifest", encoding="utf-8")
            config = replace(
                base,
                project_root=root,
                raw_dir=root / "data/raw",
                processed_dir=root / "data/processed",
                output_dir=root / "outputs",
                checkpoint_path=root / "models/model.pt",
                hidden_size=4,
            )
            with patch("hand_tracking.training.load_split", side_effect=[
                    (features, labels, rows), (features, labels, rows)]):
                output = StringIO()
                with redirect_stdout(output):
                    result = train_model(
                        config, epochs=1, batch_size=5, seed=42, threads=1,
                        patience=1,
                    )

            self.assertEqual(result["best_epoch"], 1)
            self.assertTrue(config.checkpoint_path.is_file())
            self.assertIn("val_accuracy=", output.getvalue())
            self.assertTrue(np.isfinite(result["history"][0]["val_macro_f1"]))

    def test_early_stopper_tracks_best_epoch_and_patience(self):
        stopper = EarlyStopper(patience=2, min_delta=0.01)
        self.assertTrue(stopper.update(1, 1.0))
        self.assertTrue(stopper.update(2, 0.95))
        self.assertFalse(stopper.update(3, 0.945))
        self.assertFalse(stopper.should_stop)
        self.assertFalse(stopper.update(4, 0.96))
        self.assertTrue(stopper.should_stop)
        self.assertEqual(stopper.best_epoch, 2)
        self.assertEqual(stopper.best_loss, 0.95)

    def test_early_stopper_rejects_non_finite_validation_loss(self):
        stopper = EarlyStopper(patience=2)
        with self.assertRaisesRegex(ValueError, "finite"):
            stopper.update(1, float("nan"))

    def test_classification_metrics_include_all_application_classes(self):
        metrics = classification_metrics(
            np.asarray([0, 0, 1, 2, 3, 4]),
            np.asarray([0, 1, 1, 2, 3, 0]),
        )

        self.assertAlmostEqual(metrics["accuracy"], 4 / 6)
        self.assertAlmostEqual(metrics["macro_precision"], 3 / 7)
        self.assertAlmostEqual(metrics["macro_recall"], 3.5 / 7)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 3.5 / 7)
        self.assertAlmostEqual(metrics["macro_f1"], (0.5 + 2 / 3 + 1 + 1) / 7)
        self.assertEqual(metrics["per_class"]["SWIPE_DOWN"]["support"], 1)
        self.assertEqual(len(metrics["confusion_matrix"]), 7)


if __name__ == "__main__":
    unittest.main()

