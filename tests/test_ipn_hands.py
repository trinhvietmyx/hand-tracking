"""Protect subject isolation and the real-time feature contract of IPN HandS."""

from pathlib import Path
import unittest
import numpy as np
from hand_tracking import ipn_hands
from hand_tracking.config import load_config
from hand_tracking.features import extract_features
from hand_tracking.labels import CLASS_NAMES, Gesture

class IPNProtocolTests(unittest.TestCase):
    def test_stream_training_adds_causal_endpoints_in_later_half_of_action(self):
        self.assertEqual(ipn_hands.action_endpoints(101, 130, streaming=True),
                         [115, 118, 121, 124, 127, 130])
        self.assertEqual(ipn_hands.action_endpoints(101, 130, streaming=False), [130])
        self.assertEqual(ipn_hands.action_endpoints(5, 6, streaming=True), [6])

    def test_continuous_training_keeps_old_action_context_and_background_after_motion(self):
        segments = [(7, 1, 35), (8, 36, 51), (0, 52, 80)]
        windows = [(frame, np.arange(frame - 28, frame + 1)) for frame in range(29, 81)]
        samples = list(ipn_hands.continuous_training_windows(windows, segments, {7, 8}, 29))
        switched = [(end, sequence) for source, _, _, end, sequence in samples if source == 8]
        self.assertEqual([end for end, _ in switched], [45, 48, 51])
        self.assertLess(switched[0][1][0], 36)
        self.assertEqual(switched[0][1][-1], 45)
        background = [end for source, _, _, end, _ in samples if source == 0]
        self.assertEqual(background, [57, 80])

    def test_split_keeps_all_videos_of_a_person_together(self):
        train = [f"scene_{i}_R_#{j}" for i in range(10) for j in range(4)]
        test = [f"other_{i}_R_#{j}" for i in range(3) for j in range(4)]
        assignment = ipn_hands.subject_splits(train, test, validation_subjects=2, seed=42)
        self.assertEqual(set(assignment), set(train + test))
        subjects = {}
        for video, split in assignment.items():
            subjects.setdefault(ipn_hands.subject_id(video), set()).add(split)
        self.assertTrue(all(len(splits) == 1 for splits in subjects.values()))
        self.assertEqual(sum(v == {"test"} for v in subjects.values()), 3)
        self.assertEqual(sum(v == {"validation"} for v in subjects.values()), 2)

    def test_split_rejects_same_person_in_train_and_test(self):
        with self.assertRaisesRegex(ValueError, "subject"):
            ipn_hands.subject_splits(["scene_1_R_#1"], ["scene_1_R_#2"],
                                    validation_subjects=1, seed=42)

    def test_screen_mapping_matches_mirrored_camera(self):
        self.assertEqual(ipn_hands.action_label(7, mirror=True), Gesture.SWIPE_LEFT)
        self.assertEqual(ipn_hands.action_label(8, mirror=True), Gesture.SWIPE_RIGHT)
        self.assertEqual(ipn_hands.action_label(7, mirror=False), Gesture.SWIPE_RIGHT)
        self.assertEqual(ipn_hands.action_label(5, mirror=True), Gesture.SWIPE_UP)
        self.assertEqual(ipn_hands.action_label(14, mirror=True), Gesture.BACKGROUND)

    def test_zoom_targets_are_opt_in_and_keep_their_labels_under_mirroring(self):
        self.assertEqual(ipn_hands.action_label(12, mirror=True), Gesture.BACKGROUND)
        for mirror in (True, False):
            self.assertEqual(ipn_hands.action_label(12, mirror=mirror, include_zoom=True).name, "ZOOM_IN")
            self.assertEqual(ipn_hands.action_label(13, mirror=mirror, include_zoom=True).name, "ZOOM_OUT")
            self.assertEqual(ipn_hands.ipn_display_names(mirror=mirror, include_zoom=True)[Gesture(5)],
                             "ZIN - Zoom in")

    def test_display_names_follow_ipn_annotation_and_camera_mirror(self):
        expected = {
            Gesture.BACKGROUND: "NOG - Non-gesture / other",
            Gesture.SWIPE_LEFT: "TLT - Throw left",
            Gesture.SWIPE_RIGHT: "TRT - Throw right",
            Gesture.SWIPE_UP: "TUP - Throw up",
            Gesture.SWIPE_DOWN: "TDN - Throw down",
        }
        self.assertEqual(ipn_hands.ipn_display_names(mirror=True), expected)
        self.assertEqual(ipn_hands.ipn_display_names(mirror=False), {
            **expected,
            Gesture.SWIPE_LEFT: expected[Gesture.SWIPE_RIGHT],
            Gesture.SWIPE_RIGHT: expected[Gesture.SWIPE_LEFT],
        })

    def test_sampling_preserves_physical_time_and_rejects_long_gaps(self):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/collection.json")
        sequence = np.tile(np.arange(50, dtype=np.float32)[:, None], (1, 44))
        sampled = ipn_hands.sample_window(sequence, end_frame=50, config=config)
        self.assertEqual(sampled.shape, (30, 44))
        self.assertAlmostEqual(float(sampled[0, 0]), 5.5)
        self.assertEqual(float(sampled[-1, 0]), 49.0)
        sequence[15:20] = np.nan
        self.assertIsNone(ipn_hands.sample_window(sequence, end_frame=50, config=config))
        self.assertIsNone(ipn_hands.sample_window(sequence, end_frame=20, config=config))

    def test_landmarks_use_existing_normalization_after_mirroring(self):
        xy = np.tile([0.4, 0.5], (21, 1))
        xy[[5, 9, 13, 17], 0] = 0.5
        hand = {"handedness": "Right", "landmarks": {
            str(i): [*point, 0.0] for i, point in enumerate(xy)
        }}
        flipped = xy.copy()
        flipped[:, 0] = 1 - flipped[:, 0]
        actual = ipn_hands.frame_features({"hand_landmarks": [hand]}, "Right", mirror=True)
        np.testing.assert_allclose(actual, extract_features(flipped, (640, 480)))
        self.assertIsNone(ipn_hands.frame_features({"hand_landmarks": []}, "Right", mirror=True))
from dataclasses import replace
import tempfile
from unittest.mock import patch
import torch
from hand_tracking.model import GestureLSTM, load_gesture_model

class IPNCheckpointTests(unittest.TestCase):
    def test_legacy_checkpoint_is_rejected_for_new_dataset(self):
        base = load_config(Path(__file__).resolve().parents[1] / "configs/collection.json")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            settings = {"feature_dim":44,"hidden_size":64,"num_layers":1,"num_classes":5}
            torch.save({"model_state_dict":GestureLSTM(**settings).state_dict(),
                        "model_settings":settings,"class_names":list(CLASS_NAMES),
                        "feature_version":"xy_palm_v1","sequence_length":30,
                        "sample_rate_hz":20,"mirror":True,"epoch":1}, path)
            config = replace(base, dataset_source="ipn_hands", checkpoint_path=path)
            with self.assertRaisesRegex(ValueError, "dataset_source"):
                load_gesture_model(config)
"""Regression cases for rejecting invalid prepared datasets and checkpoint writes."""
class AtomicCheckpointTests(unittest.TestCase):
    def test_failed_checkpoint_commit_preserves_previous_weights(self):
        from hand_tracking.training import _save_checkpoint
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "model.pt"
            torch.save({"weights":torch.tensor([1.0])}, target)
            before = target.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    _save_checkpoint({"weights":torch.tensor([2.0])}, target)
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])

class IPNTimelineTests(unittest.TestCase):
    def test_refined_timeline_rejects_overlapping_segments(self):
        import io
        from zipfile import ZipFile
        stream = io.BytesIO()
        with ZipFile(stream, "w") as archive:
            archive.writestr("temporal_annotations/scene_1_R_#1.txt", "0,1,30\n5,30,50\n")
        with ZipFile(stream) as archive:
            with self.assertRaisesRegex(ValueError, "timeline"):
                ipn_hands._segments(archive, "scene_1_R_#1", 50)

    def test_ambiguous_active_hand_is_rejected(self):
        hand = {"handedness":"Right","landmarks":{}}
        self.assertIsNone(ipn_hands.frame_features(
            {"hand_landmarks":[hand,hand]}, "Right", mirror=True
        ))
from pathlib import Path
import json
import tempfile

class IPNArtifactTests(unittest.TestCase):
    def make_manifest(self, root):
        config = load_config(Path(__file__).resolve().parents[1] / "configs/collection.json")
        config = replace(config, processed_dir=root)
        manifest = {
            "protocol":ipn_hands.PROTOCOL_VERSION,
            "feature_contract":{"feature_version":"xy_palm_v1","sequence_length":30,
                                "sample_rate_hz":20,"feature_dim":44,"mirror":True,
                                "class_names":list(CLASS_NAMES)},
            "video_splits":{"scene_1_R_#1":"train","scene_2_R_#2":"test"},
            "rows":[],
            "splits":{"test":{"artifact_sha256":"0"*64}},
        }
        return config,manifest

    def test_prepared_manifest_rejects_subject_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            config,manifest=self.make_manifest(root)
            manifest["video_splits"]={"scene_1_R_#1":"train","scene_1_R_#2":"test"}
            (root/"manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,"subject"):
                ipn_hands.read_manifest(config)

    def test_modified_array_file_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            config,manifest=self.make_manifest(root)
            (root/"manifest.json").write_text(json.dumps(manifest))
            (root/"test.npz").write_bytes(b"changed artifact")
            with self.assertRaisesRegex(ValueError,"checksum"):
                ipn_hands.load_ipn_split(config,"test")
class MotionPreprocessingTests(unittest.TestCase):
    def test_wrist_translation_does_not_change_motion_normalized_logits(self):
        torch.manual_seed(42)
        model = GestureLSTM(44, 64, 1, 5, relative_wrist=True).eval()
        sequence = torch.randn(2,30,44)
        shifted = sequence.clone()
        shifted[:,:,42:] += torch.tensor([0.2,-0.1])
        with torch.inference_mode():
            torch.testing.assert_close(model(sequence),model(shifted),atol=1e-6,rtol=1e-5)

    def test_reflection_changes_horizontal_labels_and_preserves_vertical_labels(self):
        from hand_tracking.training import reflect_training_data
        x=np.zeros((5,30,44),dtype=np.float32)
        x[:,:,0]=0.3
        x[:,:,-2]=0.7
        y=np.arange(5,dtype=np.int64)
        transformed,labels=reflect_training_data(x,y)
        np.testing.assert_array_equal(labels,[0,2,1,3,4])
        np.testing.assert_allclose(transformed[:,:,0],-0.3)
        np.testing.assert_allclose(transformed[:,:,-2],0.3)
        np.testing.assert_allclose(x[:,:,0],0.3)
