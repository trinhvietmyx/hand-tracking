import unittest

import numpy as np

from hand_tracking.ipn_dataset_analysis import (
    application_mapping,
    compare_frame,
    coverage_given_gt_percent,
    parse_segments,
)


def make_frame(side, xy):
    return {
        "pose_landmarks": None,
        "hand_landmarks": [{
            "handedness": side,
            "landmarks": {str(index): [float(xy[0]), float(xy[1]), 0.0]
                          for index in range(21)},
        }],
    }


class TimelineAnalysisTests(unittest.TestCase):
    def test_inclusive_segments_must_cover_every_frame_once(self):
        self.assertEqual(
            parse_segments("7, 1, 2\n0, 3, 4\n", frame_count=4),
            [(7, 1, 2), (0, 3, 4)],
        )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            parse_segments("7, 1, 2\n0, 4, 4\n", frame_count=4)

    def test_horizontal_application_mapping_tracks_the_mirror_contract(self):
        mirrored = application_mapping(mirror=True)
        unmirrored = application_mapping(mirror=False)
        self.assertEqual((mirrored[7], mirrored[8]), ("SWIPE_LEFT", "SWIPE_RIGHT"))
        self.assertEqual((unmirrored[7], unmirrored[8]), ("SWIPE_RIGHT", "SWIPE_LEFT"))

    def test_coverage_counts_only_frames_matched_on_both_sources(self):
        self.assertEqual(coverage_given_gt_percent(gt_active_frames=100, matched_frames=90), 90.0)


class LandmarkComparisonTests(unittest.TestCase):
    def test_unique_active_hand_pair_returns_pixel_keypoint_error(self):
        result = compare_frame(
            make_frame("Right", (0.0, 0.0)),
            make_frame("Right", (3 / 640, 4 / 480)),
            active_hand="Right",
        )
        self.assertEqual(result["status"], "matched")
        self.assertAlmostEqual(result["error_px"], 5.0, places=6)

    def test_missing_mediapipe_hand_is_reported_without_discarding_pair(self):
        result = compare_frame(
            make_frame("Right", (0.25, 0.5)),
            {"pose_landmarks": None, "hand_landmarks": []},
            active_hand="Right",
        )
        self.assertEqual(result["status"], "mp_missing")
        self.assertIsNone(result["error_px"])

    def test_duplicate_active_handedness_is_ambiguous_not_arbitrarily_matched(self):
        frame = make_frame("Right", (0.25, 0.5))
        frame["hand_landmarks"].append(frame["hand_landmarks"][0])
        result = compare_frame(frame, frame, active_hand="Right")
        self.assertEqual(result["status"], "gt_ambiguous")
        self.assertIsNone(result["error_px"])


if __name__ == "__main__":
    unittest.main()
