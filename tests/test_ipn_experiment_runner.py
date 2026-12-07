"""Selection rules in the pre-registered IPN experiment runner."""

import unittest

from scripts.run_ipn_experiments import (
    _select_confirmation,
    _select_scalar,
    _sequence_length_eval_ids,
    _select_source_representation,
)


def _run(value, scores):
    subjects = {
        f"subject-{index}": {"macro_f1": score}
        for index, score in enumerate(scores)
    }
    return {
        "parameters": {"depth": value},
        "validation": {
            "mediapipe_hands": {
                "macro_f1": sum(scores) / len(scores),
                "per_subject": subjects,
            }
        },
    }


class OneStandardErrorSelectionTests(unittest.TestCase):
    def test_sequence_eval_ids_keep_common_ids_when_train_source_is_mediapipe(self):
        common = ["clip-a", "clip-b"]
        cross_source = ["clip-c"]

        result = _sequence_length_eval_ids(
            "mediapipe_hands", common, cross_source
        )

        self.assertEqual(result, {"mediapipe_hands": common})

    def test_source_representation_ties_prefer_deployment_source_then_absolute(self):
        records = []
        for source in ("ground_truth", "mediapipe_hands"):
            for representation in ("absolute", "motion_relative"):
                for seed in (42, 123, 2026):
                    validation = {
                        "mediapipe_hands": {"macro_f1": 0.90},
                        "ground_truth": {
                            "model": {"trainable_parameters": 28000},
                            "single_sample_latency": {"p95_ms": 1.0},
                        },
                    }
                    validation[source] = {
                        **validation.get(source, {}),
                        "macro_f1": 0.90,
                        "model": {"trainable_parameters": 28000},
                        "single_sample_latency": {"p95_ms": 1.0},
                    }
                    records.append({
                        "parameters": {
                            "landmark_source": source,
                            "representation": representation,
                            "seed": seed,
                        },
                        "validation": validation,
                    })

        result = _select_source_representation(records)

        self.assertEqual(result["eligible"], [
            {"landmark_source": source, "representation": representation}
            for source in ("ground_truth", "mediapipe_hands")
            for representation in ("absolute", "motion_relative")
        ])
        self.assertEqual(result["selected"], {
            "landmark_source": "mediapipe_hands",
            "representation": "absolute",
        })

    def test_selects_smallest_depth_within_one_standard_error_of_best(self):
        records = [
            _run(1, [0.70, 0.80, 0.90, 0.85]),
            _run(2, [0.71, 0.81, 0.91, 0.86]),
            _run(3, [0.72, 0.82, 0.92, 0.87]),
        ]

        result = _select_scalar(
            records, field="depth", target_source="mediapipe_hands"
        )

        self.assertEqual(result["selected"], 1)
        self.assertEqual(result["eligible_values"], [1, 2, 3])
        self.assertIn("subject-level standard error", result["criterion"])

    def test_confirmation_prefers_smaller_checkpoint_within_one_seed_error(self):
        candidate_scores = [0.80, 0.82, 0.81]
        baseline_scores = [0.805, 0.806, 0.807]
        records = []
        for role, layers, size, params, latency, scores in (
            ("candidate", 2, 64, 50000, 1.5, candidate_scores),
            ("baseline_l1_h64", 1, 64, 28000, 1.0, baseline_scores),
        ):
            for seed, score in zip((42, 123, 2026), scores, strict=True):
                records.append({
                    "parameters": {
                        "confirmation_roles": [role],
                        "landmark_source": "ground_truth",
                        "num_layers": layers,
                        "hidden_size": size,
                        "seed": seed,
                    },
                    "validation": {
                        "ground_truth": {
                            "model": {"trainable_parameters": params},
                            "single_sample_latency": {"p95_ms": latency},
                        },
                        "mediapipe_hands": {
                            "macro_f1": score,
                        }
                    },
                })

        result = _select_confirmation(records, seeds=(42, 123, 2026))

        self.assertEqual(result["selected_role"], "baseline_l1_h64")
        self.assertEqual(result["eligible_roles"], ["baseline_l1_h64", "candidate"])


if __name__ == "__main__":
    unittest.main()
