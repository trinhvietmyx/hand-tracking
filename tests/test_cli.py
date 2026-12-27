"""Check real CLI boundaries: paths, incompatible config and pending commands."""

import json
from contextlib import redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "project"
        self.config_path = self.root / "configs" / "default.json"
        self.config_path.parent.mkdir(parents=True)
        self.values = json.loads(
            (PROJECT_ROOT / "configs" / "collection.json").read_text(encoding="utf-8")
        )
        self.values["checkpoint_path"] = "models/collection.pt"
        self.cwd = Path(self.temp.name) / "another-directory"
        self.cwd.mkdir()

    def call_cli(self, command="check", values=None, extra_args=()):
        self.config_path.write_text(
            json.dumps(self.values if values is None else values), encoding="utf-8"
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        return subprocess.run(
            [sys.executable, "-m", "hand_tracking", "--config", str(self.config_path), command, *extra_args],
            cwd=self.cwd,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )

    def test_check_resolves_data_paths_against_project_instead_of_cwd(self):
        result = self.call_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(Path(report["paths"]["raw_dir"]), self.root / "data" / "collection7" / "raw")
        self.assertFalse(report["control_enabled"])
        self.assertFalse(report["resources"]["checkpoint"]["exists"])

    def test_default_cli_selects_main_seven_class_model(self):
        from hand_tracking.cli import main

        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(main(["check"]), 0)
        report = json.loads(stream.getvalue())
        self.assertEqual(report["dataset_source"], "ipn_hands")
        self.assertEqual(len(report["class_names"]), 7)

    def test_train_requires_an_explicit_config(self):
        from hand_tracking.cli import main

        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as failure:
            main(["train"])
        self.assertEqual(failure.exception.code, 2)
        self.assertIn("train requires --config", errors.getvalue())

    def test_rejects_incompatible_model_and_invalid_numeric_settings(self):
        invalid_values = (
            ("feature_dim", 42),
            ("num_classes", 4),
            ("sample_rate_hz", 0),
            ("sequence_length", True),
            ("confidence_threshold", 1.5),
            ("confidence_threshold", float("nan")),
            ("control_enabled", True),
        )
        for name, value in invalid_values:
            with self.subTest(setting=name, value=value):
                values = dict(self.values, **{name: value})
                result = self.call_cli(values=values)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(name, result.stderr)

    def test_seven_classes_report_zoom_labels_for_ipn_and_collection(self):
        report = self.call_cli(values=dict(self.values, dataset_source="ipn_hands", num_classes=7))
        self.assertEqual(report.returncode, 0, report.stderr)
        self.assertEqual(json.loads(report.stdout)["class_names"], [
            "BACKGROUND", "SWIPE_LEFT", "SWIPE_RIGHT", "SWIPE_UP", "SWIPE_DOWN", "ZOOM_IN", "ZOOM_OUT",
        ])
        legacy = self.call_cli(values=dict(self.values, num_classes=7))
        self.assertEqual(legacy.returncode, 0)
        self.assertEqual(json.loads(legacy.stdout)["class_names"], json.loads(report.stdout)["class_names"])

    def test_rejects_missing_and_misspelled_settings(self):
        for values in (
            {key: value for key, value in self.values.items() if key != "sequence_length"},
            dict(self.values, sequence_lenght=30),
        ):
            result = self.call_cli(values=values)
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_unimplemented_commands_return_error_instead_of_fake_success(self):
        for command in ("extract",):
            with self.subTest(command=command):
                result = self.call_cli(command)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("ROADMAP", result.stderr)

    def test_train_requires_positive_epochs(self):
        result = self.call_cli("train", extra_args=("--epochs", "0"))
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--epochs must be positive", result.stderr)

    def test_headless_preview_requires_a_frame_limit(self):
        result = self.call_cli("preview", extra_args=("--headless",))
        self.assertEqual(result.returncode, 2)
        self.assertIn("--max-frames", result.stderr)

    def test_run_refuses_to_reuse_an_existing_evaluation_log_before_loading_model(self):
        log_path = Path(self.temp.name) / "prior-session.jsonl"
        log_path.write_text("preserve this session\n", encoding="utf-8")

        result = self.call_cli(
            command="run",
            extra_args=("--evaluation-log", str(log_path)),
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(log_path.read_text(encoding="utf-8"), "preserve this session\n")

    def test_run_forwards_new_evaluation_log_path_to_preview(self):
        from hand_tracking.cli import main

        self.config_path.write_text(json.dumps(self.values), encoding="utf-8")
        log_path = Path(self.temp.name) / "new-session.jsonl"
        with patch("hand_tracking.app.run_preview", return_value={"frames": 0}) as run_preview:
            with redirect_stdout(io.StringIO()):
                result = main([
                    "--config", str(self.config_path), "run",
                    "--evaluation-log", str(log_path),
                ])

        self.assertEqual(result, 0)
        self.assertEqual(run_preview.call_args.kwargs["evaluation_log"], log_path)

    def test_preview_reports_missing_landmarker_model(self):
        result = self.call_cli("preview", extra_args=("--headless", "--max-frames", "1"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("hand_landmarker.task", result.stderr)

    def test_collect_requires_an_explicit_session(self):
        result = self.call_cli("collect")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--session", result.stderr)

    def test_dataset_check_reports_empty_split_without_creating_data(self):
        result = self.call_cli("dataset-check", extra_args=("--split", "train"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("No clips", result.stderr)
        self.assertFalse((self.root / "data").exists())

    def test_collect_rejects_session_traversal_before_camera_access(self):
        result = self.call_cli("collect", extra_args=("--session", "../outside", "--max-frames", "1"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("session_id", result.stderr)
        self.assertFalse((self.root / "data").exists())

    def test_remove_defaults_to_preview_without_creating_data(self):
        result = self.call_cli("dataset-remove", extra_args=("--session", "pilot_01", "--label", "SWIPE_LEFT"))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertFalse(report["applied"])
        self.assertEqual(report["matched"], 0)
        self.assertFalse((self.root / "data").exists())

    def test_restore_refuses_backup_path_traversal(self):
        result = self.call_cli("dataset-restore", extra_args=("--backup-id", "../other"))
        self.assertEqual(result.returncode, 2)
        self.assertIn("backup ID", result.stderr)


if __name__ == "__main__":
    unittest.main()
