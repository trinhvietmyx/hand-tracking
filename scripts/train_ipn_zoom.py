"""Train and select a seven-class IPN HandS checkpoint on validation only."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

import torch

from hand_tracking.config import DEFAULT_CONFIG, load_config
from hand_tracking.evaluation import evaluate_split
from hand_tracking.ipn_sources import checksum
from hand_tracking.runtime_replay import replay_validation
from hand_tracking.training import train_model


SEEDS = (42, 123, 2026)


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--reuse-runs", type=Path, help="Evaluate existing per-seed checkpoints from this dataset.")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = load_config(args.config)
    if config.dataset_source != "ipn_hands":
        parser.error("Select a seven-class IPN HandS configuration.")
    if config.checkpoint_path.parent != config.output_dir or config.output_dir.exists():
        parser.error("The candidate directory must be new and contain the checkpoint path.")
    torch.set_num_threads(args.threads)

    config.output_dir.parent.mkdir(parents=True, exist_ok=True)
    run_root = Path(mkdtemp(prefix="runs-", dir=config.output_dir.parent))
    copyfile(args.config, run_root / "config.json")
    summaries = []
    for seed in SEEDS:
        run_dir = run_root / f"seed_{seed}"
        run_config = replace(config, output_dir=run_dir, checkpoint_path=run_dir / "model.pt")
        if args.reuse_runs is None:
            print(f"Training IPN HandS Zoom seed {seed}", flush=True)
            history = train_model(run_config, seed=seed, threads=args.threads)
        else:
            source = args.reuse_runs / f"seed_{seed}"
            history = json.loads((source / "training_history.json").read_text(encoding="utf-8"))
            run_dir.mkdir()
            copyfile(source / "model.pt", run_config.checkpoint_path)
            if history["seed"] != seed or checksum(run_config.checkpoint_path) != history["checkpoint_sha256"]:
                raise ValueError(f"Run history does not match checkpoint for seed {seed}.")
            write_json(run_dir / "training_history.json", history)
        validation = evaluate_split(run_config, run_config, "validation", measure_latency=True)
        write_json(run_dir / "validation.json", validation)
        summary = {
            "seed": seed,
            "run_path": str(run_dir),
            "best_epoch": history["best_epoch"],
            "val_loss": history["best_validation_loss"],
            "macro_f1": validation["macro_f1"],
            "checkpoint_sha256": history["checkpoint_sha256"],
        }
        if config.ipn_continuous_training:
            replay = replay_validation(run_config, thresholds=(config.confidence_threshold,))
            write_json(run_dir / "runtime_validation.json", replay)
            metrics = replay["selection"]["results"][0]["overall"]
            summary["event_f1"] = (2 * metrics["detected_events"]
                                   / (metrics["gesture_events"] + metrics["confirmation_count"]))
            summary["adjacent_pairs_detected"] = metrics["adjacent_distinct_gestures"]["both_detected_in_order"]
            summary["background_false_activations"] = metrics["background_false_activations"]
            print(f"Seed {seed}: validation event F1 {summary['event_f1']:.4f}", flush=True)
        summaries.append(summary)
        print(f"Seed {seed}: validation Macro-F1 {validation['macro_f1']:.4f}", flush=True)

    selected = min(summaries, key=lambda item: (
        -item.get("event_f1", 0), -item.get("adjacent_pairs_detected", 0), item.get("background_false_activations", 0),
        -item["macro_f1"], item["val_loss"], item["seed"],
    ))
    selection = {"split": "validation", "test_evaluated": False,
                 "selection_metric": "event_f1" if config.ipn_continuous_training else "macro_f1",
                 "runs": summaries, "selected": selected}
    origin = Path(selected["run_path"])
    with TemporaryDirectory(prefix=".candidate-", dir=config.output_dir.parent) as folder:
        candidate = Path(folder)
        checkpoint = candidate / config.checkpoint_path.name
        copyfile(origin / "model.pt", checkpoint)
        if checksum(checkpoint) != selected["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed during publication.")
        copyfile(origin / "training_history.json", candidate / "training_history.json")
        validation = json.loads((origin / "validation.json").read_text(encoding="utf-8"))
        validation["checkpoint_path"] = str(config.checkpoint_path)
        write_json(candidate / "validation.json", validation)
        if config.ipn_continuous_training:
            copyfile(origin / "runtime_validation.json", candidate / "runtime_validation.json")
        write_json(candidate / "selection.json", selection)
        candidate.rename(config.output_dir)
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
