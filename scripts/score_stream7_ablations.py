"""Rank completed experiments by validation only. Optionally score the locked winner."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from hand_tracking.config import DEFAULT_CONFIG, load_config
from hand_tracking.dataset import load_split
from hand_tracking.ipn_sources import checksum
from hand_tracking.features import FEATURE_VERSION
from hand_tracking.ipn_hands import preparation_protocol
from hand_tracking.model import GestureLSTM, load_gesture_model
from stream7_ablations import SEEDS, TRIALS, forward, save, score, transform


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def compact(result):
    matrix = result["confusion_matrix"]
    return dict(macro_f1=result["macro_f1"], precision=result["macro_precision"],
                recall=result["macro_recall"], accuracy=result["accuracy"],
                false_background=sum(matrix[0][1:]),
                gesture_recall=sum(matrix[i][i] for i in range(1, 7)) /
                sum(sum(row) for row in matrix[1:]))


def evaluate(path, metadata, data, config):
    if checksum(path) != metadata["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint changed: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["manifest_sha256"] != checksum(config.processed_dir / "manifest.json")
            or ck["seed"] != metadata["seed"] or ck["trial"] != metadata["trial"]
            or ck["epoch"] != metadata["epoch"]):
        raise ValueError("Checkpoint metadata mismatch")
    model = GestureLSTM(ck["feature_dim"], 32, 1, 7)
    model.load_state_dict(ck["state"])
    x, y, _ = data
    logits = forward(model, transform(torch.from_numpy(x), ck["stats"]))
    return score(logits, torch.from_numpy(y), config)


def rank(output, config):
    data = load_split(config, "validation")
    table = {}
    for name in ["baseline", *TRIALS]:
        runs = []
        for seed in SEEDS:
            folder = output / f"seed_{seed}"
            if name == "baseline":
                report = read(folder / "baseline.json")
            else:
                report = read(folder / name / "validation.json")
                measured = evaluate(folder / name / "experiment.pt", report, data, config)
                if measured["confusion_matrix"] != report["confusion_matrix"]:
                    raise ValueError(f"Validation mismatch: {name} seed {seed}")
            runs.append(dict(seed=seed, epoch=report["epoch"], **compact(report)))
        table[name] = dict(runs=runs, sd=stdev(r["macro_f1"] for r in runs),
                           **{k: mean(r[k] for r in runs) for k in compact(report)})
    winner = max(table, key=lambda n: table[n]["macro_f1"])
    best = max(table[winner]["runs"], key=lambda r: r["macro_f1"])
    selection = dict(split="validation", results=table, winner=winner, seed=best["seed"])
    if winner != "baseline":
        checkpoint = output / f"seed_{best['seed']}" / winner / "experiment.pt"
        selection["checkpoint_sha256"] = checksum(checkpoint)
    save(output / "selection.json", selection)
    return selection


def export_winner(output, config):
    """Export a 44-D winner for the normal loader without touching the default preset."""
    selection = read(output / "selection.json")
    name, seed = selection["winner"], selection["seed"]
    if name == "baseline" or TRIALS[name][2]:
        raise ValueError("Export requires a new winner with the original 44 features")
    folder = output / f"seed_{seed}" / name
    path = folder / "experiment.pt"
    if checksum(path) != selection["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["stats"] is not None or ck["feature_dim"] != 44:
        raise ValueError("Experimental transform not supported by the default loader")
    target = output / "export"
    target.mkdir()
    model_path = target / "model.pt"
    torch.save(dict(model_state_dict=ck["state"], model_settings=dict(
        feature_dim=44, hidden_size=32, num_layers=1, num_classes=7),
        class_names=list(config.class_names), feature_version=FEATURE_VERSION,
        sequence_length=20, sample_rate_hz=20, mirror=True, epoch=ck["epoch"],
        dataset_source="ipn_hands", landmark_source=config.landmark_source,
        data_protocol=preparation_protocol(config), manifest_sha256=ck["manifest_sha256"],
        seed=seed, trial=name, experiment_sha256=selection["checkpoint_sha256"]), model_path)
    model, _ = load_gesture_model(replace(config, checkpoint_path=model_path))
    x, y, _ = load_split(config, "validation")
    result = score(forward(model, torch.from_numpy(x)), torch.from_numpy(y), config)
    if result["confusion_matrix"] != read(folder / "validation.json")["confusion_matrix"]:
        raise ValueError("Exported validation predictions differ")
    print(model_path, checksum(model_path))


def test_winner(output, config):
    selection = read(output / "selection.json")
    name, seed = selection["winner"], selection["seed"]
    if name == "baseline":
        raise ValueError("No validation improvement. Retain the existing baseline test report.")
    folder = output / f"seed_{seed}" / name
    report = read(folder / "validation.json")
    if report["checkpoint_sha256"] != selection["checkpoint_sha256"]:
        raise ValueError("Selected checkpoint changed")
    if (output / "winner_test.json").exists():
        raise FileExistsError("Winner already evaluated")
    data = load_split(config, "test")
    metrics = evaluate(folder / "experiment.pt", report, data, config)
    result = dict(split="test", trial=name, seed=seed, epoch=report["epoch"],
                  checkpoint_sha256=report["checkpoint_sha256"],
                  manifest_sha256=report["manifest_sha256"], **metrics)
    save(output / "winner_test.json", result)
    print(name, seed, compact(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--test-winner", action="store_true")
    options.add_argument("--export-winner", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = load_config(DEFAULT_CONFIG)
    if args.test_winner:
        test_winner(args.output, cfg)
    elif args.export_winner:
        export_winner(args.output, cfg)
    else:
        result = rank(args.output, cfg)
        for trial, values in result["results"].items():
            print(trial, round(values["macro_f1"], 5), round(values["sd"], 5))
        print("Winner:", result["winner"], result["seed"])
