"""Isolated Stream7 ablations. Only train and validation are read here."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from hand_tracking.config import DEFAULT_CONFIG, load_config
from hand_tracking.dataset import load_split
from hand_tracking.ipn_sources import checksum
from hand_tracking.metrics import classification_metrics
from hand_tracking.model import GestureLSTM, load_gesture_model
from hand_tracking.training import EarlyStopper, reflect_training_data

# Weight exponent, extra copies of misclassified training background, motion.
TRIALS = {
    "E5_050": (0.5, 0, False),
    "E6_hard": (1., 2, False),
    "E7_motion": (1., 0, True),
    "E5_075": (0.75, 0, False),
    "E5_025": (0.25, 0, False),
    "E5_000": (0., 0, False),
    "combined": (0.5, 2, True),
}
SEEDS = (42, 123, 2026)


def motion52(x):
    """Append wrist velocity, acceleration, two apertures and their rates at 20 Hz."""
    def delta(z):
        return torch.diff(z, dim=1, prepend=z[:, :1]) * 20

    wrist = x[:, :, 42:44]
    velocity = delta(wrist)
    acceleration = delta(velocity)
    acceleration[:, 1:2] = 0  # need three real samples
    thumb = x[:, :, 8:10]
    aperture = torch.stack([
        (x[:, :, i:i+2] - thumb).norm(dim=-1) for i in (16, 24)
    ], dim=-1)
    return torch.cat([x, velocity, acceleration, aperture, delta(aperture)], dim=-1)


def transform(x, stats):
    if stats is None:
        return x
    z = motion52(x)
    z[:, :, 44:] = (z[:, :, 44:] - stats["mean"]) / stats["std"]
    return z


@torch.inference_mode()
def forward(model, x):
    model.eval()
    return torch.cat([model(batch) for batch in x.split(256)])


def score(logits, y, config):
    return classification_metrics(y.numpy(), logits.argmax(1).numpy(), class_names=config.class_names)


def save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def train(name, seed, folder, config, tx, ty, vx, vy, hard, stats, provenance):
    alpha, repeats, motion = TRIALS[name]
    folder.mkdir()
    # Freeze class weights before mining so duplicates keep their extra influence.
    counts = torch.bincount(ty).double()
    weights = (len(ty) / (7 * counts)).float().pow(alpha)
    stats = stats if motion else None
    x, y = transform(tx, stats), ty
    val = transform(vx, stats)
    if repeats:
        indices = hard.repeat(repeats)
        x, y = torch.cat([x, x[indices]]), torch.cat([y, y[indices]])
    torch.manual_seed(seed)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    model = GestureLSTM(x.shape[-1], 32, 1, 7)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    stopper = EarlyStopper()
    history = []
    metadata = dict(provenance, trial=name, seed=seed, alpha=alpha, extra_copies=repeats,
                    train_samples=len(y), weights=weights.tolist(), feature_dim=x.shape[-1])
    for epoch in range(1, 31):
        model.train()
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), labels)
            loss.backward()
            optimizer.step()
        logits = forward(model, val)
        val_loss = criterion(logits, vy).item()
        metrics = score(logits, vy, config)
        history.append(dict(epoch=epoch, loss=val_loss, macro_f1=metrics["macro_f1"]))
        if stopper.update(epoch, val_loss):
            best = metrics
            torch.save(dict(metadata, epoch=epoch, stats=stats, state=model.state_dict()),
                       folder / "experiment.pt")
        if stopper.should_stop:
            break
    save(folder / "validation.json", dict(metadata, **best, epoch=stopper.best_epoch,
         history=history, checkpoint_sha256=checksum(folder / "experiment.pt")))
    print(seed, name, stopper.best_epoch, best["macro_f1"], flush=True)


def run(seed, output, baseline):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = load_config(DEFAULT_CONFIG)
    root = output / f"seed_{seed}"
    root.mkdir(parents=True)
    path = baseline / f"seed_{seed}" / "model.pt"
    selection = json.loads((config.output_dir / "selection.json").read_text())
    ref = next(r for r in selection["runs"] if r["seed"] == seed)
    if checksum(path) != ref["checkpoint_sha256"]:
        raise ValueError("Baseline checksum mismatch")
    model, epoch = load_gesture_model(replace(config, checkpoint_path=path))
    x, y, rows = load_split(config, "train")
    vx, vy, _ = load_split(config, "validation")
    vx, vy = torch.from_numpy(vx), torch.from_numpy(vy)
    metrics = score(forward(model, vx), vy, config)
    if abs(metrics["macro_f1"] - ref["macro_f1"]) > 1e-7:
        raise ValueError("Cannot reproduce baseline")
    provenance = dict(baseline_sha256=checksum(path), manifest_sha256=checksum(
        config.processed_dir / "manifest.json"), split="validation")
    save(root / "baseline.json", dict(provenance, **metrics, seed=seed, epoch=epoch))
    ids = torch.where((torch.from_numpy(y) == 0) &
                      (forward(model, torch.from_numpy(x)).argmax(1) != 0))[0]
    save(root / "hard.json", [rows[i]["clip_id"] for i in ids.tolist()])
    hard = torch.cat([ids, ids + len(y)])
    rx, ry = reflect_training_data(x, y)
    tx = torch.from_numpy(np.concatenate([x, rx]))
    ty = torch.from_numpy(np.concatenate([y, ry]))
    extra = motion52(tx)[:, :, 44:]
    stats = dict(mean=extra.mean((0, 1)), std=extra.std((0, 1)).clamp_min(1e-6))
    print(seed, "hard negatives", len(ids), flush=True)
    for name in TRIALS:
        train(name, seed, root / name, config, tx, ty, vx, vy, hard, stats, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.output, args.baseline)
