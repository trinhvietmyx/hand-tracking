"""Render the locked E4 candidate/baseline training histories."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments/ipn_hands/runs/E4"
DESTINATION = ROOT / "docs/media/ipn_hands/e4_learning_curves.png"
ROLE_SPECS = (
    ("candidate", "candidate", "Selected candidate: LSTM 1×32, 20 frames"),
    ("baseline_l1_h64", "baseline_l1_h64", "Baseline: LSTM 1×64, 20 frames"),
)
SEED_COLORS = {42: "#176b87", 123: "#b35c2e", 2026: "#648a42"}


def main():
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to overwrite learning-curve figure: {DESTINATION}")
    figure, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    for column, (role, role_name, title) in enumerate(ROLE_SPECS):
        runs = []
        for folder in sorted(EXPERIMENTS.glob("*/")):
            run_path = folder / "run.json"
            if not run_path.is_file():
                continue
            record = json.loads(run_path.read_text(encoding="utf-8"))
            if role_name not in record["parameters"].get("confirmation_roles", []):
                continue
            history_path = folder / "training_history.json"
            history = json.loads(history_path.read_text(encoding="utf-8"))
            runs.append((record["parameters"]["seed"], history["history"]))
        if len(runs) != 3:
            raise ValueError(f"Expected three completed E4 runs for {role}; found {len(runs)}.")

        loss_axis = axes[0, column]
        f1_axis = axes[1, column]
        for seed, history in sorted(runs):
            epochs = [item["epoch"] for item in history]
            color = SEED_COLORS[seed]
            loss_axis.plot(epochs, [item["train_loss"] for item in history],
                           color=color, linewidth=1.4, label=f"seed {seed} train")
            loss_axis.plot(epochs, [item["val_loss"] for item in history],
                           color=color, linewidth=1.4, linestyle="--",
                           label=f"seed {seed} validation")
            f1_axis.plot(epochs, [item["val_macro_f1"] for item in history],
                         color=color, linewidth=1.5, label=f"seed {seed}")

        loss_axis.set_title(title)
        loss_axis.set_ylabel("Weighted cross-entropy")
        loss_axis.set_xlabel("Epoch")
        loss_axis.grid(alpha=0.22)
        loss_axis.legend(fontsize=8, ncols=2)
        f1_axis.set_title(f"{title} — validation Macro-F1")
        f1_axis.set_ylabel("Macro-F1")
        f1_axis.set_xlabel("Epoch")
        f1_axis.set_ylim(0, 1)
        f1_axis.grid(alpha=0.22)
        f1_axis.legend(fontsize=8)

    figure.suptitle(
        "IPN HandS E4 — source MediaPipe Hands, absolute landmarks, seed confirmation",
        fontsize=13,
    )
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(DESTINATION, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(DESTINATION.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    main()
