"""Train the existing LSTM with reproducible data provenance and atomic checkpoints."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dataset import load_split
from .dataset import select_samples
from .features import FEATURE_VERSION
from .ipn_sources import checksum
from .metrics import classification_metrics
from .model import GestureLSTM


class EarlyStopper:
    """Stop after validation loss plateaus; retain the best observed epoch."""

    def __init__(self, patience=5, min_delta=1e-4):
        if type(patience) is not int or patience < 1:
            raise ValueError("Early-stopping patience must be a positive integer.")
        if (type(min_delta) not in (int, float) or not np.isfinite(min_delta)
                or min_delta < 0):
            raise ValueError("Early-stopping min_delta must be finite and non-negative.")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best_epoch = None
        self.best_loss = float("inf")
        self.bad_epochs = 0

    def update(self, epoch, validation_loss):
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Epoch must be a positive integer.")
        if not np.isfinite(validation_loss):
            raise ValueError("Validation loss must be finite.")
        improved = validation_loss < self.best_loss - self.min_delta
        if improved:
            self.best_epoch = epoch
            self.best_loss = float(validation_loss)
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return improved

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def _save_checkpoint(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        torch.save(payload, temporary_path)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def reflect_training_data(features, labels):
    """Reflect actual training skeletons and exchange screen-left/right targets."""
    reflected = features.copy()
    reflected[:, :, :42:2] *= -1
    reflected[:, :, 42] = 1.0 - reflected[:, :, 42]
    targets = labels.copy()
    targets[labels == 1] = 2
    targets[labels == 2] = 1
    return reflected, targets


def train_model(config, *, epochs=30, batch_size=64, seed=42, threads=2,
                patience=5, min_delta=1e-4, sample_ids_by_split=None):
    if min(epochs, batch_size, threads, patience) < 1 or min_delta < 0:
        raise ValueError("Epochs, batch size and thread count must be positive.")
    stopper = EarlyStopper(patience=patience, min_delta=min_delta)
    if sample_ids_by_split is not None:
        if (not isinstance(sample_ids_by_split, dict)
                or set(sample_ids_by_split) != {"train", "validation"}
                or any(not value for value in sample_ids_by_split.values())):
            raise ValueError("Sample alignment must provide non-empty train and validation ID sets only.")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_x, train_y, train_rows = load_split(config, "train")
    val_x, val_y, val_rows = load_split(config, "validation")
    if sample_ids_by_split is not None:
        train_x, train_y, train_rows = select_samples(
            train_x, train_y, train_rows, sample_ids_by_split["train"]
        )
        val_x, val_y, val_rows = select_samples(
            val_x, val_y, val_rows, sample_ids_by_split["validation"]
        )
    ipn = config.dataset_source == "ipn_hands"
    manifest_path = (config.processed_dir / "manifest.json" if ipn
                     else config.legacy_data_dir / "manifest.csv")
    manifest_hash = checksum(manifest_path)
    original_train_samples = len(train_y)
    sample_filter_sha256 = None
    if sample_ids_by_split is not None:
        canonical_filter = {
            split: sorted(sample_ids_by_split[split]) for split in ("train", "validation")
        }
        sample_filter_sha256 = sha256(
            json.dumps(canonical_filter, sort_keys=True).encode("utf-8")
        ).hexdigest()
    if config.mirror_training:
        reflected_x, reflected_y = reflect_training_data(train_x, train_y)
        train_x = np.concatenate((train_x, reflected_x))
        train_y = np.concatenate((train_y, reflected_y))
    train_data = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_features = torch.from_numpy(val_x)
    val_targets = torch.from_numpy(val_y)

    model_settings = {
        "feature_dim": config.feature_dim, "hidden_size": config.hidden_size,
        "num_layers": config.num_layers, "num_classes": config.num_classes,
    }
    if config.relative_wrist:
        model_settings["relative_wrist"] = True
    model = GestureLSTM(**model_settings)
    weights = torch.ones(config.num_classes)
    if ipn:
        counts = np.bincount(train_y, minlength=config.num_classes)
        if np.any(counts == 0):
            raise ValueError("IPN training requires all target classes.")
        weights = torch.from_numpy((len(train_y) / (config.num_classes * counts)).astype(np.float32))
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    best_val_loss = float("inf")
    started = perf_counter()
    history = []
    settings = {"epochs": epochs, "batch_size": batch_size, "learning_rate": 0.001,
                "seed": seed, "threads": threads, "class_weights": weights.tolist(),
                "selection": "minimum class-weighted validation cross entropy",
                "early_stopping": {"patience": patience, "min_delta": float(min_delta)},
                "dataset_source": config.dataset_source, "manifest_sha256": manifest_hash,
                "relative_wrist": config.relative_wrist, "mirror_training": config.mirror_training,
                "landmark_source": config.landmark_source if ipn else "legacy",
                "sample_filter_sha256": sample_filter_sha256,
                "original_train_samples": original_train_samples,
                "effective_train_samples": len(train_y),
                "environment": {"python": platform.python_version(),
                    "torch": str(torch.__version__), "numpy": np.__version__,
                    "device": "cpu", "platform": platform.platform()}}
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        train_numerator = train_denominator = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            denominator = weights[labels].sum().item()
            train_numerator += loss.item() * denominator
            train_denominator += denominator

        model.eval()
        with torch.inference_mode():
            val_logits = torch.cat([model(batch) for batch in val_features.split(256)])
            val_loss = criterion(val_logits, val_targets).item()
            val_predictions = val_logits.argmax(dim=1)
            val_metrics = classification_metrics(
                val_targets.numpy(), val_predictions.numpy(), class_names=config.class_names,
            )
        if not np.isfinite([train_numerator, val_loss]).all():
            raise ValueError("Training produced non-finite loss.")
        record = {"epoch": epoch, "train_loss": train_numerator / train_denominator,
                  "val_loss": val_loss, "val_accuracy": val_metrics["accuracy"],
                  "val_macro_f1": val_metrics["macro_f1"],
                  "val_balanced_accuracy": val_metrics["balanced_accuracy"]}
        history.append(record)
        print(f"Epoch {epoch}/{epochs} | train_loss={record['train_loss']:.4f} | "
              f"val_loss={val_loss:.4f} | val_accuracy={record['val_accuracy']:.1%} | "
              f"val_macro_f1={record['val_macro_f1']:.3f}", flush=True)

        if stopper.update(epoch, val_loss):
            best_val_loss, best_epoch = stopper.best_loss, stopper.best_epoch
            payload = {
                "model_state_dict": model.state_dict(), "model_settings": model_settings,
                "class_names": list(config.class_names), "feature_version": FEATURE_VERSION,
                "sequence_length": config.sequence_length, "sample_rate_hz": config.sample_rate_hz,
                "mirror": config.mirror, "epoch": epoch, "val_loss": val_loss,
                "val_accuracy": record["val_accuracy"], **settings,
            }
            if ipn:
                from .ipn_hands import preparation_protocol
                payload["data_protocol"] = preparation_protocol(config)
                payload["landmark_source"] = config.landmark_source
            _save_checkpoint(payload, config.checkpoint_path)
        if stopper.should_stop:
            print(f"Early stopping at epoch {epoch}; best epoch={stopper.best_epoch}", flush=True)
            break
    if checksum(manifest_path) != manifest_hash:
        raise ValueError("Dataset manifest changed during training.")
    result = {**settings, "model_settings": model_settings, "history": history,
              "best_epoch": best_epoch, "best_validation_loss": best_val_loss,
              "stopped_early": len(history) < epochs,
              "elapsed_seconds": perf_counter() - started,
              "completed_at_utc": datetime.now(timezone.utc).isoformat(),
              "checkpoint_sha256": checksum(config.checkpoint_path)}
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "training_history.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
