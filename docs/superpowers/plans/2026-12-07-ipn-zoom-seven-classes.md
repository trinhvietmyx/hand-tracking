# IPN HandS Zoom Implementation Plan

**Goal:** Train an IPN HandS model on background, four Throw directions, Zoom in, and Zoom out. The Zoom in gesture issues a zoom-out shortcut and Zoom out issues a zoom-in shortcut.

**Architecture:** Keep the original label IDs and preparation protocol for five-class configurations. The IPN seven-class configuration uses its own label order, preparation protocol, manifest, checkpoint, and menu entry. Reuse the same 44 features, 20-sample input, LSTM, and camera pipeline.

**Tech Stack:** Python, NumPy, PyTorch, MediaPipe landmarks, and Windows `run.bat`.

**Spec:** User request on 2026-12-07 and subject isolation in [EXPERIMENT_PLAN.md](../../research/EXPERIMENT_PLAN.md).

## Global constraints

- Source IDs 12 (`ZIN`) and 13 (`ZOT`) map to new class IDs 5 and 6. Mirroring leaves these IDs unchanged. The existing four directions keep their action mapping.
- Put the prepared arrays, checkpoints, training logs, and large temporary files in `D:/DataApp/DevCache/hand-tracking/ipn-hands-zoom7`. Keep runtime control off on startup.
- Keep the original official test people and the same seed-42 validation split by person. Use train and validation for training and checkpoint selection.

## Tasks

1. **Data contract** (`labels.py`, `config.py`, `ipn_hands.py`, `test_ipn_hands.py`, `test_cli.py`). Pin the source-to-class mapping and test five-class compatibility. Prepare the new arrays from the MediaPipe Hands archive and verify class and subject counts.
2. **Training and reports** (`model.py`, `training.py`, `metrics.py`, `evaluation.py`, `cli.py`). Test seven-class metrics and checkpoint metadata. Train the one-layer LSTM with hidden size 32, the existing class weighting and mirroring, and seeds 42, 123 and 2026. Within each run retain the epoch with lowest weighted validation loss. Choose the checkpoint across runs by validation Macro-F1, then lower validation loss, then lower seed. Publish per-class validation and causal replay metrics.
3. **Webcam and controls** (`features.py`, `app.py`, `control.py`, `runtime_replay.py`, `run.bat`). Test Zoom in/out dispatch with mocked OS input, the ability to recognize Zoom when fingers move while the wrist stays still, and legacy gestures. Use a separate menu entry with JSONL logging.
4. **Verification**. Run the regression suite, confirm the selected checkpoint loads against the new manifest and the webcam configuration has seven classes. Report the scope of validation and note that live gesture quality depends on a new webcam trial.
