# IPN HandS streaming confirmation implementation plan

**Goal:** Improve continuous Throw and Zoom confirmations while retaining the one-layer LSTM and the seven existing labels and actions.

**Architecture:** Keep the existing IPN7 model, configuration, and logs as a baseline. Prepare an independent version with extra causal action windows from the later part of each training segment. Use the existing 20-frame inference and replay path. Choose operating settings on validation and keep the original test split unopened for model selection.

**Tech stack:** NumPy, PyTorch, MediaPipe Hands landmarks, Windows launcher.

**Constraints:** Hold input width, sequence length, split by person, and class IDs fixed. Keep Control OFF on startup. Put generated data, logs, and checkpoints under `D:/DataApp/DevCache/hand-tracking`. Record uncertainty where only offline replay is available.

- [x] Add regressions for causal training endpoints and distinguishing repeated confirmations from wrong-direction events. Confirm failure before changing the implementation.
- [x] Add opt-in causal training windows on the train split only. Build the new dataset and compare validation endpoint IDs and labels with the baseline. Retain weighting, mirror augmentation, and the one-layer hidden-32 model. Train three seeds and select by validation Macro-F1 using the existing trainer.
- [x] Compare the original and new checkpoints and confirmation settings on the same 28 validation videos. Track per-class recall, confirmed-event delay, background errors, wrong commands and duplicates. Prefer an increase in correctly confirmed events without increasing baseline background errors, wrong commands or duplicates. Report the project’s acceptance thresholds separately.
- [x] Add a console tool to mark the scheduled webcam trials and derive per-class counts from the completed JSONL. Reject overlapping scoring windows and control-on sessions. Test first-confirmation scoring, duplicate counting, and background rate.
- [x] Offer the improved candidate through an explicit config and launcher option when supported by results. Record outcomes and remaining webcam verification in the project documentation.
- [ ] Collect labeled webcam trials from unseen users to measure live event accuracy, delay and background activations against the project targets.
