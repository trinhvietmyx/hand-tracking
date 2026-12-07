# IPN HandS Real-time Evaluation Telemetry Implementation Plan

> **Execution:** Native implementation in the current authorized migration task; no subagents.

**Goal:** Add opt-in, non-overwriting JSONL telemetry to the webcam runner so a real participant study can audit frame tracking, predictions, gate confirmations, dispatched actions, and runtime timing without saving images or video.

**Architecture:** A small `RuntimeEventLog` owns the JSONL file and writes a schema-versioned session header, event records, and a final summary. The app emits per-frame and control events only when `--evaluation-log PATH` is supplied; in that mode it also runs the gesture gate in dry-run mode while Control is OFF, allowing proposed false activations to be counted without sending OS input. The default run path remains unchanged.

**Tech Stack:** Python 3.11, standard-library JSON/path/time/platform modules, existing unittest suite.

**Spec:** `MIGRATION_PLAN.md` sections 6–7 and Phase 5–7 acceptance criteria; `REALTIME_EVALUATION.md` protocol.

## Global Constraints

- Never save camera frames, landmarks, or other image content in telemetry.
- A requested log path must fail if it already exists; never overwrite a prior participant session.
- Control starts OFF; telemetry must not dispatch OS input while OFF.
- Log wall-clock and monotonic timestamps, model/checkpoint provenance, predictions, tracking validity, gate confirmations, dispatch results, and processing/inference latency.
- Keep existing legacy behavior unchanged when telemetry is not requested.

## Review Focus

- Existing log path: reject before opening camera, and preserve file bytes.
- Camera/landmarker/model exception: close the JSONL file and record terminal status when possible.
- Control OFF: record a confirmed dry-run gesture but never call the OS action adapter.
- Missing hand/short buffer: record no prediction and preserve frame counts.
- Keyboard toggle/stop: record the state transition and the final session summary.

---

### Task 1: JSONL telemetry writer

**Files:** Create `src/hand_tracking/runtime_evaluation.py`; test `tests/test_runtime_evaluation.py`.

**Interface:** `RuntimeEventLog(path: Path, metadata: dict)` opens exclusively; `write(event: str, **fields)` appends one JSON object; `close(summary: dict | None = None, status: str = "completed")` writes the terminal event and closes idempotently. Context-manager exit records `failed` if an exception escapes.

- [x] Write tests for schema/header, event serialization, terminal summary and exception status.
- [ ] Run those tests and confirm failure because the module/API is absent.
- [x] Implement only the tested writer behavior, using UTF-8 JSONL, `allow_nan=False`, flush-per-event, and exclusive create.
- [x] Run the focused tests and confirm they pass.

### Task 2: Instrument the webcam loop

**Files:** Modify `src/hand_tracking/app.py`; extend `tests/test_runtime_evaluation.py` with a fake camera/tracker integration test.

**Interface:** `run_preview(..., evaluation_log: Path | None = None)` emits `session_started`, `control_toggled`, `frame`, `gesture_confirmed`, `action_dispatched` or `action_error`, then `session_ended`. Frame records include monotonic timestamp/interval, tracking state, buffer readiness, prediction/confidence, inference and frame-processing duration, plus control state. Summary includes frame counts, average FPS, p50/p95 inference and processing duration, and frame gaps above 100 ms.

- [x] Add a test proving a prediction confirmed with Control OFF is logged as a dry-run and sends no OS action.
- [ ] Run the focused test and confirm it fails because `run_preview` does not accept or emit evaluation events yet.
- [x] Implement optional logging and the off-state shadow gate; preserve no-log behavior.
- [x] Run focused tests and confirm the expected JSONL records and dry-run behavior.

### Task 3: CLI entry point and operator artifacts

**Files:** Modify `src/hand_tracking/cli.py`, `tests/test_cli.py`, `REALTIME_EVALUATION.md`, and `README.md`; create `docs/evaluation/realtime_trial_log_template.csv`.

- [x] Add `run --evaluation-log PATH` and pass its path to `run_preview`.
- [x] Test CLI forwarding and refusal to reuse an existing log path without camera access.
- [x] Document the exact candidate command, JSONL field definitions, privacy boundary, and how operators join pseudonymous trial labels to timestamps.
- [x] Provide an empty CSV schema for per-trial expected gesture, conditions, detection, false/duplicate action, and notes.
- [x] Run focused tests, then the full project regression suite required by the master prompt; record results in `TEST_REPORT.md` and `IMPLEMENTATION_PROGRESS.md`.

### Task 4: Causal replay of the validation videos

**Files:** Create `src/hand_tracking/runtime_replay.py`, `scripts/evaluate_ipn_runtime_gate.py`, and tests in `tests/test_runtime_replay.py`; update `MODEL_EVALUATION.md` and `IMPLEMENTATION_PROGRESS.md`.

**Protocol:** Replay only the 7 validation subjects/28 videos from the candidate MPHands manifest. Read refined annotation timelines, stream frame landmarks through the same `frame_features`, `SequenceBuffer`, model, and `GestureGate` used by the app, and never read the IPN test split. Save reports under ignored `outputs/ipn_hands/experiments/` with archive, checkpoint and manifest hashes. The evaluated report is `runtime_validation_20261126_v2.json`.

**Thresholds and selection, fixed before replay:** Compare confidence thresholds `[0.80, 0.85, 0.90, 0.95, 0.98]`; keep stable 150 ms, 3 predictions, cooldown 1,000 ms and background reset 300 ms fixed. Primary metric is event macro-recall by subject. Find the highest mean over the 7 validation subjects; retain thresholds within one subject-level standard error. Among retained thresholds choose the lowest false activation rate per background minute; tie-break higher mean event macro-recall, then lower threshold. Report event detection, misses, wrong-direction confirmations, duplicates, background activations, and signed/delayed end-to-confirmation latency. This is validation development evidence, not independent real-time acceptance.

- [x] Test event matching for correct direction, missed gestures, wrong direction, duplicate confirmations, and background false activation.
- [ ] Run tests and confirm the pure scorer fails because it is absent.
- [x] Implement event scoring and validation replay using chronological causal windows; attach provenance hashes.
- [x] Test a tiny synthetic frame timeline against exact expected events and threshold selection.
- [x] Run validation-only replay and confirm test arrays and test labels were excluded. Manifest validation checks metadata across splits.
- [x] Update reports; do not claim webcam E2E and do not modify the final test report.

