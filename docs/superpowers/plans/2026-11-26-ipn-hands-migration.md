# IPN HandS migration plan

Implementation is authorized by the user request on 2026-11-26.

Keep the one-layer 64-unit LSTM, 30 x 44 inputs at 20 Hz and five action IDs.
Use the official refined GT and timeline. Map TLT/TRT/TUP/TDN to screen directions after coordinate conversion. Other gestures and NOG become the task-specific rejection/background class.
Keep 13 official test subjects. Reserve seven of 37 training subjects with seed 42 for validation, leaving 30 training subjects. Create windows after assigning subjects.
Use causal 1.45-second windows with physical-time interpolation and gap rejection, matching the webcam buffer.

- [x] Archive original code/configs/data/models/results and record SHA-256 for every file.
- [x] Test subject isolation, screen mapping, physical-time sampling and active-hand selection.
- [x] Implement official acquisition/provenance, ZIP parsing, preparation, isolated manifest and verified split loader.
- [x] Integrate dataset dispatch, checkpoint identity, deterministic class-balanced training, history and per-subject evaluation.
- [x] Test legacy and new entry points, train on real data and evaluate held-out subjects.
- [x] Publish configs, reproduction instructions, citations, report, limits and acceptance checklist.

Failure cases include train/test subject overlap, mixed frame timelines, missing hands, invalid hashes, preprocessing mismatch and missing classes.
The GT archive matches the published checksum. The annotations ZIP from the official link has a different checksum. Record both values and this discrepancy.
Keep legacy notebooks and prior results available through an explicit legacy configuration.
Live transfer with the new checkpoint needs renewed user testing.


Implementation outcome

Two experiments were retained. The motion variant centers wrist coordinates inside forward and adds source-derived reflection in train. Both keep 28,485 trainable parameters.
IPN train/validation/test subjects are disjoint. All source and artifact hashes are recorded.
The legacy default remains active because the deployment-domain clip check is weak. Live IPN acceptance is pending and is listed in docs/research/IPN_HANDS_MIGRATION.md.
